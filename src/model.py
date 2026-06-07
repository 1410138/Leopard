import os
from time import time
from config import EPOCH, LR
import random
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim
from torch.utils.data import DataLoader
import math
from query_embedding import QueryEmbeddingGenerator
from torch.distributions import Normal
from torch.nn import MSELoss, BCELoss
from feature import FeatureGenerator
from feature import AnalyzeJsonParser
from feature import SampleEntity
from TreeConvolution.tcnn import (BinaryTreeConv, DynamicPooling,
                                  TreeActivation, TreeLayerNorm)
from TreeConvolution.util import prepare_trees

CUDA = torch.cuda.is_available()
GPU_LIST = [0, 1]
# CUDA = False
# GPU_LIST = []

torch.set_default_tensor_type(torch.DoubleTensor)
device = torch.device("cuda:0" if CUDA else "cpu")


def _nn_path(base):
    return os.path.join(base, "nn_weights")

def _feature_generator_path(base):
    return os.path.join(base, "feature_generator")

def _input_feature_dim_path(base):
    return os.path.join(base, "input_feature_dim")

def _normalizer_path(base):
    return os.path.join(base, "normalizer")

def _input_relations_path(base):
    return os.path.join(base, "input_relations")


def collate_fn(x):
    trees = []
    targets = []

    for tree, target in x:
        trees.append(tree)
        targets.append(target)

    targets = torch.tensor(targets)
    return trees, targets

def collate_pairwise_fn(x):
    trees1 = []
    trees2 = []
    labels = []

    for tree1, tree2, label in x:
        trees1.append(tree1)
        trees2.append(tree2)
        labels.append(label)
    return trees1, trees2, labels


def transformer(x: SampleEntity):
    return x.get_feature()

def left_child(x: SampleEntity):
    return x.get_left()

def right_child(x: SampleEntity):
    return x.get_right()

class LeroNet(nn.Module):
    def __init__(self, input_feature_dim) -> None:
        super(LeroNet, self).__init__()
        self.input_feature_dim = input_feature_dim
        self._cuda = False
        self.device = None
        
        # 树卷积部分 - 直接从输入维度开始
        self.tree_conv = nn.Sequential(
            BinaryTreeConv(self.input_feature_dim, 512),  # 从输入维度到512
            TreeLayerNorm(),
            TreeActivation(nn.LeakyReLU()),
            
            BinaryTreeConv(512, 256),
            TreeLayerNorm(),
            TreeActivation(nn.LeakyReLU()),
            
            BinaryTreeConv(256, 128),
            TreeLayerNorm(),
            TreeActivation(nn.LeakyReLU()),
            
            BinaryTreeConv(128, 64),
            TreeLayerNorm(),
            DynamicPooling()
        )
        
        # 预测层
        self.predictor = nn.Sequential(
            nn.Linear(64, 32),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
    
    def forward(self, trees):
        features = self.tree_conv(trees)
        return self.predictor(features)
    
    def build_trees(self, feature):
        return prepare_trees(feature, transformer, left_child, right_child, cuda=self._cuda, device=self.device)

    def cuda(self, device):
        self._cuda = True
        self.device = device
        return super().cuda()

class LeroModel():
    
    def __init__(self, feature_generator) -> None:
        self._net = None
        self._feature_generator = feature_generator
        self._input_feature_dim = None
        self._model_parallel = None
    
    def save(self, path):
        os.makedirs(path, exist_ok=True)

        # 保存模型权重
        if CUDA:
            torch.save(self._net.module.state_dict(), _nn_path(path))
        else:
            torch.save(self._net.state_dict(), _nn_path(path))

        # 保存input_feature_dim
        with open(_input_feature_dim_path(path), "wb") as f:
            joblib.dump(self._input_feature_dim, f)
            
        # 只保存normalizer
        with open(_normalizer_path(path), "wb") as f:
            joblib.dump(self._feature_generator.normalizer, f)
        
        # 保存input_relations
        with open(_input_relations_path(path), "wb") as f:
            joblib.dump(self._feature_generator.feature_parser.input_relations, f)

    def load(self, path):
        # 加载input_feature_dim
        with open(_input_feature_dim_path(path), "rb") as f:
            self._input_feature_dim = joblib.load(f)

        # 加载模型
        self._net = LeroNet(self._input_feature_dim)
        if CUDA:
            self._net.load_state_dict(torch.load(_nn_path(path)))
        else:
            self._net.load_state_dict(torch.load(
                _nn_path(path), map_location=torch.device('cpu')))
        self._net.eval()

        # 加载normalizer
        self._feature_generator = FeatureGenerator()
        with open(_normalizer_path(path), "rb") as f:
            self._feature_generator.normalizer = joblib.load(f)
            
        # 加载input_relations并创建parser
        with open(_input_relations_path(path), "rb") as f:
            input_relations = joblib.load(f)
        self._feature_generator.feature_parser = AnalyzeJsonParser(
            self._feature_generator.normalizer,
            input_relations
        )
        
    def fit(self, X, Y, pre_training=False):
        if isinstance(Y, list):
            Y = np.array(Y)
            Y = Y.reshape(-1, 1)

        batch_size = 64
        if CUDA:
            batch_size = batch_size * len(GPU_LIST)

        pairs = []
        for i in range(len(Y)):
            pairs.append((X[i], Y[i]))
        dataset = DataLoader(pairs,
                             batch_size=batch_size,
                             shuffle=True,
                             collate_fn=collate_fn)

        if not pre_training:
            input_feature_dim = len(X[0].get_feature())
            print("input_feature_dim:", input_feature_dim)
            self._net = LeroNet(input_feature_dim)
            self._input_feature_dim = input_feature_dim
            if CUDA:
                self._net = self._net.cuda(device)
                self._net = torch.nn.DataParallel(
                    self._net, device_ids=GPU_LIST)
        else:
            if CUDA:
                self._net = self._net.cuda(device)
                if not isinstance(self._net, torch.nn.DataParallel):
                    self._net = torch.nn.DataParallel(self._net, device_ids=GPU_LIST)

        optimizer = None
        
        if CUDA:
            if hasattr(self._net, 'module'):
                optimizer = torch.optim.AdamW(
                    self._net.module.parameters(), 
                    lr=LR,
                    weight_decay=0.01  # L2正则化
                )
            else:
                self._net = torch.nn.DataParallel(self._net, device_ids=GPU_LIST)
                optimizer = torch.optim.AdamW(
                    self._net.module.parameters(), 
                    lr=LR,
                    weight_decay=0.01
                )
            optimizer = nn.DataParallel(optimizer, device_ids=GPU_LIST)
        else:
            optimizer = torch.optim.AdamW(
                self._net.parameters(), 
                lr=LR,
                weight_decay=0.01
            )
        

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer.module if CUDA else optimizer,
            mode='min',
            factor=0.5,  # 学习率减少的因子
            patience=5,   # 容忍多少个epoch验证集损失不下降
            verbose=True,
            min_lr=1e-6  # 最小学习率
        )

        loss_fn = MSELoss()
        losses = []
        start_time = time()

        best_loss = float('inf')
        patience = 0
        max_patience = 20  # 提前停止的耐心值

        for epoch in range(EPOCH):
            train_loss_accum = 0
            for x, y in dataset:
                if CUDA:
                    y = y.cuda(device)

                tree = None
                if CUDA:
                    tree = self._net.module.build_trees(x)
                else:
                    tree = self._net.build_trees(x)
                
                y_pred = self._net(tree)
                # loss = q_error_loss(y_pred, y)
                # loss =  tobit_loss(y_pred, y)

                loss =  loss_fn(y_pred, y)
                time_diff_penalty = torch.abs(y_pred - y)
                loss = loss + 0.5 * time_diff_penalty.mean()

                train_loss_accum += loss.item()
                
                if CUDA:
                    optimizer.module.zero_grad()
                    loss.backward()
                    optimizer.module.step()
                else:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            train_loss_accum /= len(dataset)
            losses.append(train_loss_accum)

            # 更新学习率
            scheduler.step(train_loss_accum)
            
            # 打印当前学习率
            current_lr = optimizer.module.param_groups[0]['lr'] if CUDA else optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch}, LR: {current_lr:.2e}, Training Loss: {train_loss_accum:.4f}")

            # 保存最好的模型
            if train_loss_accum < best_loss:
                best_loss = train_loss_accum
                patience = 0
                save_path = f"checkpoints/best_model_tree_attention"
                os.makedirs("checkpoints", exist_ok=True)
                self.save(save_path)
                print(f"New best model saved! Loss: {best_loss:.4f}")
            else:
                patience += 1

            # 每1个epoch保存一次模型
            if (epoch + 1) % 1 == 0:
                save_path = f"checkpoints/model_epoch_{epoch + 1}_tree_attention"
                os.makedirs("checkpoints", exist_ok=True)
                self.save(save_path)
                print(f"Model saved at epoch {epoch + 1}")
            
            # 提前停止
            if patience >= max_patience:
                print(f"Early stopping triggered! No improvement for {max_patience} epochs.")
                break

        print("Training time:", time() - start_time, "batch size:", batch_size)

    def predict(self, x):
        if CUDA:
            self._net = self._net.cuda(device)

        if not isinstance(x, list):
            x = [x]

        tree = self._net.build_trees(x)

        pred = self._net(tree).cpu().detach().numpy()
        return pred

class LeroModelPairWise(LeroModel):
    def __init__(self, feature_generator) -> None:
        super().__init__(feature_generator)
        self.timeout_threshold = 1  # 归一化后的超时阈值

    def get_pair_label(self, X1, X2, Y1, Y2):
        """
        获取一对计划的标签
        超时数据对, 标签为 0.5
        非超时数据对, 标签为 1.0 if Y1 >= Y2 else 0.0
        """
        timeout1 = Y1 >= self.timeout_threshold
        timeout2 = Y2 >= self.timeout_threshold
        
        if timeout1 and timeout2:
            return 0.5
        else:
            return 1.0 if Y1 >= Y2 else 0.0

    def fit(self, X1, X2, Y1, Y2, pre_training=False):
        assert len(X1) == len(X2) and len(Y1) == len(Y2) and len(X1) == len(Y1)
        if isinstance(Y1, list):
            Y1 = np.array(Y1)
            Y1 = Y1.reshape(-1, 1)
        if isinstance(Y2, list):
            Y2 = np.array(Y2)
            Y2 = Y2.reshape(-1, 1)

        if not pre_training:
            input_feature_dim = len(X1[0].get_feature())
            print("input_feature_dim:", input_feature_dim)
            self._net = LeroNet(input_feature_dim)
            self._input_feature_dim = input_feature_dim
            if CUDA:
                self._net = self._net.cuda(device)
                self._net = torch.nn.DataParallel(
                    self._net, device_ids=GPU_LIST)
                self._net.cuda(device)

        pairs = []
        for i in range(len(X1)):
            label = self.get_pair_label(X1[i], X2[i], Y1[i], Y2[i])
            pairs.append((X1[i], X2[i], label))

        batch_size = 64
        if CUDA:
            batch_size = batch_size * len(GPU_LIST)

        dataset = DataLoader(pairs,
                           batch_size=batch_size,
                           shuffle=True,
                           collate_fn=collate_pairwise_fn)

        optimizer = None
        if CUDA:
            optimizer = torch.optim.Adam(self._net.module.parameters(), lr=LR)
            optimizer = nn.DataParallel(optimizer, device_ids=GPU_LIST)
        else:
            optimizer = torch.optim.Adam(self._net.parameters(), lr=LR)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer.module if CUDA else optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True,
            min_lr=1e-6
        )

        bce_loss_fn = torch.nn.BCELoss()
        mse_loss_fn = torch.nn.MSELoss()
        sigmoid = nn.Sigmoid()

        losses = []
        start_time = time()
        for epoch in range(EPOCH):
            loss_accum = 0
            for x1, x2, label in dataset:
                tree_x1, tree_x2 = None, None
                if CUDA:
                    tree_x1 = self._net.module.build_trees(x1)
                    tree_x2 = self._net.module.build_trees(x2)
                else:
                    tree_x1 = self._net.build_trees(x1)
                    tree_x2 = self._net.build_trees(x2)

                # pairwise
                y_pred_1 = self._net(tree_x1)
                y_pred_2 = self._net(tree_x2)
                diff = y_pred_1 - y_pred_2
                prob_y = sigmoid(diff)

                label_y = torch.tensor(np.array(label).reshape(-1, 1))
                if CUDA:
                    label_y = label_y.cuda(device)

                mask_05 = (label_y == 0.5)
                mask_01 = ~mask_05

                loss = torch.tensor(0.0)
                if CUDA:
                    loss = loss.cuda(device)
                
                bce_loss = torch.tensor(0.0)
                mse_loss = torch.tensor(0.0)
                if CUDA:
                    bce_loss = bce_loss.cuda(device)
                    mse_loss = mse_loss.cuda(device)

                # 对0/1标签使用BCE损失
                if mask_01.any():
                    bce_loss = bce_loss_fn(prob_y[mask_01], label_y[mask_01])
                    loss += bce_loss
                
                # 对0.5标签使用MSE损失
                if mask_05.any():
                    mse_loss = mse_loss_fn(prob_y[mask_05], label_y[mask_05])
                    loss += 2.0 * mse_loss

                # 以很小的概率输出bce_loss和mse_loss，用于调试
                if random.random() < 0.01:
                    print(f"bce_loss: {bce_loss.item()}, mse_loss: {mse_loss.item()}")

                loss_accum += loss.item()

                if CUDA:
                    optimizer.module.zero_grad()
                    loss.backward()
                    optimizer.module.step()
                else:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            loss_accum /= len(dataset)
            losses.append(loss_accum)

            # 更新学习率
            scheduler.step(loss_accum)
            
            # 打印当前学习率
            current_lr = optimizer.module.param_groups[0]['lr'] if CUDA else optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch}, LR: {current_lr:.2e}, Training Loss: {loss_accum:.4f}")

            # 每5个epoch保存一次模型
            if (epoch + 1) % 1 == 0:
                save_path = f"checkpoints/job_pairwise_model_epoch_{epoch + 1}"
                os.makedirs("checkpoints", exist_ok=True)
                self.save(save_path)
                print(f"Model saved at epoch {epoch + 1}")

        print("Training time:", time() - start_time, "batch size:", batch_size)

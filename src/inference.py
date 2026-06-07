from rbo import get_candidates_logical_plans
from cbo import apply_cardinality_scaling
from utils import do_run_query
from hashlib import md5
import os
import time
from config import STORE_PATH, TRAINING_TYPE,DB
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor

query_id = 0
sum_exec_time = 0
sum_min_exec_time = 0
total_cbo_inference_time = 0

def get_total_inference_time():
    return total_cbo_inference_time

def get_sum_exec_time():
    return sum_exec_time

def get_sum_min_exec_time():
    return sum_min_exec_time

def process_logical_plan(args):
    logical_plan, file_path, model = args
    results = []
    # 应用基数放缩，获得多个物理计划
    hints, _ = apply_cardinality_scaling(logical_plan, file_path, model)
    if len(hints) == 0:
        exec_time, latency_str = do_run_query("", logical_plan['sql'], [], file_path)
        results.append((exec_time, latency_str))
    else:
        def process_hint(hint):
            exec_time, latency_str = do_run_query(hint, logical_plan['sql'], [], file_path)
            return (exec_time, latency_str)
        
        with ThreadPoolExecutor(max_workers=min(len(hints), 1)) as executor:
            print("max_workers: ", min(len(hints), 1))
            futures = [executor.submit(process_hint, hint) for hint in hints]
            results.extend([future.result() for future in futures])
    return results

# 可以在RBO阶段过滤，目前实现为在CBO阶段过滤，效果类似
def rule_uncertainty_filter(logical_plan):
    if DB == "stats":
        if "FilterIntoJoinRule" not in logical_plan['rules']:
            return False
        if "Reduces ReduceExpressionsRule(Filter)" in logical_plan['rules'] and len(logical_plan['rules']) == 1:
            return False
        if "JoinProjectTransposeRule(Project-Other)" in logical_plan['rules']:
            return False
    if DB == "job":
        if "FilterIntoJoinRule" in logical_plan['rules'] and len(logical_plan['rules']) == 1:
            return False
        if "JoinProjectTransposeRule(Project-Other)" in logical_plan['rules']:
            return False
    if DB == "tpch" or DB == "tpch5g" or DB == "tpch10g":
        if "AggregateProjectMergeRule" in logical_plan['rules'] and len(logical_plan['rules']) == 1:
            return False
        if "FilterIntoJoinRule" in logical_plan['rules']:
            return False
    return True

def inference(query, model):
    global query_id
    global sum_exec_time
    global sum_min_exec_time
    global total_cbo_inference_time

    file_path = os.path.join(STORE_PATH, md5(query.encode()).hexdigest())
    if not os.path.exists(file_path):
        os.makedirs(file_path)
        with open(os.path.join(file_path, "query"), "w") as f:
            f.write(query)

    logical_plans = get_candidates_logical_plans(query)

    # 规则不确定性过滤
    logical_plans = [logical_plan for logical_plan in logical_plans if rule_uncertainty_filter(logical_plan)]

    start_time = time.time()
    num_threads = 1
    print("num_threads: ", num_threads)
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # 准备参数
        futures = [executor.submit(process_logical_plan, (plan, file_path, model)) 
                  for plan in logical_plans]
        all_results = [future.result() for future in futures]

    candicate_plans = []
    exec_time_list = []

    for results in all_results:
        for exec_time, latency_str in results:
            exec_time_list.append(exec_time)
            candicate_plans.append(latency_str)
    
    unique_indices = list(dict.fromkeys(candicate_plans).keys())
    indices = [candicate_plans.index(plan) for plan in unique_indices]
    candicate_plans = [candicate_plans[i] for i in indices]
    exec_time_list = [exec_time_list[i] for i in indices]

    feature_generator = model._feature_generator
    X_test_transformed, Y_true = feature_generator.transform(candicate_plans)
        
    # 进行预测
    Y_pred = []
    for i in range(len(X_test_transformed)):
        pred = model.predict(X_test_transformed[i:i+1])  # 预测单个样本
        pred = pred.flatten()[0]  # 获取预测值
        if TRAINING_TYPE == "point":
            normalizer = model._feature_generator.normalizer
            pred = normalizer.inverse_norm(pred, "Execution Time")
        Y_pred.append(pred)
    
    min_pred_idx = np.argmin(Y_pred)
    min_true_idx = np.argmin(Y_true)
    min_pred_time = exec_time_list[min_pred_idx]
    min_true_time = exec_time_list[min_true_idx]

    end_time = time.time()
    total_cbo_inference_time += end_time - start_time
    print(total_cbo_inference_time)

    sum_exec_time += min_pred_time
    sum_min_exec_time += min_true_time

    query_id += 1
    print(f"id: {query_id}")

    def format_array(arr, elements_per_line=5):
        return '\n'.join(', '.join(map(str, arr[i:i + elements_per_line])) for i in range(0, len(arr), elements_per_line))

    with open("pred.txt", "a") as f:
        f.write(f"id: {query_id}\n")
        f.write(f"Y_true:\n{format_array(Y_true)}\n")
        f.write(f"exec_time_list:\n{format_array(exec_time_list)}\n")
        f.write(f"Y_pred:\n{format_array(Y_pred)}\n")
        f.write(f"min_pred_time: {min_pred_time}, min_true_time: {min_true_time}\n")
        f.write(f"sum_exec_time: {sum_exec_time}\n")
        f.write(f"sum_min_exec_time: {sum_min_exec_time}\n")
        f.write("-" * 100 + "\n")
            
    return min_pred_time

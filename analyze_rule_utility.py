#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
from collections import defaultdict
from typing import Dict, List, Set, Tuple
import numpy as np

class RuleEffectivenessSlidingWindowAnalyzer:
    def __init__(self):
        self.query_stats = defaultdict(lambda: defaultdict(list))
        self.all_rules: Set[str] = set()
        self.sorted_query_ids = []
    
    def parse_logical_plans(self, content: str) -> Dict[int, List[Set[str]]]:
        plans: Dict[int, List[Set[str]]] = {}
        current_id = None
        current_rules: List[Set[str]] = []

        for line in content.split('\n'):
            line = line.strip()
            if line.startswith('id:'):
                if current_id is not None:
                    plans[current_id] = current_rules
                current_id = int(line.split(':')[1].strip())
                current_rules = []
            elif line.startswith('['):
                if line == '[]':
                    current_rules.append(set())
                else:
                    rules = [rule.strip().strip("'") for rule in line.strip('[]').strip().split(',')]
                    rule_set = set(rules)
                    current_rules.append(rule_set)
                    self.all_rules.update(rule_set)

        if current_id is not None:
            plans[current_id] = current_rules

        return plans

    def parse_execution_logs(self, content: str) -> None:
        current_id = None
        current_plan_index = 0
        batch_times: List[float] = []

        for line in content.split('\n'):
            line = line.strip()

            if line.startswith('----'):
                if current_id is not None and batch_times:
                    rules_list = list(self.query_stats[current_id].keys())
                    if current_plan_index < len(rules_list):
                        unique_times = list(dict.fromkeys(batch_times))
                        self.query_stats[current_id][rules_list[current_plan_index]].extend(unique_times)
                current_plan_index += 1
                batch_times = []

            elif line.startswith('id:'):
                new_id = int(line.split(':')[1].strip())
                if new_id != current_id:
                    current_id = new_id
                    current_plan_index = 0
                    batch_times = []

            elif line.startswith('exec_time:'):
                exec_time = float(line.split(':')[1].strip())
                batch_times.append(exec_time)

    def build_index(self, logical_plans_text: str, exec_logs_text: str) -> None:
        plans = self.parse_logical_plans(logical_plans_text)
        for qid, rules_list in plans.items():
            for rules in rules_list:
                self.query_stats[qid][tuple(sorted(list(rules)))] = []
        self.parse_execution_logs(exec_logs_text)
        self.sorted_query_ids = sorted(self.query_stats.keys())
    
    @staticmethod
    def _min_or_none(times: List[float]):
        return min(times) if times else None

    def compute_pairwise_time_pairs_for_rule_by_query(self, rule: str) -> List[Tuple[int, float, float]]:
        time_pairs_by_query: List[Tuple[int, float, float]] = []

        for qid in self.sorted_query_ids:
            combo2times = self.query_stats[qid]
            combos = list(combo2times.keys())
            
            query_time_pairs = []
            for B in combos:
                if rule in B:
                    continue

                t_base = self._min_or_none(combo2times[B])
                if t_base is None:
                    continue

                B_r = tuple(sorted(set(B).union([rule])))
                if B_r not in combo2times:
                    continue
                t_with = self._min_or_none(combo2times[B_r])
                if t_with is None:
                    continue

                query_time_pairs.append((t_base, t_with))
            
            # 如果该查询有有效的时间对，取最小值(即最优物理计划的执行时间)
            if query_time_pairs:
                min_base = min([t[0] for t in query_time_pairs])
                min_with = min([t[1] for t in query_time_pairs])
                time_pairs_by_query.append((qid, min_base, min_with))

        return time_pairs_by_query
    
    # ---------- 有效性分数计算 ----------
    @staticmethod
    def sigmoid(x: float) -> float:
        """Sigmoid函数，将输入映射到(0,1)区间"""
        return 1.0 / (1.0 + np.exp(-x))
    
    @staticmethod
    def compute_effectiveness_score(time_pairs: List[Tuple[float, float]], 
                                   method: str = 'ratio_sum', 
                                   tau: float = None) -> Tuple[float, float]:
        """
        计算规则的有效性分数，支持四种方法
        
        返回:
            (mean_score, std_score): 均值分数和标准差
        """
        if len(time_pairs) == 0:
            return None, None
        
        score_values = []
        
        if method == 'ratio_sum':
            # 使用公式: base_time / (base_time + with_r_time)
            for base_time, with_r_time in time_pairs:
                if base_time + with_r_time > 0:
                    score = base_time / (base_time + with_r_time)
                    score_values.append(score)
        
        elif method == 'normalized_diff':
            # 使用公式: (1/2) * (1 + (a-b) / max(a,b))
            for base_time, with_r_time in time_pairs:
                max_time = max(base_time, with_r_time)
                if max_time > 0:
                    score = 0.5 * (1 + (base_time - with_r_time) / max_time)
                    score_values.append(score)
        
        elif method == 'tanh_log':
            # 使用公式: (tanh(log(ratio)) + 1) / 2
            for base_time, with_r_time in time_pairs:
                if with_r_time > 0:
                    ratio = base_time / with_r_time
                    if ratio > 0:
                        log_ratio = np.log(ratio)
                        tanh_value = np.tanh(log_ratio)
                        score = (tanh_value + 1) / 2
                        score_values.append(score)
        
        elif method == 'sigmoid_diff':
            # 如果tau为None，使用时间对的中位数
            if tau is None:
                tau = 1.0
            
            # 使用公式: sigmoid((a-b)/tau)
            for base_time, with_r_time in time_pairs:
                diff = (base_time - with_r_time) / tau
                score = RuleEffectivenessSlidingWindowAnalyzer.sigmoid(diff)
                score_values.append(score)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        if len(score_values) == 0:
            return None, None
        
        mean_score = float(np.mean(score_values))
        std_score = float(np.std(score_values))
        return mean_score, std_score
    
    # ---------- 滑动窗口分析 ----------
    def sliding_window_analysis(self, rule: str, 
                                batch_size: int, 
                                stride: int, 
                                method: str = 'ratio_sum',
                                tau: float = None) -> Tuple[List[int], List[float], List[float], List[int]]:
        t_pairwise0 = time.perf_counter()
        time_pairs_by_query = self.compute_pairwise_time_pairs_for_rule_by_query(rule)
        t_pairwise_ms = (time.perf_counter() - t_pairwise0) * 1000.0

        print(time_pairs_by_query[:10])
        
        if len(time_pairs_by_query) < batch_size:
            print(f"Warning: the number of effective time pairs for rule {rule} is less than the batch size ({batch_size})")
            return [], [], [], []
        
        window_centers = []
        effectiveness_scores = []
        effectiveness_stds = []
        window_start_indices = []
        
        # 滑动窗口
        t_loop0 = time.perf_counter()
        window_iter_count = 0
        for start_idx in range(0, len(time_pairs_by_query) - batch_size + 1, stride):
            window_iter_count += 1
            end_idx = start_idx + batch_size
            
            # 提取当前窗口的时间对
            window_time_pairs = [(base, with_r) for _, base, with_r in time_pairs_by_query[start_idx:end_idx]]
            
            window_tau = tau
            if tau is None and method == 'sigmoid_diff':
                all_times = []
                for base_time, with_r_time in window_time_pairs:
                    all_times.append(base_time)
                    all_times.append(with_r_time)
                window_tau = np.median(all_times) if all_times else 1.0
            
            # 计算当前窗口的有效性分数和标准差
            score, std = self.compute_effectiveness_score(window_time_pairs, method=method, tau=window_tau)
            
            if score is not None:
                window_start_indices.append(start_idx)
                effectiveness_scores.append(score)
                effectiveness_stds.append(std)
                center_query_id = time_pairs_by_query[(start_idx + end_idx) // 2][0]
                window_centers.append(center_query_id)
        t_loop_ms = (time.perf_counter() - t_loop0) * 1000.0
        avg_per_window_ms = (t_loop_ms / window_iter_count) if window_iter_count else 0.0
        print(
            f"  [耗时] 成对时间对构建: {t_pairwise_ms:.4f} ms | "
            f"滑动窗口循环: {window_iter_count} 个窗口, 共 {t_loop_ms:.4f} ms, "
            f"平均每窗口 {avg_per_window_ms:.6f} ms"
        )
        
        return window_centers, effectiveness_scores, effectiveness_stds, window_start_indices


def main():
    parser = argparse.ArgumentParser(description='使用滑动窗口分析规则有效性分数随时间变化')
    parser.add_argument('--plans', type=str, default='stats_exec_test_logical_plans.txt',
                       help='逻辑计划文件')
    parser.add_argument('--exec', dest='exec_log', type=str, default='stats_exec_test_log.txt',
                       help='执行日志文件')
    parser.add_argument('--rule', type=str, default=None,
                       help='要分析的规则名称（如果不指定，分析所有规则）')
    parser.add_argument('--batch-size', type=int, default=10,
                       help='滑动窗口的批次大小')
    parser.add_argument('--stride', type=int, default=5,
                       help='滑动窗口的步长')
    parser.add_argument('--method', type=str, default='ratio_sum',
                       help='有效性分数计算方法，可以指定多个方法（用逗号分隔），例如: ratio_sum,normalized_diff')
    parser.add_argument('--tau', type=float, default=1000,
                       help='sigmoid_diff方法的超参数, 不指定则默认为1.0')
    
    args = parser.parse_args()
    
    with open(args.plans, 'r') as f:
        logical_plans = f.read()
    with open(args.exec_log, 'r') as f:
        exec_logs = f.read()
    
    analyzer = RuleEffectivenessSlidingWindowAnalyzer()
    analyzer.build_index(logical_plans, exec_logs)
    
    print(f"\n已加载 {len(analyzer.sorted_query_ids)} 个查询")
    print(f"发现 {len(analyzer.all_rules)} 个规则: {sorted(analyzer.all_rules)}")
    
    methods = [m.strip() for m in args.method.split(',')]
    valid_methods = ['ratio_sum', 'normalized_diff', 'tanh_log', 'sigmoid_diff']
    methods = [m for m in methods if m in valid_methods]
    
    if args.rule:
        if args.rule not in analyzer.all_rules:
            print(f"错误: 规则 '{args.rule}' 不存在")
            print(f"可用规则: {sorted(analyzer.all_rules)}")
            return
        rules_to_analyze = [args.rule]
    else:
        rules_to_analyze = sorted(analyzer.all_rules)
    
    for rule in rules_to_analyze:
        print(f"\n{'='*60}")
        print(f"分析规则: {rule}")
        print(f"{'='*60}")
        
        for method in methods:
            _, effectiveness_scores, effectiveness_stds, _ = \
                analyzer.sliding_window_analysis(rule, args.batch_size, args.stride, method, args.tau)
            
            # 输出统计信息
            print(f"\n有效性分数统计 (方法: {method}):")
            print(f"  窗口数量: {len(effectiveness_scores)}")
            if effectiveness_scores:
                print(f"  最小值: {min(effectiveness_scores):.4f}")
                print(f"  最大值: {max(effectiveness_scores):.4f}")
                print(f"  平均值: {np.mean(effectiveness_scores):.4f}")
                print(f"  标准差: {np.std(effectiveness_scores):.4f}")
                print(f"  窗口内标准差平均值: {np.mean(effectiveness_stds):.4f}")

if __name__ == '__main__':
    main()
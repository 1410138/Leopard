import os
import pandas as pd
import json
import numpy as np
from hashlib import md5
from utils import run_query
from rbo import get_candidates_logical_plans
from config import STORE_PATH, QUERY_PATH, DB

def get_rewritten_query(query):
    file_path = os.path.join(STORE_PATH, md5(query.encode()).hexdigest())
    if not os.path.exists(file_path):
        os.makedirs(file_path)
        with open(os.path.join(file_path, "query"), "w") as f:
            f.write(query)

    logical_plans = get_candidates_logical_plans(query)
    for logical_plan in logical_plans:
        if logical_plan["rules"] == []:
            return logical_plan["sql"]
    return query

def extract_cardinalities(plan_node, estimated_cards=None, actual_cards=None):
    if estimated_cards is None:
        estimated_cards = []
    if actual_cards is None:
        actual_cards = []
        
    if "Node Type" in plan_node and plan_node["Node Type"] in ["Nested Loop", "Merge Join", "Hash Join"]:
        if "Plan Rows" in plan_node:
            estimated_cards.append(plan_node["Plan Rows"])
        if "Actual Rows" in plan_node:
            actual_cards.append(plan_node["Actual Rows"])
        
    if "Plans" in plan_node:
        for child in plan_node["Plans"]:
            extract_cardinalities(child, estimated_cards, actual_cards)
            
    return estimated_cards, actual_cards

def calculate_q_error(estimated, actual):
    """
    计算q-error，并标记是高估还是低估
    返回: (q_error, is_overestimate)
    """
    if estimated == 0 or actual == 0:
        return None, None
        
    if estimated >= actual:
        return estimated/actual, True  # 高估
    else:
        return actual/estimated, False  # 低估

def analyze_q_errors(overestimate_errors, underestimate_errors):
    stats = {}
    
    # 分析高估的q-error
    if overestimate_errors:
        over_percentiles = np.percentile(overestimate_errors, [5, 25, 50, 75, 95])
        stats.update({
            "高估样本数": len(overestimate_errors),
            "高估最小值": min(overestimate_errors),
            "高估最大值": max(overestimate_errors),
            "高估中位数": over_percentiles[2],
            "高估5%分位数": over_percentiles[0],
            "高估25%分位数": over_percentiles[1],
            "高估75%分位数": over_percentiles[3],
            "高估95%分位数": over_percentiles[4]
        })
    
    # 分析低估的q-error
    if underestimate_errors:
        under_percentiles = np.percentile(underestimate_errors, [5, 25, 50, 75, 95])
        stats.update({
            "低估样本数": len(underestimate_errors),
            "低估最小值": min(underestimate_errors),
            "低估最大值": max(underestimate_errors),
            "低估中位数": under_percentiles[2],
            "低估5%分位数": under_percentiles[0],
            "低估25%分位数": under_percentiles[1],
            "低估75%分位数": under_percentiles[3],
            "低估95%分位数": under_percentiles[4]
        })
    
    stats["总样本数"] = len(overestimate_errors) + len(underestimate_errors)
    
    return stats

def main():
    queries = pd.read_csv(QUERY_PATH)["original_sql"]

    query_results = {}
    overestimate_errors = []  # 存储高估的q-error
    underestimate_errors = []  # 存储低估的q-error
    
    for i, query in enumerate(queries):
        print(f"Processing query {i+1}/{len(queries)}")
        query_id = i + 1
        query_results[query_id] = {
            "overestimate_errors": [],
            "underestimate_errors": []
        }

        file_path = os.path.join(STORE_PATH, md5(query.encode()).hexdigest())
        query = get_rewritten_query(query)
        # 获取预估基数
        explain_query = "EXPLAIN (FORMAT JSON) " + query
        result, _ = run_query(explain_query, [])
        estimated_plan = result[0][0][0]
        est_cards, _ = extract_cardinalities(estimated_plan["Plan"])
        
        # 获取计划位置
        plan_json, _ = run_query("EXPLAIN (COSTS FALSE, FORMAT JSON, SUMMARY) " + query, [])
        plan_json = plan_json[0][0]
        cur_plan_str = json.dumps(plan_json[0]['Plan'])
        encoded_plan_str = md5(cur_plan_str.encode()).hexdigest()
        plan_file_path = os.path.join(file_path, encoded_plan_str, "plan")

        if os.path.exists(plan_file_path):
            with open(plan_file_path, "r") as f:
                actual_plan = json.load(f)[0]
                
            # 提取实际基数
            _, actual_cards = extract_cardinalities(actual_plan["Plan"])
            
            # 计算每个操作的q-error
            for est, act in zip(est_cards, actual_cards):
                q_error, is_over = calculate_q_error(est, act)
                if q_error is not None:  # 跳过基数为0的情况
                    if is_over:
                        overestimate_errors.append(q_error)
                        query_results[query_id]["overestimate_errors"].append(q_error)
                    else:
                        underestimate_errors.append(q_error)
                        query_results[query_id]["underestimate_errors"].append(q_error)
    
    stats = analyze_q_errors(overestimate_errors, underestimate_errors)
    
    print("\n基数估计误差统计:")
    for key, value in stats.items():
        print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
    
    with open(f"{DB}_cardinality_errors.txt", "w") as f:
        f.write("高估的q-error:\n")
        f.write(", ".join(map(str, overestimate_errors)) + "\n\n")
        f.write("低估的q-error:\n")
        f.write(", ".join(map(str, underestimate_errors)) + "\n\n")
        f.write("统计信息:\n")
        for key, value in stats.items():
            f.write(f"{key}: {value}\n")
        f.write("\n" + "="*50 + "\n\n")

        f.write("各查询详细信息:\n\n")
        for query_id, result in query_results.items():
            f.write(f"查询 ID: {query_id}\n")
            f.write("高估的q-error:\n")
            if result["overestimate_errors"]:
                f.write(", ".join(map(str, result["overestimate_errors"])))
                f.write(f"\n高估样本数: {len(result['overestimate_errors'])}")
                f.write(f"\n高估最大值: {max(result['overestimate_errors']):.2f}")
                f.write(f"\n高估最小值: {min(result['overestimate_errors']):.2f}")
            else:
                f.write("无高估情况")
            f.write("\n\n")
            
            f.write("低估的q-error:\n")
            if result["underestimate_errors"]:
                f.write(", ".join(map(str, result["underestimate_errors"])))
                f.write(f"\n低估样本数: {len(result['underestimate_errors'])}")
                f.write(f"\n低估最大值: {max(result['underestimate_errors']):.2f}")
                f.write(f"\n低估最小值: {min(result['underestimate_errors']):.2f}")
            else:
                f.write("无低估情况")
            f.write("\n\n" + "-"*30 + "\n\n")

if __name__ == "__main__":
    main()
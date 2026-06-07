from config import CONNECTION_STR, TIMEOUT
import psycopg2
from hashlib import md5
import json
import os
from time import time

import json

def get_all_tables(db_id):
    with open(f"data/schemas/{db_id}.json", 'r') as f:
        schema = json.load(f)
    return [table['table'] for table in schema]

def extract_join_sequence(plan_node):
    """
    递归地从查询计划节点中提取连接顺序和类型。
    返回一个列表，例如：['tableA', 'JoinType1', 'tableB', 'JoinType2', 'tableC']
    """
    if not plan_node:
        return None
    
    node_type = plan_node.get("Node Type")

    if node_type in ("Hash Join", "Nested Loop", "Merge Join"):
        res = []
        
        # 处理左子节点
        # "Plans" 数组的第一个元素是外层关系 (left)
        left_operand_info = extract_join_sequence(plan_node["Plans"][0])
        if isinstance(left_operand_info, list):
            res.extend(left_operand_info)
        elif left_operand_info:  # 如果是单个表名 (字符串)
            res.append(left_operand_info)

        # 添加连接类型
        if node_type == "Nested Loop":
            res.append("NestLoop")
        else:
            res.append(node_type.replace(" ", "")) # 例如 "Hash Join" -> "HashJoin"

        # 处理右子节点
        # "Plans" 数组的第二个元素是内层关系 (right)
        right_operand_info = extract_join_sequence(plan_node["Plans"][1])
        if isinstance(right_operand_info, list):
            res.extend(right_operand_info)
        elif right_operand_info: # 如果是单个表名 (字符串)
            res.append(right_operand_info)
        
        return [item for item in res if item is not None] # 清理可能出现的 None (虽然理想情况下不应有)

    elif node_type in ("Seq Scan", "Index Scan", "Index Only Scan", "Bitmap Heap Scan", "Foreign Scan"):
        # 这些是扫描节点，代表一个表
        return plan_node.get("Relation Name")

    elif "Plans" in plan_node and plan_node["Plans"]:
        # 对于包装器节点 (如 Aggregate, Hash, Sort, Gather 等)，它们通常有一个主要的子计划。
        # 我们递归到这个子计划中查找实际的连接或扫描操作。
        # 注意：这假设对于这些包装器节点，第一个子计划是数据流的主要路径。
        if len(plan_node["Plans"]) > 0 : # 确保至少有一个子计划
             return extract_join_sequence(plan_node["Plans"][0])


def get_join_order(hint, q):
    plan_json, _ = run_query(hint + "EXPLAIN (COSTS FALSE, FORMAT JSON, SUMMARY) " + q, [])
    plan_json = plan_json[0][0][0]['Plan']
    join_order = extract_join_sequence(plan_json)
    return join_order

def get_next_level_join_type(pos, join_order):
    idx = int(pos) * 2 - 1
    if idx < len(join_order):
        if join_order[idx] in ["HashJoin", "MergeJoin", "NestLoop"]:
            join_type = join_order[idx]
            tables = [item for item in join_order[:idx+2] if item not in ["HashJoin", "MergeJoin", "NestLoop"]]
            join_hint = " ".join(tables)
            return join_type, join_hint
    return "", ""

def run_query(q, run_args):
    conn = psycopg2.connect(CONNECTION_STR)
    conn.set_client_encoding('UTF8')
    result = None

    try:
        cur = conn.cursor()
        if run_args is not None and len(run_args) > 0:
            for arg in run_args:
                cur.execute(arg)
        cur.execute("SET statement_timeout TO " + str(TIMEOUT))
        cur.execute(q)
        err = conn.notices
        result = cur.fetchall()
    finally:
        conn.close()
    return result, err

def do_run_query(hint, q, run_args, file_path):
    plan_json, _ = run_query(hint + "EXPLAIN (COSTS FALSE, FORMAT JSON, SUMMARY) " + q, run_args)
    plan_json = plan_json[0][0]
    planning_time = plan_json[0]['Planning Time']
    cur_plan_str = json.dumps(plan_json[0]['Plan'])
    
    latency_json = None
    previous_result = None   
    encoded_plan_str = md5(cur_plan_str.encode()).hexdigest()
    plan_file_path = os.path.join(file_path, encoded_plan_str)

    if os.path.exists(plan_file_path):
        if not os.path.exists(plan_file_path + "/plan"):
            previous_result = None
        else:
            with open(plan_file_path + "/plan", "r") as f:
                previous_result = f.read().strip()
        
    if previous_result is not None:
        latency_json = json.loads(previous_result)
    else:
        run_start = time()
        try:
            latency_json, _ = run_query(hint + "EXPLAIN (ANALYZE, TIMING, VERBOSE, COSTS, SUMMARY, FORMAT JSON) " + q, run_args)
            latency_json = latency_json[0][0]
        except Exception as e:
            if  time() - run_start > (TIMEOUT / 1000 * 0.9):
                # Execution timeout
                latency_json, _ = run_query("EXPLAIN (VERBOSE, COSTS, FORMAT JSON, SUMMARY) " + q, run_args)
                latency_json = latency_json[0][0]
                latency_json[0]["Execution Time"] = TIMEOUT
            else:
                raise e

        latency_str = json.dumps(latency_json)
        os.makedirs(plan_file_path, exist_ok=True)
        with open(plan_file_path + "/plan", "w") as f:
            f.write(latency_str)

    # 处理SQL文件（去重）
    sql_file_path = os.path.join(plan_file_path, "sqls")
    unique_sqls = set()
    
    # 读取现有的SQLs（如果文件存在）
    if os.path.exists(sql_file_path):
        with open(sql_file_path, "r") as f:
            content = f.read()
            if content:  # 确保文件不是空的
                unique_sqls.update(content.split("####"))  # 使用####作为分隔符
    
    # 添加新的SQL
    unique_sqls.add(q)
    
    # 写回所有唯一的SQLs
    with open(sql_file_path, "w") as f:
        f.write("\n####\n".join(sql.strip() for sql in unique_sqls if sql.strip()))

    exec_time = latency_json[0]["Execution Time"]
    return exec_time, json.dumps(latency_json)

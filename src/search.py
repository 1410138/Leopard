from rbo import get_candidates_logical_plans
from cbo import apply_cardinality_scaling
from utils import do_run_query, get_join_order, get_next_level_join_type
from hashlib import md5
import os
from config import STORE_PATH, DB, ADA_FACTOR

id = 1
hints_num = 0

def search(query: str):
    global id
    global hints_num

    file_path = os.path.join(STORE_PATH, md5(query.encode()).hexdigest())
    if not os.path.exists(file_path):
        os.makedirs(file_path)
        with open(os.path.join(file_path, "query"), "w") as f:
            f.write(query)

    logical_plans = get_candidates_logical_plans(query)

    with open(f"{DB}_logical_plans.txt", "a") as f:
        f.write("-" * 100 + "\n")
        f.write(f"id: {id}\n")
        f.write("logical_plans:\n")
        for i, plan in enumerate(logical_plans, 1):
            f.write(f"  Plan {i}:\n")
            f.write("    SQL:\n")
            sql_lines = plan['sql'].split('\n')
            for line in sql_lines:
                f.write(f"      {line}\n")
            f.write("    Rules:\n")
            f.write(f"      {plan['rules']}\n")
        f.write("-" * 100 + "\n")

    exec_time_list = [float('inf')]
    for logical_plan in logical_plans:
        # 如果使用自适应因子，则忽略RBO阶段的探索，保持与Lero一致
        if ADA_FACTOR:
            if logical_plan["rules"] != []:
                continue
        # 应用基数放缩，获得多个物理计划
        hints, scale_config = apply_cardinality_scaling(logical_plan, file_path)
        # set去重，用另一个set记录
        hints_set = set(hints)
        hints_num += len(hints_set)
        if len(hints) == 0:
            hints = [""]
            scale_config = [""]
        for idx, hint in enumerate(hints):
            exec_time, _ = do_run_query(hint, logical_plan['sql'], [], file_path)
            exec_time_list.append(exec_time)
            with open(f"{DB}_exec_log.txt", "a") as f:
                f.write(f"id: {id}\nscale_config: {scale_config[idx]}\nhint: {hint}\nexec_time: {exec_time}\n")
        with open(f"{DB}_exec_log.txt", "a") as f:
            f.write("-" * 100 + "\n")
            
    id += 1
    print(f"hints_num: {hints_num}")

    return min(exec_time_list)

#  使用Local Hint
'''def search(query: str):
    global id

    file_path = os.path.join(STORE_PATH, md5(query.encode()).hexdigest())
    if not os.path.exists(file_path):
        os.makedirs(file_path)
        with open(os.path.join(file_path, "query"), "w") as f:
            f.write(query)

    logical_plans = get_candidates_logical_plans(query)

    with open(f"{DB}_logical_plans.txt", "a") as f:
        f.write("-" * 100 + "\n")
        f.write(f"id: {id}\n")
        f.write("logical_plans:\n")
        for i, plan in enumerate(logical_plans, 1):
            f.write(f"  Plan {i}:\n")
            f.write("    SQL:\n")
            sql_lines = plan['sql'].split('\n')
            for line in sql_lines:
                f.write(f"      {line}\n")
            f.write("    Rules:\n")
            f.write(f"      {plan['rules']}\n")
        f.write("-" * 100 + "\n")

    exec_time_list = [float('inf')]
    for logical_plan in logical_plans:
        # 如果使用自适应因子，则忽略RBO阶段的探索，保持与Lero一致
        if ADA_FACTOR and DB == "stats":
            if logical_plan["rules"] != []:
                continue
        # 应用基数放缩，获得多个物理计划
        hints, scale_config = apply_cardinality_scaling(logical_plan, file_path)
        if len(hints) == 0:
            hints = [""]
            scale_config = [""]
        
        # 获取原始查询的连接顺序
        original_join_order = get_join_order("", logical_plan['sql'])

        for idx, hint in enumerate(hints):
            # 获取基数放缩后的连接顺序
            scaled_join_order = get_join_order(hint, logical_plan['sql'])

            extra_hint = ""
            # 如果可以放缩，则需要判断是否需要设定no_jointype
            if scale_config[0] != "": 
                if original_join_order != scaled_join_order:
                    join_type, join_hint = get_next_level_join_type(scale_config[idx].split()[0], scaled_join_order)
                    if join_type != "":
                        if hint.endswith("*/"):
                            extra_hint = hint[:-2] + " No" + join_type + "(" + join_hint + ")" + "*/"

            if extra_hint != "":
                exec_time, _ = do_run_query(extra_hint, logical_plan['sql'], [], file_path)
                exec_time_list.append(exec_time)
                with open(f"{DB}_exec_log.txt", "a") as f:
                    f.write(f"id: {id}\nscale_config: {scale_config[idx]}\nhint: {extra_hint}\nexec_time: {exec_time}\n")
    
            exec_time, _ = do_run_query(hint, logical_plan['sql'], [], file_path)
            exec_time_list.append(exec_time)
            with open(f"{DB}_exec_log.txt", "a") as f:
                f.write(f"id: {id}\nscale_config: {scale_config[idx]}\nhint: {hint}\nexec_time: {exec_time}\n")
        with open(f"{DB}_exec_log.txt", "a") as f:
            f.write("-" * 100 + "\n")
            
    id += 1

    return min(exec_time_list)'''

# 使用Global Hint
'''def search(query: str):
    global id
    global hints_num

    file_path = os.path.join(STORE_PATH, md5(query.encode()).hexdigest())
    if not os.path.exists(file_path):
        os.makedirs(file_path)
        with open(os.path.join(file_path, "query"), "w") as f:
            f.write(query)

    logical_plans = get_candidates_logical_plans(query)

    with open(f"{DB}_logical_plans.txt", "a") as f:
        f.write("-" * 100 + "\n")
        f.write(f"id: {id}\n")
        f.write("logical_plans:\n")
        for i, plan in enumerate(logical_plans, 1):
            f.write(f"  Plan {i}:\n")
            f.write("    SQL:\n")
            sql_lines = plan['sql'].split('\n')
            for line in sql_lines:
                f.write(f"      {line}\n")
            f.write("    Rules:\n")
            f.write(f"      {plan['rules']}\n")
        f.write("-" * 100 + "\n")

    exec_time_list = [float('inf')]
    for logical_plan in logical_plans:
        # 如果使用自适应因子，则忽略RBO阶段的探索，保持与Lero一致
        if ADA_FACTOR:
            if logical_plan["rules"] != []:
                continue
        # 应用基数放缩，获得多个物理计划
        hints, scale_config = apply_cardinality_scaling(logical_plan, file_path)
        hints_num += len(hints)
        if len(hints) == 0:
            hints = [""]
            scale_config = [""]
        
        # 获取原始查询的连接顺序
        original_join_order = get_join_order("", logical_plan['sql'])

        for idx, hint in enumerate(hints):
            # 获取基数放缩后的连接顺序
            scaled_join_order = get_join_order(hint, logical_plan['sql'])

            run_args = []
            # 如果可以放缩，则需要判断是否需要设定no_jointype
            if scale_config[0] != "": 
                if original_join_order != scaled_join_order:
                    join_type, join_hint = get_next_level_join_type(scale_config[idx].split()[0], scaled_join_order)
                    if join_type != "":
                        run_args.append(f"set enable_{join_type} = false;")

            if run_args != []:
                hints_num += 1
                exec_time, _ = do_run_query(hint, logical_plan['sql'], run_args, file_path)
                exec_time_list.append(exec_time)
                with open(f"{DB}_exec_log.txt", "a") as f:
                    f.write(f"id: {id}\nscale_config: {scale_config[idx]}\nhint: {hint}\nrun_args: {run_args}\nexec_time: {exec_time}\n")
    
            exec_time, _ = do_run_query(hint, logical_plan['sql'], [], file_path)
            exec_time_list.append(exec_time)
            with open(f"{DB}_exec_log.txt", "a") as f:
                f.write(f"id: {id}\nscale_config: {scale_config[idx]}\nhint: {hint}\nexec_time: {exec_time}\n")
        with open(f"{DB}_exec_log.txt", "a") as f:
            f.write("-" * 100 + "\n")
            
    id += 1
    print(f"hints_num: {hints_num}")
    return min(exec_time_list)'''

from config import USER, PASSWORD, HOST, PORT, DB, MODE, ADA_FACTOR
import subprocess
from utils import get_all_tables, do_run_query
from concurrent.futures import ThreadPoolExecutor
import time

def is_table_in_subquery(table_name):
    parts = table_name.split('_')
    if len(parts) != 2 or not parts[1].isdigit():
        return False
        
    base_name = parts[0]
    return base_name in get_all_tables(DB)

def find_best_subquery_hint(sql, base_hint, partial_hint, file_path, model = None):
    start_time = time.time()
    total_time = 0
    def collect_plan(hint):
        sum_hint = hint + base_hint
        hint_str = "/*+ " + " ".join(sum_hint) + " */"
        _, latency_str = do_run_query(hint_str, sql, [], file_path)
        return (hint, latency_str)

    if MODE == "train":
        # 训练模式：串行执行以获得准确的执行时间
        best_hint = []
        best_exec_time = float('inf')
        for hint in partial_hint:
            sum_hint = hint + base_hint
            hint_str = "/*+ " + " ".join(sum_hint) + " */"
            exec_time, _ = do_run_query(hint_str, sql, [], file_path)
            if exec_time < best_exec_time:
                best_exec_time = exec_time
                best_hint = hint
    else:
        # 测试模式：并行收集执行计划
        num_threads = min(len(partial_hint), 16)
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(collect_plan, hint) for hint in partial_hint]
            results = [future.result() for future in futures]
        
        # 提取所有计划并去重
        unique_plans = {}  # latency_str -> (hint, latency_str)
        for hint, latency_str in results:
            if latency_str not in unique_plans:
                unique_plans[latency_str] = (hint, latency_str)
        
        # 批量预测
        feature_generator = model._feature_generator
        latency_strs = [plan[1] for plan in unique_plans.values()]
        X_test_transformed, _ = feature_generator.transform(latency_strs)
        Y_pred = model.predict(X_test_transformed)
        Y_pred = Y_pred.flatten()
        
        # 找出预测执行时间最短的hint
        min_time = float('inf')
        best_hint = []
        for i, (hint, _) in enumerate(unique_plans.values()):
            if Y_pred[i] < min_time:
                min_time = Y_pred[i]
                best_hint = hint
    end_time = time.time()
    total_time += end_time - start_time
    print(f"find_best_subquery_hint time: {total_time} seconds")
    return best_hint

def get_join_debug_info(sql):
    if ADA_FACTOR and DB == "stats":
        cmd = [
            "psql",
            f"postgresql://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}",
            "-c", "SET client_min_messages TO DEBUG1;SET join_condition_logging = true;",
            "-c", f"EXPLAIN (COSTS FALSE) {sql}"
        ]
    else:
        cmd = [
            "psql",
            f"postgresql://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}",
            "-c", "SET client_min_messages TO DEBUG1;",
            "-c", f"EXPLAIN (COSTS FALSE) {sql}"
        ]
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    
    output = []
    while True:
        line = process.stderr.readline()
        if not line and process.poll() is not None:
            break
        if line:
            output.append(line)
    
    process.wait()
    full_output = ''.join(output)
    
    joins_by_level = {}
    join_info = None
    current_level = None

    for line in full_output.split('\n'):
        line = line.replace('DEBUG:', '').strip()

        if line.startswith('JOIN level:'):
            current_level = int(line.split(':')[1].strip())
            join_info = {'level': current_level}
            
        elif line.startswith('JOIN rels:') and join_info is not None:
            parts = line.split(':', 1)[1].strip().split(',')
            join_info['outer_cnts'] = parts[0].split('=')[1].strip()
            join_info['inner_cnts'] = parts[1].split('=')[1].strip()
            
        elif line.startswith('JOIN between:') and join_info is not None:
            parts = line.split(':', 1)[1].strip().split(',')
            outer = parts[0].split('=')[1].strip()
            inner = parts[1].split('=')[1].strip()
            join_info['outer_tables'] = outer.split()
            join_info['inner_tables'] = inner.split()

            # 判断连接是否为子查询内的连接
            is_subquery = any(
                is_table_in_subquery(table) 
                for table in join_info['outer_tables'] + join_info['inner_tables']
            )
            join_info['is_subquery'] = is_subquery
        
        elif line.startswith('Join Condition:'):
            conditions_str = line.split(':', 1)[1].strip()
            conditions = conditions_str.strip('()').split('),(')
            join_info['join_conditions'] = conditions
            
        elif line.startswith('JOIN Card:') and join_info is not None:
            join_info['cardinality'] = int(line.split(':')[1].strip())
            if current_level not in joins_by_level:
                joins_by_level[current_level] = []
            joins_by_level[current_level].append(join_info.copy())
            join_info = None
            
    return joins_by_level

def apply_cardinality_scaling(logical_plan, file_path, model = None):
    join_info = get_join_debug_info(logical_plan['sql'])
    scaling_factors = {}
    scaling_factors[2] = [0.01, 0.1, 1, 10, 100]
    scaling_factors[3] = [0.01, 0.1, 1, 10, 100]
    scaling_factors[4] = [0.01, 0.1, 1, 10, 100]
    scaling_factors[5] = [0.01, 0.1, 1, 10, 100]
    scaling_factors[6] = [0.01, 0.1, 1, 10, 100]
    scaling_factors[7] = [0.01, 0.1, 1, 10, 100]
    scaling_factors[8] = [0.01, 0.1, 1, 10, 100]
    scaling_factors[9] = [0.01, 0.1, 1, 10, 100]
    
    max_level = max(join_info.keys()) if join_info else 0

    subquery_joins = []
    main_joins = []
    for level in range(max_level + 1):
        if level in join_info:
            for join in join_info[level]:
                if join['is_subquery']:
                    subquery_joins.append(join)
                else:
                    main_joins.append(join)

    max_subquery_level = 0
    max_main_level = 0
    if subquery_joins:
        max_subquery_level = subquery_joins[-1]['level']    
    if main_joins:
        max_main_level = main_joins[-1]['level']

    subquery_levels = set([join['level'] for join in subquery_joins])
    main_levels = set([join['level'] for join in main_joins])

    subquery_base_hint = []
    # 放缩子查询前，先固定主查询的基数不变
    for join in main_joins:
        all_tables = ' '.join(join['outer_tables'] + join['inner_tables'])
        subquery_base_hint.append(f"Rows({all_tables} #{join['cardinality']})")
    # 开始放缩子查询基数
    subquery_partal_hint = []
    for level in range(max_subquery_level):
        if level not in subquery_levels:
            continue
        for factor in scaling_factors:
            hint = []
            for join in subquery_joins:
                all_tables = ' '.join(join['outer_tables'] + join['inner_tables'])
                if join['level'] == level:
                    scaled_card = max(1, int(join['cardinality'] * factor))
                    hint.append(f"Rows({all_tables} #{scaled_card})")
                else:
                    hint.append(f"Rows({all_tables} #{join['cardinality']})")

            if hint:
                subquery_partal_hint.append(hint)
    
    # 寻找最优的子查询hint
    best_subquery_hint = []
    if len(subquery_partal_hint) > 0:
        best_subquery_hint = find_best_subquery_hint(logical_plan['sql'], 
                                                     subquery_base_hint, 
                                                     subquery_partal_hint, 
                                                     file_path,
                                                     model)

    # 固定最优子查询hint，放缩主查询基数
    hints = []
    scale_config = []
    for level in range(max_main_level):
        if level not in main_levels:
            continue
        for factor in scaling_factors[level]:
            hint = []
            for join in main_joins:
                all_tables = ' '.join(join['outer_tables'] + join['inner_tables'])
                if join['level'] == level:
                    scaled_card = max(1, int(join['cardinality'] * factor))
                    hint.append(f"Rows({all_tables} #{scaled_card})")
                else:
                    hint.append(f"Rows({all_tables} #{join['cardinality']})")

            if hint:
                hint.extend(best_subquery_hint)
                hint_str = "/*+ " + " ".join(hint) + " */"
                scale_config.append(f"{level} {factor}")
                hints.append(hint_str)

    return hints, scale_config
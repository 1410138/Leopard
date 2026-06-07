from config import DB
import subprocess
from hashlib import md5
import os

def get_candidates_logical_plans(query):
    query_hash = md5(query.encode()).hexdigest()
    dir_path = f"history/rbo/{DB}/{query_hash}"
    file_path = f"{dir_path}/logical_plans.txt"
    
    if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
        with open(file_path, "r") as f:
            content = f.read()
    else:  
        result = subprocess.run(["java", "-jar", "Leopard.jar", query, DB], capture_output=True, text=True)
        output = result.stdout
        error = result.stderr

        if output:
            print("\033[92m" + output + "\033[0m")
        if error:
            print("\033[91m" + error + "\033[0m")
            return []

        with open(file_path, "r") as f:
            content = f.read()
    
    plans = content.split("-------------------")
    logical_plans = []
    for plan in plans:
        plan = plan.strip()
        if not plan:  # 跳过空计划
            continue

        # 先分割出SQL部分
        sql_part = plan.split("Rules:")[0].strip()
        sql = sql_part.replace("SQL:", "").strip()
        
        # 处理Rules部分
        rules_part = plan.split("Rules:")[1].strip() if "Rules:" in plan else ""
        rules = rules_part.strip('[]').split(', ') if rules_part != '[]' else []

        logical_plans.append({
            "sql": sql,
            "rules": rules
        })
    
    return logical_plans

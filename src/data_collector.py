import os
import json
import pandas as pd
from hashlib import md5
from typing import List, Dict

class DataCollector:
    def __init__(self, db_id: str):
        self.db_id = db_id
        self.base_path = f"history/cbo/{db_id}"
        
    def _read_plan_file(self, plan_path: str) -> Dict:
        with open(plan_path, "r") as f:
            return json.load(f)
            
    def _collect_query_plans(self, query_dir: str) -> List[Dict]:
        plans = []
        for plan_dir in os.listdir(query_dir):
            plan_path = os.path.join(query_dir, plan_dir, "plan")
            if os.path.exists(plan_path):
                plan_data = self._read_plan_file(plan_path)
                plans.append(plan_data)
        return plans
    
    def generate_data(self, input_path: str, output_path: str, mode: str = "point"):
        if mode not in ["point", "pair"]:
            raise ValueError("mode must be 'point' or 'pair'")
            
        queries_df = pd.read_csv(input_path)
        queries = queries_df["original_sql"].tolist()
        query_ids = queries_df["query_id"].tolist()
        query_hashes = [md5(query.encode()).hexdigest() for query in queries]
        hash_to_id = dict(zip(query_hashes, query_ids))

        all_query_dirs = [d for d in os.listdir(self.base_path) if os.path.isdir(os.path.join(self.base_path, d))]
        selected_queries = [d for d in all_query_dirs if d in query_hashes]
        
        single_plan_queries = []

        with open(output_path, "w") as f:
            for query_hash in selected_queries:
                query_dir = os.path.join(self.base_path, query_hash)
                plan_dirs = [d for d in os.listdir(query_dir) if os.path.isdir(os.path.join(query_dir, d))]
                if len(plan_dirs) == 1:
                    single_plan_queries.append(hash_to_id[query_hash])
                
                plans = self._collect_query_plans(query_dir)
                if not plans:
                    continue
                    
                if mode == "point":
                    for plan in plans:
                        f.write(json.dumps(plan) + "\n")
                else:
                    f.write("#####".join(json.dumps(plan) for plan in plans) + "\n")

        print(f"Single plan queries: {len(single_plan_queries)}")
        print(f"Query IDs: {sorted(single_plan_queries)}")

def main():
    db_id = 'job'
    input_path = 'data/queries/queries_job_train.csv'

    collector = DataCollector(db_id)
    os.makedirs("experiment_data", exist_ok=True)
    
    collector.generate_data(input_path, "experiment_data/job_train_point", mode="point")
    collector.generate_data(input_path, "experiment_data/job_train_pair", mode="pair")

if __name__ == "__main__":
    main()

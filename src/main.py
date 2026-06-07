import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)
import os
import pandas as pd
from search import search
from config import STORE_PATH, MODEL_PATH, QUERY_PATH, MODE
from model import LeroModel
from inference import inference, get_total_inference_time
from resource_monitor import monitor_workload

if not os.path.exists(STORE_PATH):
    os.makedirs(STORE_PATH)

# @monitor_workload
def start(mode):
    if mode not in ["train", "test"]:
        raise ValueError(f"mode must be 'train' or 'test'")

    model = None
    if mode == "test":
        model = LeroModel(None)
        model.load(MODEL_PATH)

    queries = pd.read_csv(QUERY_PATH)["original_sql"]

    for query in queries:
        if mode == 'train':
            min_exec_time = search(query)
        else: 
            min_exec_time = inference(query, model) 
    
    if mode == 'test':
        print(f"Total CBO inference time: {get_total_inference_time()} seconds")
    
if __name__ == "__main__":
    start(MODE)

import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd
import psutil
import time
from typing import Dict, Any
import threading

def get_process_specific_metrics() -> Dict[str, Any]:
    """获取当前进程和postgres主进程的总计指标"""
    total_metrics = {
        'cpu_percent': 0,
        'memory_rss': 0,
        'memory_vms': 0,
        'io_read_bytes': 0,
        'io_write_bytes': 0,
        'num_threads': 0,
        'ctx_switches_voluntary': 0,
        'ctx_switches_involuntary': 0
    }
    
    # 获取当前Python进程指标
    python_process = psutil.Process()
    py_io = python_process.io_counters()
    py_ctx = python_process.num_ctx_switches()
    
    total_metrics['cpu_percent'] += python_process.cpu_percent(interval=0.1)
    total_metrics['memory_rss'] += python_process.memory_info().rss
    total_metrics['memory_vms'] += python_process.memory_info().vms
    total_metrics['io_read_bytes'] += py_io.read_bytes
    total_metrics['io_write_bytes'] += py_io.write_bytes
    total_metrics['num_threads'] += python_process.num_threads()
    total_metrics['ctx_switches_voluntary'] += py_ctx.voluntary
    total_metrics['ctx_switches_involuntary'] += py_ctx.involuntary
    
    # 获取postgres主进程指标
    for proc in psutil.process_iter(['name', 'cmdline']):
        try:
            if proc.cmdline() and '/home/root/postgresql/bin/postgres' in proc.cmdline()[0]:
                total_metrics['cpu_percent'] += proc.cpu_percent(interval=0.1)
                total_metrics['memory_rss'] += proc.memory_info().rss
                total_metrics['memory_vms'] += proc.memory_info().vms
                total_metrics['num_threads'] += proc.num_threads()
                
                pg_io = proc.io_counters()
                total_metrics['io_read_bytes'] += pg_io.read_bytes
                total_metrics['io_write_bytes'] += pg_io.write_bytes
                
                pg_ctx = proc.num_ctx_switches()
                total_metrics['ctx_switches_voluntary'] += pg_ctx.voluntary
                total_metrics['ctx_switches_involuntary'] += pg_ctx.involuntary
                break  # 找到主进程后就退出循环
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
            
    return total_metrics

def monitor_workload(func):
    """工作负载级别的资源监控装饰器"""
    def wrapper(*args, **kwargs):
        # 准备数据收集器
        metrics_data = {
            'timestamp': [],
            'total_cpu_percent': [],
            'total_memory_rss': [],
            'total_memory_vms': [],
            'total_io_read': [],
            'total_io_write': [],
            'total_thread_count': [],
            'total_ctx_switches_voluntary': [],
            'total_ctx_switches_involuntary': []
        }
        
        start_time = time.time()
        stop_monitoring = threading.Event()
        
        def collect_metrics():
            while not stop_monitoring.is_set():
                try:
                    metrics = get_process_specific_metrics()
                    current_time = time.time() - start_time
                    
                    metrics_data['timestamp'].append(current_time)
                    metrics_data['total_cpu_percent'].append(metrics['cpu_percent'])
                    metrics_data['total_memory_rss'].append(metrics['memory_rss'] / 1024 / 1024)  # 转换为MB
                    metrics_data['total_memory_vms'].append(metrics['memory_vms'] / 1024 / 1024)
                    metrics_data['total_io_read'].append(metrics['io_read_bytes'] / 1024 / 1024)
                    metrics_data['total_io_write'].append(metrics['io_write_bytes'] / 1024 / 1024)
                    metrics_data['total_thread_count'].append(metrics['num_threads'])
                    metrics_data['total_ctx_switches_voluntary'].append(metrics['ctx_switches_voluntary'])
                    metrics_data['total_ctx_switches_involuntary'].append(metrics['ctx_switches_involuntary'])
                    
                    time.sleep(0.3)
                except Exception as e:
                    print(f"监控数据收集出错: {e}")
        
        # 启动监控线程
        monitor_thread = threading.Thread(target=collect_metrics)
        monitor_thread.start()
        
        try:
            result = func(*args, **kwargs)
        finally:
            stop_monitoring.set()
            monitor_thread.join()
        
        df = pd.DataFrame(metrics_data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        df.to_csv(f'workload_metrics_{timestamp}.csv', index=False)
        
        # 绘制总体资源使用图
        plt.figure(figsize=(15, 10))

        # CPU Usage
        plt.subplot(2, 2, 1)
        plt.plot(df['timestamp'], df['total_cpu_percent'])
        plt.title('Total CPU Usage (Python + PostgreSQL)')
        plt.xlabel('Time (s)')
        plt.ylabel('Usage (%)')

        # Memory Usage
        plt.subplot(2, 2, 2)
        plt.plot(df['timestamp'], df['total_memory_rss'])
        plt.title('Total Memory Usage (Python + PostgreSQL)')
        plt.xlabel('Time (s)')
        plt.ylabel('Memory (MB)')

        # I/O Operations
        plt.subplot(2, 2, 3)
        plt.plot(df['timestamp'], df['total_io_read'], label='Read')
        plt.plot(df['timestamp'], df['total_io_write'], label='Write')
        plt.title('Total I/O Operations')
        plt.xlabel('Time (s)')
        plt.ylabel('Data (MB)')
        plt.legend()

        # Thread Count
        plt.subplot(2, 2, 4)
        plt.plot(df['timestamp'], df['total_thread_count'])
        plt.title('Total Thread Count')
        plt.xlabel('Time (s)')
        plt.ylabel('Threads')

        plt.tight_layout()
        plt.savefig(f'workload_metrics_{timestamp}.png')
        plt.close()
        
        # 打印总体统计摘要
        print("\n总体工作负载执行统计 (Python + PostgreSQL):")
        print(f"总执行时间: {df['timestamp'].max():.2f} 秒")
        print(f"平均总CPU使用率: {df['total_cpu_percent'].mean():.2f}%")
        print(f"最大总CPU使用率: {df['total_cpu_percent'].max():.2f}%")
        print(f"平均总物理内存使用: {df['total_memory_rss'].mean():.2f} MB")
        print(f"最大总物理内存使用: {df['total_memory_rss'].max():.2f} MB")
        print(f"总I/O读取: {df['total_io_read'].max():.2f} MB")
        print(f"总I/O写入: {df['total_io_write'].max():.2f} MB")
        print(f"平均总线程数: {df['total_thread_count'].mean():.2f}")
        print(f"最大总线程数: {df['total_thread_count'].max()}")
        
        return result
    
    return wrapper
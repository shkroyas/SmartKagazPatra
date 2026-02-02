#!/usr/bin/env python3
"""
Monitor GPU usage during training
"""
import subprocess
import time
import threading
import sys

def monitor_gpu():
    """Monitor GPU in background"""
    while True:
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                print(f"[GPU Monitor] {result.stdout.strip()}")
            time.sleep(5)
        except Exception as e:
            print(f"[GPU Monitor] Error: {e}")
            time.sleep(5)

if __name__ == '__main__':
    print("Starting GPU monitor in background...")
    monitor_thread = threading.Thread(target=monitor_gpu, daemon=True)
    monitor_thread.start()
    
    # Run training
    import os
    os.system('python train.py --data_dir ./dataset --vocab_path vocab.json --model_config configs/model_config.yaml --config configs/training_config.yaml --num_epochs 1 --batch_size 8')

#!/usr/bin/env python
"""
Orchestrator script to run 360 FESTA experiments systematically.
3 models × 3 datasets × 2 shot settings × 20 seeds = 360 total runs
"""

import os
import sys
import subprocess
import json
import numpy as np
from datetime import datetime, timedelta
import time

# Configuration
MODELS = [
    "xgboost",           # Baseline tree-based model
    "sslmasking",        # CL + Masking variant
    "sslrq",             # CL + Range-limited Shuffling (main paper algorithm)
]

DATASETS = [
    (1510, "WDBC"),                    # Breast Cancer
    (1464, "Blood-transfusion"),       # Blood Transfusion
    (31, "Credit-g"),                  # Credit-g
]

SHOTS = [1, 5]
SEEDS = list(range(20))  # 20 seeds (0-19)

GPU_ID = 0  # Ignored on CPU-only systems
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))

def parse_results(savepath):
    """Parse results from performance.npy file."""
    try:
        perf_file = os.path.join(savepath, "performance.npy")
        if not os.path.exists(perf_file):
            return None, None
        
        # Load numpy dict
        with open(perf_file, 'rb') as f:
            data = np.load(f, allow_pickle=True).item()
        
        if "Test" in data:
            test_score = data["Test"]
            
            # Handle SSL models which return dict with {"lr", "knn", "lineareval", "finetuning"}
            if isinstance(test_score, dict):
                # Use "lr" for SSL models (logistic regression on features - most reliable)
                if "lr" in test_score:
                    test_score = test_score["lr"]
                else:
                    # Fallback: use first available method
                    test_score = list(test_score.values())[0]
            
            # test_score is typically (accuracy, auroc, logloss) or (accuracy, auroc)
            if isinstance(test_score, (list, tuple, np.ndarray)):
                if len(test_score) >= 2:
                    acc, auroc = test_score[0], test_score[1]
                else:
                    acc = test_score[0]
                    auroc = 0.0
            else:
                acc = test_score
                auroc = 0.0
            return float(acc), float(auroc)
    except Exception as e:
        print(f"    Error parsing {savepath}: {e}", file=sys.stderr)
    return None, None

def run_experiment(model, dataset_id, dataset_name, shot, seed):
    """Run a single experiment."""
    config_filename = f"{model}.yaml"
    savepath = os.path.join(
        WORKSPACE_DIR, 
        f"results/seed={seed}/shot={shot}/model={model}/data={dataset_id}/"
    )
    
    # Check if already run
    if os.path.exists(os.path.join(savepath, "performance.npy")):
        acc, auroc = parse_results(savepath)
        if acc is not None:
            return True, acc, auroc, "CACHED"
    
    # Run experiment
    cmd = [
        sys.executable,
        "main.py",
        f"--gpu_id={GPU_ID}",
        f"--openml_id={dataset_id}",
        f"--shot={shot}",
        f"--seed={seed}",
        f"--config_filename={config_filename}"
    ]
    
    try:
        result = subprocess.run(
            cmd,
            cwd=WORKSPACE_DIR,
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout per run
        )
        
        # Parse results
        acc, auroc = parse_results(savepath)
        
        if acc is not None:
            return True, acc, auroc, "OK"
        else:
            print(f"\n    STDERR: {result.stderr[:500]}", file=sys.stderr)
            return False, 0.0, 0.0, "PARSE_FAIL"
            
    except subprocess.TimeoutExpired:
        return False, 0.0, 0.0, "TIMEOUT"
    except Exception as e:
        print(f"\n    Exception: {str(e)}", file=sys.stderr)
        return False, 0.0, 0.0, "ERROR"

def format_dataset_name(name, width=17):
    """Format dataset name to fixed width."""
    return f"{name:<{width}}"

def main():
    """Main orchestration logic."""
    total_runs = len(MODELS) * len(DATASETS) * len(SHOTS) * len(SEEDS)
    current_run = 0
    start_time = time.time()
    
    # Create results directory
    os.makedirs(os.path.join(WORKSPACE_DIR, "results"), exist_ok=True)
    
    # Log file
    log_file = os.path.join(WORKSPACE_DIR, "run_progress.log")
    
    print(f"\n{'='*100}")
    print(f"FESTA Experiment Suite Runner")
    print(f"{'='*100}")
    print(f"Total Runs: {total_runs}")
    print(f"Models: {', '.join(MODELS)}")
    print(f"Datasets: {', '.join([f'{id}({name})' for id, name in DATASETS])}")
    print(f"Shots: {SHOTS}")
    print(f"Seeds: {len(SEEDS)} random seeds")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*100}\n")
    
    with open(log_file, 'w') as log:
        log.write(f"FESTA Experiment Suite Log\n")
        log.write(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        log.write(f"Total Runs: {total_runs}\n\n")
    
    results_summary = []
    failed_runs = []
    
    # Run all experiments in order
    for model in MODELS:
        for dataset_id, dataset_name in DATASETS:
            for shot in SHOTS:
                for seed in SEEDS:
                    current_run += 1
                    elapsed = time.time() - start_time
                    elapsed_str = str(timedelta(seconds=int(elapsed)))
                    
                    # Run experiment
                    success, acc, auroc, status = run_experiment(
                        model, dataset_id, dataset_name, shot, seed
                    )
                    
                    # Format output
                    dataset_str = format_dataset_name(dataset_name, 17)
                    output = (
                        f"[{current_run:3d}/{total_runs}] [{elapsed_str}] {model:15s} | "
                        f"Dataset={dataset_id} ({dataset_str}) | "
                        f"Shot={shot} Seed={seed:2d} | {status:10s} "
                    )
                    
                    if success:
                        output += f"Acc={acc:.3f} AUC={auroc:.3f}"
                        results_summary.append({
                            "model": model,
                            "dataset_id": dataset_id,
                            "dataset_name": dataset_name,
                            "shot": shot,
                            "seed": seed,
                            "accuracy": acc,
                            "auroc": auroc
                        })
                    else:
                        output += "FAILED"
                        failed_runs.append({
                            "model": model,
                            "dataset_id": dataset_id,
                            "shot": shot,
                            "seed": seed,
                            "status": status
                        })
                    
                    print(output)
                    with open(log_file, 'a') as log:
                        log.write(output + "\n")
    
    # Summary statistics
    print(f"\n{'='*100}")
    print(f"Experiment Suite Complete")
    print(f"{'='*100}")
    print(f"Total Successful: {len(results_summary)}/{total_runs}")
    print(f"Total Failed: {len(failed_runs)}/{total_runs}")
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Elapsed: {str(timedelta(seconds=int(time.time() - start_time)))}")
    print(f"{'='*100}\n")
    
    if failed_runs:
        print("Failed Runs:")
        for fail in failed_runs[:10]:  # Show first 10 failures
            print(f"  {fail}")
        if len(failed_runs) > 10:
            print(f"  ... and {len(failed_runs) - 10} more")
    
    # Save summary
    summary_file = os.path.join(WORKSPACE_DIR, "experiment_summary.json")
    with open(summary_file, 'w') as f:
        json.dump({
            "total_runs": total_runs,
            "successful": len(results_summary),
            "failed": len(failed_runs),
            "start_time": datetime.now().isoformat(),
            "failed_runs": failed_runs
        }, f, indent=2)
    
    print(f"Results summary saved to: {summary_file}")
    print(f"Detailed log saved to: {log_file}\n")
    
    return len(failed_runs) == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

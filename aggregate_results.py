#!/usr/bin/env python
"""Tổng hợp kết quả từ folder `results/` thành 1 file CSV duy nhất.

Pipeline:
    1. Walk `results/seed=*/shot=*/model=*/data=*/performance.npy`
    2. Parse path → (seed, shot, model, dataset_id)
    3. Load performance.npy → extract test acc / AUROC
       (SSL models trả về dict {"lr","knn","lineareval","finetuning"} → ưu tiên "lr"
        vì các method khác hay stuck ở 0.5 do few-shot)
    4. Group theo (dataset_id, model, shot), tính mean/std/min/max
    5. Ghi `aggregate_results.csv`, backup file cũ thành `aggregate_results_backup_*.csv`

Output schema:
    dataset_id, dataset_name, model, shot, num_runs,
    acc_mean, acc_std, acc_min, acc_max,
    auroc_mean, auroc_std, auroc_min, auroc_max
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(WORKSPACE_DIR, "results")

# Dataset mapping
DATASETS = {
    1510: "WDBC",
    1464: "Blood-transfusion",
    31: "Credit-g",
    53: "Heart-Statlog",
    1488: "Parkinsons",
}

# Canonical model list — display order and filter for output
MODEL_ORDER = [
    "sslrq",        # CL+Range-limited Sampling
    "sslshuffling", # CL+Range-limited Shuffling
    "sslmasking",   # CL+Masking
    "xgboost",
    "lightgbm",
    "mlp",
    "stunt",
]
MODEL_DISPLAY = {
    "sslrq":        "CL+Range-limited Sampling",
    "sslshuffling": "CL+Range-limited Shuffling",
    "sslmasking":   "CL+Masking",
    "xgboost":      "XGBoost",
    "lightgbm":     "LightGBM",
    "mlp":          "MLP",
    "stunt":        "STUNT",
}

def parse_performance_file(filepath):
    """Parse performance.npy file and extract test metrics."""
    try:
        with open(filepath, 'rb') as f:
            data = np.load(f, allow_pickle=True).item()
        
        if "Test" in data:
            test_score = data["Test"]
            
            # Handle SSL models which return dict with {"lr", "knn", "lineareval", "finetuning"}
            if isinstance(test_score, dict):
                # Use "lr" for SSL models (logistic regression on features - most reliable)
                # lr method shows AUROC 0.77-0.98 while finetuning/lineareval stuck at 0.5
                if "lr" in test_score:
                    test_score = test_score["lr"]
                else:
                    # Fallback: use first available method
                    test_score = list(test_score.values())[0]
            
            # Handle different result formats
            if isinstance(test_score, (list, tuple, np.ndarray)):
                if len(test_score) >= 2:
                    auroc = test_score[1]
                    return float(test_score[0]), (float(auroc) if auroc is not None else 0.0)
                elif len(test_score) == 1:
                    return float(test_score[0]), 0.0
            return float(test_score), 0.0
    except Exception as e:
        print(f"Error parsing {filepath}: {e}")
    return None, None

def collect_results():
    """Collect all results from results/ directory tree."""
    aggregated = defaultdict(lambda: {"accuracies": [], "aurocs": []})
    
    # Find all performance.npy files
    for root, dirs, files in os.walk(RESULTS_DIR):
        if "performance.npy" in files:
            # Parse path: results/seed={seed}/shot={shot}/model={model}/data={dataset_id}/
            parts = Path(root).parts
            
            try:
                # Extract components from path
                seed_part = [p for p in parts if p.startswith("seed=")][0]
                shot_part = [p for p in parts if p.startswith("shot=")][0]
                model_part = [p for p in parts if p.startswith("model=")][0]
                data_part = [p for p in parts if p.startswith("data=")][0]
                
                seed = int(seed_part.split("=")[1])
                shot = int(shot_part.split("=")[1])
                model = model_part.split("=")[1]
                dataset_id_raw = data_part.split("=")[1]
                try:
                    dataset_id = int(dataset_id_raw)
                except ValueError:
                    dataset_id = dataset_id_raw
                
                # Parse results
                perf_file = os.path.join(root, "performance.npy")
                acc, auroc = parse_performance_file(perf_file)
                
                if acc is not None:
                    key = (dataset_id, model, shot)
                    aggregated[key]["accuracies"].append(acc)
                    aggregated[key]["aurocs"].append(auroc)
                else:
                    print(f"No valid results in {perf_file}")
                    
            except Exception as e:
                print(f"Error parsing path {root}: {e}")
    
    return aggregated

def compute_statistics(values):
    """Compute mean, std, min, max for a list of values."""
    if not values:
        return None, None, None, None
    
    values = np.array(values)
    return float(np.mean(values)), float(np.std(values)), float(np.min(values)), float(np.max(values))

def generate_csv(aggregated):
    """Generate CSV report from aggregated results."""
    rows = []
    
    for (dataset_id, model, shot), metrics in sorted(aggregated.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
        dataset_name = DATASETS.get(dataset_id, f"Dataset_{dataset_id}")
        
        acc_mean, acc_std, acc_min, acc_max = compute_statistics(metrics["accuracies"])
        auroc_mean, auroc_std, auroc_min, auroc_max = compute_statistics(metrics["aurocs"])
        
        num_runs = len(metrics["accuracies"])
        
        rows.append({
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "model": model,
            "shot": shot,
            "num_runs": num_runs,
            "acc_mean": acc_mean,
            "acc_std": acc_std,
            "acc_min": acc_min,
            "acc_max": acc_max,
            "auroc_mean": auroc_mean,
            "auroc_std": auroc_std,
            "auroc_min": auroc_min,
            "auroc_max": auroc_max,
        })
    
    return pd.DataFrame(rows)

def save_results(df):
    """Save aggregated results to CSV."""
    # Use timestamp to ensure unique filename
    import time
    timestamp = int(time.time() * 1000) % 10000
    temp_output_file = os.path.join(WORKSPACE_DIR, f"aggregate_results_temp_{timestamp}.csv")
    output_file = os.path.join(WORKSPACE_DIR, "aggregate_results.csv")
    output_backup = os.path.join(WORKSPACE_DIR, f"aggregate_results_backup_{timestamp}.csv")
    
    df = df.sort_values(["dataset_name", "shot", "model"])
    df.to_csv(temp_output_file, index=False)
    
    # Try to replace old file
    try:
        if os.path.exists(output_file):
            os.rename(output_file, output_backup)
        os.rename(temp_output_file, output_file)
    except Exception as e:
        # If rename fails, at least return the temp file
        print(f"Warning: Could not rename to final filename: {e}", file=sys.stderr)
        return temp_output_file
    
    print(f"\n{'='*120}")
    print(f"Aggregated Results Summary")
    print(f"{'='*120}\n")

    # Filter to canonical model list only, then display in MODEL_ORDER
    df_display = df[df["model"].isin(MODEL_ORDER)].copy()
    model_rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    df_display["_rank"] = df_display["model"].map(model_rank)
    df_display = df_display.sort_values(["dataset_id", "shot", "_rank"])

    for dataset_id in sorted(df_display["dataset_id"].unique(), key=lambda v: str(v)):
        dataset_name = DATASETS.get(dataset_id, f"Dataset_{dataset_id}")
        print(f"\n--- Dataset {dataset_id}: {dataset_name} ---\n")

        subset = df_display[df_display["dataset_id"] == dataset_id]

        for shot in sorted(subset["shot"].unique()):
            print(f"  Shot={shot}:")
            shot_data = subset[subset["shot"] == shot].sort_values("_rank")

            for _, row in shot_data.iterrows():
                display_name = MODEL_DISPLAY.get(row["model"], row["model"])
                print(f"    {row['model']:15s} ({display_name:30s}) | "
                      f"Acc: {row['acc_mean']:.3f}±{row['acc_std']:.3f} | "
                      f"AUC: {row['auroc_mean']:.3f}±{row['auroc_std']:.3f} | "
                      f"({int(row['num_runs'])} runs)")
    
    print(f"\n{'='*120}")
    print(f"Full results saved to: {output_file}")
    print(f"{'='*120}\n")
    
    return output_file

def main():
    """Main aggregation logic."""
    print(f"\nAggregating FESTA experiment results...")
    print(f"Results directory: {RESULTS_DIR}\n")
    
    if not os.path.exists(RESULTS_DIR):
        print(f"ERROR: Results directory not found: {RESULTS_DIR}")
        return False
    
    # Collect all results
    aggregated = collect_results()
    
    if not aggregated:
        print("ERROR: No results found to aggregate!")
        return False
    
    print(f"Found {len(aggregated)} result groups")
    
    # Generate report
    df = generate_csv(aggregated)
    
    # Save to CSV
    output_file = save_results(df)
    
    # Print detailed table
    print("\nDetailed Results Table:")
    print(df.to_string(index=False))
    
    return True

if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)

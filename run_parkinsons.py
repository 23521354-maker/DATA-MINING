#!/usr/bin/env python
"""Sweep Parkinson's Disease Detection — 1 dataset × 3 models × 2 shots × 20 seeds = 120 runs.

Dataset: OpenML ID 1488 (parkinsons, 195 rows × 22 voice features).
Models: xgboost, sslmasking, sslbinshuffling (Range-limited Shuffling — phương pháp chính).
Shots: 1, 5. Seeds: 0..19.

Behavior:
    - Skip-cached: nếu `results/.../performance.npy` đã tồn tại thì bỏ qua.
    - Mỗi run gọi `python main.py ...` qua subprocess (capture stdout/stderr).
    - Sau khi xong, tự động gọi `aggregate_results.py` để regenerate `aggregate_results.csv`.
    - Log progress vào `run_parkinsons.log` (1 dòng/run).

Estimated time: ~30-40 phút trên CPU (Parkinson's dataset nhỏ, SSL early-stop sớm).
"""

import os
import sys
import subprocess
import time
from datetime import datetime, timedelta

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ID = 1488
DATASET_NAME = "Parkinsons"
MODELS = ["xgboost", "sslmasking", "sslbinshuffling"]
SHOTS = [1, 5]
SEEDS = list(range(20))


def perf_path(model, shot, seed):
    return os.path.join(
        WORKSPACE_DIR,
        f"results/seed={seed}/shot={shot}/model={model}/data={DATASET_ID}/performance.npy",
    )


def run_one(model, shot, seed):
    if os.path.exists(perf_path(model, shot, seed)):
        return "CACHED"
    cmd = [
        sys.executable,
        "main.py",
        "--gpu_id=0",
        f"--openml_id={DATASET_ID}",
        f"--shot={shot}",
        f"--seed={seed}",
        f"--config_filename={model}.yaml",
    ]
    try:
        subprocess.run(cmd, cwd=WORKSPACE_DIR, capture_output=True, text=True, timeout=3600)
        if os.path.exists(perf_path(model, shot, seed)):
            return "OK"
        return "FAIL"
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    except Exception as e:
        return f"ERR:{e}"


def main():
    total = len(MODELS) * len(SHOTS) * len(SEEDS)
    current = 0
    failed = 0
    start = time.time()

    print(f"{'='*80}")
    print(f"Parkinsons Sweep — Dataset {DATASET_ID} ({DATASET_NAME})")
    print(f"Models: {MODELS}")
    print(f"Shots: {SHOTS}, Seeds: {len(SEEDS)}")
    print(f"Total runs: {total}")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}", flush=True)

    log_file = os.path.join(WORKSPACE_DIR, "run_parkinsons.log")
    with open(log_file, "w") as lf:
        lf.write(f"parkinsons sweep start: {datetime.now().isoformat()}\n")

    for model in MODELS:
        for shot in SHOTS:
            for seed in SEEDS:
                current += 1
                t0 = time.time()
                status = run_one(model, shot, seed)
                dt = time.time() - t0
                elapsed = str(timedelta(seconds=int(time.time() - start)))
                line = (
                    f"[{current:3d}/{total}] [{elapsed}] model={model:18s} "
                    f"shot={shot} seed={seed:2d} | {status:10s} ({dt:6.1f}s)"
                )
                print(line, flush=True)
                with open(log_file, "a") as lf:
                    lf.write(line + "\n")
                if status not in ("OK", "CACHED"):
                    failed += 1

    print(f"\n{'='*80}")
    print(f"Sweep complete. Failed: {failed}/{total}")
    print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total elapsed: {str(timedelta(seconds=int(time.time() - start)))}")
    print(f"{'='*80}\n", flush=True)

    print("Aggregating results...")
    subprocess.run([sys.executable, "aggregate_results.py"], cwd=WORKSPACE_DIR)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

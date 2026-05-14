#!/usr/bin/env python
"""Sweep CL+Range-limited Shuffling (sslbinshuffling) — phương pháp chính của paper.

Cấu hình mặc định (xem DATASETS variable trong file):
    4 datasets × 1 model (sslbinshuffling) × 2 shots × 20 seeds = 160 runs.

Note: file này được tạo ban đầu để chạy sslbinshuffling cho 3 OpenML datasets gốc
(Credit-g, Blood, WDBC) cùng VN-Housing. Nay đã rút gọn còn 3 OpenML datasets gốc
+ Parkinson's/Heart-Statlog chạy qua `run_parkinsons.py` riêng.

Behavior:
    - Skip-cached: nếu `results/.../performance.npy` đã tồn tại thì bỏ qua.
    - Mỗi run gọi `python main.py ...` qua subprocess (capture stdout/stderr).
    - Sau khi xong, tự động gọi `aggregate_results.py`.
    - Log progress vào `run_sslbinshuffling.log` (1 dòng/run).
"""

import os
import sys
import subprocess
import time
from datetime import datetime, timedelta

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = "sslbinshuffling"
DATASETS = [
    (31, "Credit-g"),
    (1464, "Blood-transfusion"),
    (1510, "WDBC"),
    ("vn_housing", "VN-Housing"),
]
SHOTS = [1, 5]
SEEDS = list(range(20))


def perf_path(dataset_id, shot, seed):
    return os.path.join(
        WORKSPACE_DIR,
        f"results/seed={seed}/shot={shot}/model={MODEL}/data={dataset_id}/performance.npy",
    )


def run_one(dataset_id, shot, seed):
    if os.path.exists(perf_path(dataset_id, shot, seed)):
        return "CACHED"
    cmd = [
        sys.executable,
        "main.py",
        "--gpu_id=0",
        f"--openml_id={dataset_id}",
        f"--shot={shot}",
        f"--seed={seed}",
        f"--config_filename={MODEL}.yaml",
    ]
    try:
        result = subprocess.run(
            cmd, cwd=WORKSPACE_DIR, capture_output=True, text=True, timeout=3600
        )
        if os.path.exists(perf_path(dataset_id, shot, seed)):
            return "OK"
        return "PARSE_FAIL"
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    except Exception as e:
        return f"ERROR:{e}"


def main():
    total = len(DATASETS) * len(SHOTS) * len(SEEDS)
    current = 0
    failed = 0
    start = time.time()

    print(f"{'='*80}")
    print(f"CL+Range-limited Shuffling sweep ({MODEL})")
    print(f"Datasets: {[d[1] for d in DATASETS]}")
    print(f"Shots: {SHOTS}, Seeds: {len(SEEDS)}")
    print(f"Total runs: {total}")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}", flush=True)

    log_file = os.path.join(WORKSPACE_DIR, "run_sslbinshuffling.log")
    with open(log_file, "w") as lf:
        lf.write(f"sslbinshuffling sweep start: {datetime.now().isoformat()}\n")

    for dataset_id, dataset_name in DATASETS:
        for shot in SHOTS:
            for seed in SEEDS:
                current += 1
                t0 = time.time()
                status = run_one(dataset_id, shot, seed)
                dt = time.time() - t0
                elapsed = str(timedelta(seconds=int(time.time() - start)))
                line = (
                    f"[{current:3d}/{total}] [{elapsed}] data={dataset_name:20s} "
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

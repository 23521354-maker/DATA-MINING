#!/usr/bin/env python
"""Full experiment sweep for the FeSTA project report.

7 models x 5 datasets x 2 shots x 20 seeds = 1400 runs.

Models (config → modelname in results path):
    sslbinsampling.yaml  → sslbinsampling  (CL + Bin Sampling)
    sslbinshuffling.yaml → sslbinshuffling (CL + Bin Shuffling)
    sslmasking.yaml      → sslmasking      (CL + Masking)
    xgboost.yaml         → xgboost
    lightgbm.yaml        → lightgbm
    mlp.yaml             → mlp
    stunt.yaml           → stunt

Usage:
    python run_full_experiment.py              # 8 workers (default)
    python run_full_experiment.py --workers 4 # slower machines
    python run_full_experiment.py --workers 12 --skip_aggregate
"""

import os
import sys
import subprocess
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = [
    "sslbinsampling",
    "sslbinshuffling",
    "sslmasking",
    "xgboost",
    "lightgbm",
    "mlp",
    "stunt",
]

# (dataset_id, dataset_name) — used only for display/logging
DATASETS = [
    (31,   "Credit-g"),
    (53,   "Heart-Statlog"),
    (1464, "Blood-transfusion"),
    (1488, "Parkinsons"),
    (1510, "WDBC"),
]
DATASET_IDS = [d for d, _ in DATASETS]

SHOTS = [1, 5]
SEEDS = list(range(20))

# Limit BLAS/OMP threads per subprocess to avoid oversubscription when many
# workers run in parallel.
THREAD_ENV = {
    "OMP_NUM_THREADS":      "1",
    "MKL_NUM_THREADS":      "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS":  "1",
    "MKL_DYNAMIC":          "FALSE",
}


def perf_path(model, dataset_id, shot, seed):
    return os.path.join(
        WORKSPACE_DIR,
        f"results/seed={seed}/shot={shot}/model={model}/data={dataset_id}/performance.npy",
    )


def run_one(task):
    """Run a single (model, dataset_id, shot, seed) experiment in a worker process."""
    model, dataset_id, shot, seed = task
    target = perf_path(model, dataset_id, shot, seed)

    cmd = [
        sys.executable, "main.py",
        "--gpu_id=0",
        f"--openml_id={dataset_id}",
        f"--shot={shot}",
        f"--seed={seed}",
        f"--config_filename={model}.yaml",
    ]
    env = os.environ.copy()
    env.update(THREAD_ENV)

    t0 = time.time()
    try:
        subprocess.run(cmd, cwd=WORKSPACE_DIR, env=env,
                       capture_output=True, text=True, timeout=7200)
        if os.path.exists(target):
            return (model, dataset_id, shot, seed, "OK", time.time() - t0)

        # One automatic retry on first failure
        subprocess.run(cmd, cwd=WORKSPACE_DIR, env=env,
                       capture_output=True, text=True, timeout=7200)
        if os.path.exists(target):
            return (model, dataset_id, shot, seed, "RETRY_OK", time.time() - t0)

        return (model, dataset_id, shot, seed, "PARSE_FAIL", time.time() - t0)
    except subprocess.TimeoutExpired:
        return (model, dataset_id, shot, seed, "TIMEOUT", time.time() - t0)
    except Exception as exc:
        return (model, dataset_id, shot, seed, f"ERR:{exc}", time.time() - t0)


def main():
    parser = argparse.ArgumentParser(description="Full FeSTA experiment sweep")
    parser.add_argument("--workers", type=int, default=8,
                        help="Parallel worker processes (default: 8). "
                             "With OMP_NUM_THREADS=1 each worker uses 1 core.")
    parser.add_argument("--skip_aggregate", action="store_true",
                        help="Skip running aggregate_results.py after the sweep.")
    args = parser.parse_args()

    all_tasks = [
        (model, dataset_id, shot, seed)
        for model in MODELS
        for dataset_id in DATASET_IDS
        for shot in SHOTS
        for seed in SEEDS
    ]

    cached  = [t for t in all_tasks if os.path.exists(perf_path(*t))]
    pending = [t for t in all_tasks if not os.path.exists(perf_path(*t))]
    total   = len(all_tasks)

    print(f"\n{'='*90}")
    print(f"FeSTA Full Experiment Sweep — {args.workers} parallel workers")
    print(f"Models   : {', '.join(MODELS)}")
    print(f"Datasets : {', '.join(str(d) for d in DATASET_IDS)}")
    print(f"Shots    : {SHOTS}  |  Seeds: {len(SEEDS)} (0-{len(SEEDS)-1})")
    print(f"Total    : {total}  |  Cached: {len(cached)}  |  To run: {len(pending)}")
    print(f"Started  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*90}\n", flush=True)

    log_file = os.path.join(WORKSPACE_DIR, "run_full_experiment.log")
    with open(log_file, "w") as lf:
        lf.write(f"start={datetime.now().isoformat()} workers={args.workers} "
                 f"total={total} cached={len(cached)} to_run={len(pending)}\n")

    if not pending:
        print("All results already cached — nothing to run.")
    else:
        start      = time.time()
        done       = 0
        failed     = 0
        run_times  = []

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_one, task): task for task in pending}

            for future in as_completed(futures):
                model, dataset_id, shot, seed, status, dt = future.result()
                done += 1
                run_times.append(dt)

                elapsed   = timedelta(seconds=int(time.time() - start))
                remaining = len(pending) - done
                if run_times and remaining > 0:
                    avg_t   = sum(run_times) / len(run_times)
                    eta_str = str(timedelta(seconds=int(avg_t * remaining / args.workers)))
                else:
                    eta_str = "---"

                line = (
                    f"[{done:4d}/{len(pending)}] elapsed={elapsed} ETA={eta_str} | "
                    f"model={model:12s} data={dataset_id:4d} shot={shot} seed={seed:2d} "
                    f"| {status:10s} ({dt:5.1f}s)"
                )
                print(line, flush=True)
                with open(log_file, "a") as lf:
                    lf.write(line + "\n")

                if status not in ("OK", "RETRY_OK"):
                    failed += 1

        wall = time.time() - start
        avg_run = sum(run_times) / len(run_times) if run_times else 0
        print(f"\n{'='*90}")
        print(f"Sweep done.  OK: {done - failed}/{len(pending)}  |  Failed: {failed}/{len(pending)}")
        print(f"Elapsed: {timedelta(seconds=int(wall))}  |  "
              f"Throughput: {done / (wall / 3600):.1f} runs/h  |  "
              f"Avg/run: {avg_run:.1f}s")
        print(f"{'='*90}\n")

    # Aggregate results into CSV
    if not args.skip_aggregate:
        print("Running aggregate_results.py …\n")
        agg_result = subprocess.run(
            [sys.executable, "aggregate_results.py"],
            cwd=WORKSPACE_DIR,
        )
        if agg_result.returncode == 0:
            print("\naggregate_results.csv written successfully.")
        else:
            print("\nWarning: aggregate_results.py exited with an error.",
                  file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())

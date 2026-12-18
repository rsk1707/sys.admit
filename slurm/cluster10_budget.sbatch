#!/bin/bash
#SBATCH --job-name=cluster10-budget
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=11:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/cluster10_budget_%j.out
#SBATCH --error=logs/cluster10_budget_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

python - <<'PYEOF'
import csv
import os
import time

from cache_research.core import (
    Request,
    LRUCache,
    Metrics,
    FrequencyThreshold,
    counterfactual,
    step,
)
from cache_research.real_trace import iter_requests

# Targets the full 500,000-request window (matching cluster3, for
# consistency/comparability) but is capped by the job's own walltime, not
# an artificially small MAX_RECORDS. Streaming writes mean whatever
# position this reaches by the cutoff is real, complete, usable data --
# see docs/decision_log.md Finding 7 for why the full window is unlikely
# to finish, and why that is an acceptable, documented outcome rather than
# a failure.
PATH = os.environ["TWITTER_TRACE_ROOT"] + "/cluster10.oracleGeneral.sample100.zst"
CAPACITY = 55068   # 1% of cluster10 working set, matches docs/decision_log.md Finding 6
HORIZON = 500
MAX_RECORDS = 500_000
PROGRESS_EVERY = 5_000
OUT_PATH = "results/real_trace/cluster10_horizon500_budget.csv"


def generate_dataset_streaming(trace, cache_capacity, horizon, output_path, progress_every):
    policy = FrequencyThreshold(3)
    cache = LRUCache(cache_capacity)
    main_metrics = Metrics()
    n_rows = 0
    writer = None
    t_start = time.time()

    with open(output_path, "w", newline="") as file:
        for j, request in enumerate(trace):
            has_full_horizon = j + horizon < len(trace)
            if has_full_horizon and not cache.contains(request.key):
                future = trace[j + 1:j + 1 + horizon]
                cf = counterfactual(
                    cache, request, future,
                    continuation=policy, history=trace[:j],
                )
                row = {
                    "trace_position": j,
                    "object_id": request.key,
                    **cf.features.as_dict(),
                    "net_hit_benefit": cf.net_hit_benefit,
                    "net_byte_hit_benefit": cf.net_byte_hit_benefit,
                }
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                n_rows += 1
                if n_rows % progress_every == 0:
                    file.flush()
                    elapsed = time.time() - t_start
                    rate = elapsed / n_rows * 1000
                    print(
                        f"    {n_rows} examples, trace position {j}/{len(trace)}, "
                        f"{elapsed:.1f}s elapsed, {rate:.2f} ms/example (cumulative avg)",
                        flush=True,
                    )
            step(cache, request, main_metrics, policy)
        file.flush()

    return n_rows


print("=== cluster10 (budget-capped, target 500000) ===", flush=True)
t0 = time.time()
trace = [Request(key=str(oid), size=size)
         for oid, size in iter_requests(PATH, max_records=MAX_RECORDS)]
print(f"  loaded {len(trace)} requests in {time.time() - t0:.1f}s", flush=True)

t0 = time.time()
n_rows = generate_dataset_streaming(
    trace, cache_capacity=CAPACITY, horizon=HORIZON,
    output_path=OUT_PATH, progress_every=PROGRESS_EVERY,
)
elapsed = time.time() - t0
print(
    f"  FINISHED cluster10: {n_rows} examples in {elapsed:.1f}s "
    f"-> {OUT_PATH}",
    flush=True,
)
print("Done.", flush=True)
PYEOF

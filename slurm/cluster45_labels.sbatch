#!/bin/bash
#SBATCH --job-name=cluster45-labels
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/cluster45_labels_%j.out
#SBATCH --error=logs/cluster45_labels_%j.err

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

# cluster45: chosen as intermediate between cluster3 and cluster10 on both
# churn (181,140 vs 11,400/250,015 unique objects @500k) and object-size
# diversity (mean 53.3 bytes, CV 1.13, vs cluster10's ~0 and cluster3's
# 2.25). Targets the full 500,000-request window (same as cluster3) but
# is walltime-capped, same budget-capped approach as cluster10 (Finding 7)
# -- streaming writes mean whatever position is reached by the cutoff is
# real, usable data. Capacity (96,548 bytes) is 1% of the FULL intended
# working set (181,140 unique objects x 53.3 mean bytes), matching the
# convention used for cluster3 and cluster10, not the smaller 50k-window
# figure from an earlier, more conservative version of this job.
PATH = os.environ["TWITTER_TRACE_ROOT"] + "/cluster45.oracleGeneral.sample100.zst"
CAPACITY = 96548
HORIZON = 500
MAX_RECORDS = 500_000
PROGRESS_EVERY = 2_500
OUT_PATH = "results/real_trace/cluster45_horizon500.csv"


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


print("=== cluster45 ===", flush=True)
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
    f"  FINISHED cluster45: {n_rows} examples in {elapsed:.1f}s -> {OUT_PATH}",
    flush=True,
)
print("Done.", flush=True)
PYEOF

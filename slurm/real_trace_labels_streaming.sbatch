#!/bin/bash
#SBATCH --job-name=real-trace-labels-stream
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/real_trace_stream_%j.out
#SBATCH --error=logs/real_trace_stream_%j.err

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

TRACE_ROOT = os.environ["TWITTER_TRACE_ROOT"]
OUT_ROOT = "results/real_trace"

# Same clusters/capacities as the original run (docs/decision_log.md
# Finding 6). This version differs only in HOW it writes: incrementally,
# not all-at-once at the end, so a walltime cutoff still leaves usable
# partial results on disk, and prints progress so we're never blind again.
configs = [
    {"name": "cluster3", "path": f"{TRACE_ROOT}/cluster3.oracleGeneral.sample100.zst", "capacity": 12673},
    {"name": "cluster10", "path": f"{TRACE_ROOT}/cluster10.oracleGeneral.sample100.zst", "capacity": 55068},
]

HORIZON = 500
MAX_RECORDS = 500_000
PROGRESS_EVERY = 5_000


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
                        f"{elapsed:.1f}s elapsed, {rate:.2f} ms/example",
                        flush=True,
                    )
            step(cache, request, main_metrics, policy)
        file.flush()

    return n_rows


for cfg in configs:
    print(f"=== {cfg['name']} ===", flush=True)
    t0 = time.time()
    trace = [Request(key=str(oid), size=size)
             for oid, size in iter_requests(cfg["path"], max_records=MAX_RECORDS)]
    print(f"  loaded {len(trace)} requests in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    out_path = f"{OUT_ROOT}/{cfg['name']}_horizon{HORIZON}_stream.csv"
    n_rows = generate_dataset_streaming(
        trace, cache_capacity=cfg["capacity"], horizon=HORIZON,
        output_path=out_path, progress_every=PROGRESS_EVERY,
    )
    elapsed = time.time() - t0
    print(
        f"  FINISHED {cfg['name']}: {n_rows} examples in {elapsed:.1f}s "
        f"-> {out_path}",
        flush=True,
    )

print("Done.", flush=True)
PYEOF

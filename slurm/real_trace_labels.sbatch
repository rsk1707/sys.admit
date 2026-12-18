#!/bin/bash
#SBATCH --job-name=real-trace-labels
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/real_trace_%j.out
#SBATCH --error=logs/real_trace_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

python - <<'PYEOF'
import time
from cache_research.core import Request
from cache_research.dataset import generate_dataset
from cache_research.real_trace import iter_requests

TRACE_ROOT = os.environ["TWITTER_TRACE_ROOT"]
OUT_ROOT = "results/real_trace"

# Capacities match the eviction-age calibration already logged in
# docs/decision_log.md (Finding 6): cluster3 @ 1% of its working set is a
# reasonable match for horizon=500; cluster10 @ 1% of its working set is
# the smallest capacity tested there, and still undercaptures true
# eviction age at horizon=500 -- documented, known limitation, not a bug.
configs = [
    {"name": "cluster3", "path": f"{TRACE_ROOT}/cluster3.oracleGeneral.sample100.zst", "capacity": 12673},
    {"name": "cluster10", "path": f"{TRACE_ROOT}/cluster10.oracleGeneral.sample100.zst", "capacity": 55068},
]

HORIZON = 500
MAX_RECORDS = 500_000

for cfg in configs:
    print(f"=== {cfg['name']} ===", flush=True)
    t0 = time.time()
    trace = [Request(key=str(oid), size=size)
             for oid, size in iter_requests(cfg["path"], max_records=MAX_RECORDS)]
    print(f"  loaded {len(trace)} requests in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    out_path = f"{OUT_ROOT}/{cfg['name']}_horizon{HORIZON}.csv"
    n_rows = generate_dataset(
        trace,
        cache_capacity=cfg["capacity"],
        horizon=HORIZON,
        output_path=out_path,
    )
    elapsed = time.time() - t0
    print(
        f"  generated {n_rows} examples in {elapsed:.1f}s "
        f"({elapsed / max(n_rows, 1) * 1000:.2f} ms/example) -> {out_path}",
        flush=True,
    )

print("Done.", flush=True)
PYEOF

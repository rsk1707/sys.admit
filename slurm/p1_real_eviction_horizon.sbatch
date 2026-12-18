#!/bin/bash
#SBATCH --job-name=p1-real-horizon
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/p1_real_horizon_%j.out
#SBATCH --error=logs/p1_real_horizon_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs results/horizon

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

python scripts/analyze_eviction_horizon.py --mode real \
    --trace "${TRACE_ROOT}/cluster3.oracleGeneral.sample100.zst" \
    --capacity 12673 --max-records 500000 \
    --out results/horizon/real_cluster3.json

python scripts/analyze_eviction_horizon.py --mode real \
    --trace "${TRACE_ROOT}/cluster10.oracleGeneral.sample100.zst" \
    --capacity 55068 --max-records 500000 \
    --out results/horizon/real_cluster10.json

python scripts/analyze_eviction_horizon.py --mode real \
    --trace "${TRACE_ROOT}/cluster45.oracleGeneral.sample100.zst" \
    --capacity 96548 --max-records 500000 \
    --out results/horizon/real_cluster45.json

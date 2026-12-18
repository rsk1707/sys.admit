#!/bin/bash
#SBATCH --job-name=p0-real-policies
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/p0_real_policies_%j.out
#SBATCH --error=logs/p0_real_policies_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

python scripts/evaluate_real_policies.py \
    --out results/real_trace/real_policy_evaluation.csv

python scripts/evaluate_real_policies.py --byte-proxy \
    --out results/real_trace/real_policy_evaluation_byteproxy.csv

# Group 2 diagnostic (decision_log.md Finding 26, Diagnostic 2): per-cluster
# oracle-calibrated threshold instead of the 0.0 this script has always
# used. Tests how much of cluster10/cluster45's hit-rate gap is "wrong
# threshold we never tried" vs. a genuine ranking failure.
python scripts/evaluate_real_policies.py --calibrate \
    --out results/real_trace/real_policy_evaluation_calibrated.csv

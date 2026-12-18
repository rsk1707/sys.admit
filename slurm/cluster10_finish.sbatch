#!/bin/bash
#SBATCH --job-name=cluster10-finish
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=4-00:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/cluster10_finish_%j.out
#SBATCH --error=logs/cluster10_finish_%j.err

# Verify --time against this partition's actual max before relying on it:
#   sinfo -p standard -o "%P %l"
# If the real max is shorter, just resubmit this same script after it's cut
# off -- generate_real_labels.py resumes automatically from the existing
# output file (currently at trace_position 285,004 / 500,000).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

python scripts/generate_real_labels.py \
    --trace "${TRACE_ROOT}/cluster10.oracleGeneral.sample100.zst" \
    --capacity 55068 \
    --horizon 500 \
    --max-records 500000 \
    --output results/real_trace/cluster10_horizon500_budget.csv

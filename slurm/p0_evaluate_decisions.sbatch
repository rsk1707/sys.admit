#!/bin/bash
#SBATCH --job-name=p0-decisions
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/p0_decisions_%j.out
#SBATCH --error=logs/p0_decisions_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

python scripts/evaluate_decisions.py \
    --out results/real_trace/real_decision_evaluation.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics.csv

python scripts/evaluate_decisions.py --byte-proxy \
    --out results/real_trace/real_decision_evaluation_byteproxy.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_byteproxy.csv

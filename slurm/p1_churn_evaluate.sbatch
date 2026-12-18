#!/bin/bash
#SBATCH --job-name=p1-churn-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/p1_churn_eval_%j.out
#SBATCH --error=logs/p1_churn_eval_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/policies/val_churn

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

# Same frozen synthetic model and scales (fit on non-churn TRAIN traces) as
# the original val-split evaluation -- deliberately NOT refit on churn data,
# since the question is whether the existing pipeline holds up under churn
# it never saw, not how well a churn-specific model would do.
python scripts/evaluate_policies.py --split val \
    --data-root dataset/experiments_churn \
    --output-dir results/policies/val_churn

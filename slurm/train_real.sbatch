#!/bin/bash
#SBATCH --job-name=train-real
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/train_real_%j.out
#SBATCH --error=logs/train_real_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs models

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

# Retrain with the cluster10-validation-leak fix (decision_log.md Finding
# 22, item 2): early stopping now uses a held-out slice of cluster3's own
# rows instead of cluster10, so cluster10 and cluster45 are both genuinely
# unseen check clusters in every script that loads this checkpoint
# afterward (evaluate_decisions.py, evaluate_objective_switch.py,
# evaluate_real_policies.py). Run this BEFORE re-running those -- it
# overwrites models/mlp_real_multioutput_v1.pt.
python scripts/train_real.py

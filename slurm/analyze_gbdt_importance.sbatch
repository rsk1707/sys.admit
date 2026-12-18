#!/bin/bash
#SBATCH --job-name=gbdt-importance
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/gbdt_importance_%j.out
#SBATCH --error=logs/gbdt_importance_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

# Finding 34 follow-up: confirms or refutes the leakage-vs-independent-
# structure hypothesis for why GBDT swapped which target transfers well
# on cluster10 (hit AUC 0.056->0.977, byte AUC 0.970->0.126), directly
# from the model via permutation importance (scored by AUC, consistent
# with every other number in this project) and partial dependence.
# Time budget generous (1h) given uncertainty about permutation_importance's
# cost on cluster10's 499,487 rows x 9 features x 10 repeats x 2 targets --
# tune down once the actual runtime is known.
python scripts/analyze_gbdt_importance.py

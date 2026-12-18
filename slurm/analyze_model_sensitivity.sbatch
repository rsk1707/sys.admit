#!/bin/bash
#SBATCH --job-name=model-sensitivity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/model_sensitivity_%j.out
#SBATCH --error=logs/model_sensitivity_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

# Group 2 diagnostic (decision_log.md Finding 26, Diagnostic 1): does the
# model actually lean on historical_frequency for net_hit_benefit and on
# object_size for net_byte_hit_benefit, as the raw correlations suggest?
# Only reads the label CSVs already in the repo plus the checkpoint --
# no raw trace files needed. Cheap: pure NumPy forward passes.
python scripts/analyze_model_sensitivity.py

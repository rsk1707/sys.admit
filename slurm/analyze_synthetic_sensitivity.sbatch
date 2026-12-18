#!/bin/bash
#SBATCH --job-name=synth-sensitivity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/synth_sensitivity_%j.out
#SBATCH --error=logs/synth_sensitivity_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

# Group 2 item E (decision_log.md Finding 29): does the synthetic model
# over-rely on historical_frequency relative to recent_frequency/
# decayed_frequency, consistent with the correlation-magnitude shift
# already found locally (no normalization crush, no sign flips -- a
# different mechanism from A/B/C)? Only reads CSVs already in the repo
# plus the checkpoint -- no raw trace regeneration needed.
python scripts/analyze_synthetic_sensitivity.py

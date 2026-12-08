#!/bin/bash
#SBATCH --job-name=p1-synth-test-horizon
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --account=dkoutra0
#SBATCH --partition=standard
#SBATCH --output=logs/p1_synth_%j.out
#SBATCH --error=logs/p1_synth_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/policies/test

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

# Held-out synthetic test split (54 traces, never touched during development).
# This is the only P1 item that actually needs Torch/pandas -- the horizon
# diagnostic (synthetic side) was already run locally with just NumPy and its
# results are already under results/horizon/.
#
# NOTE: unlike the real-data scripts, this one is NOT wired to the new O(1)
# FeatureTracker -- it still full-history-scans per learned-policy replay (15
# configs/trace: 5 write weights x 3 preferences). Measured ~1.1 min/trace on
# a prior timed-out run (27/54 traces in 30 min); 2h budgeted with margin.
python scripts/evaluate_policies.py --split test

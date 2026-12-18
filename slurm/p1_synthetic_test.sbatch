#!/bin/bash
#SBATCH --job-name=p1-synth-test-horizon
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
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
# Previously timed out at the default 30min walltime (27/54 traces) because
# this script's LearnedAdmission class duplicated the old O(n)
# extract_features() scan instead of using the O(1) FeatureTracker the
# real-data scripts already use (Finding 22, item 4). Now wired to the same
# cache_research.learned.LearnedAdmissionPolicy; 2h budget left in place as
# margin rather than re-tuned down against the fix.
python scripts/evaluate_policies.py --split test

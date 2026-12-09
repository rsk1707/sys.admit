#!/bin/bash
#SBATCH --job-name=p0-switch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --account=dkoutra0
#SBATCH --partition=standard
#SBATCH --output=logs/p0_switch_%j.out
#SBATCH --error=logs/p0_switch_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:-/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100}"

python scripts/evaluate_objective_switch.py \
    --out results/real_trace/real_objective_switch.csv

python scripts/evaluate_objective_switch.py --no-calibrate \
    --out results/real_trace/real_objective_switch_uncalibrated.csv

# Attempted fix for the switch-collapse negative finding (Finding 20.4):
# recalibrate the threshold periodically against the replay's own recent
# utility distribution instead of fixing it once offline (Finding 22.1).
python scripts/evaluate_objective_switch.py --adaptive \
    --out results/real_trace/real_objective_switch_adaptive.csv

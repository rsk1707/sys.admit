#!/bin/bash
#SBATCH --job-name=blend-weights-mlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --account=dkoutra0
#SBATCH --partition=standard
#SBATCH --output=logs/blend_weights_mlp_%j.out
#SBATCH --error=logs/blend_weights_mlp_%j.err

# decision_log.md Finding 50. Fine-tunes theta_1 from theta_0 on a prefix
# of cluster10 (cheap -- same order as train_real_mmoe.sbatch's ~113k-row
# 1000-epoch loop, "expect well under an hour"), then sweeps 11 betas x 3
# preferences x 2 write_weights = 66 full live replays of cluster10's
# ~500k-request trace. No prior timing reference exists for the replay
# portion -- 4h is a guess with headroom, not a measured estimate. If this
# runs long, the cheapest trim is narrowing PREFERENCES/WRITE_WEIGHTS in
# scripts/blend_weights_mlp.py for a first pass, not resubmitting as-is.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:-/scratch/engin_root/engin1/srikrish/sys-admit/twitter_traces/sample100}"

python scripts/blend_weights_mlp.py

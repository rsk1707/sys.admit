#!/bin/bash
#SBATCH --job-name=train-mmoe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/train_mmoe_%j.out
#SBATCH --error=logs/train_mmoe_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs models results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

# First MMoE run (decision_log.md Finding 39): 8 experts, expert_hidden=32,
# cluster3-only training, cluster10/cluster45 both held out -- same data
# and discipline as the baseline MLP (Finding 24) and GBDT (Finding 33),
# so any difference is attributable to the architecture change alone.
# CPU-only (no .to(device) anywhere in this pipeline); training itself is
# a 1000-epoch full-batch loop over ~113k rows, expect well under an hour.
python scripts/train_real_mmoe.py

python scripts/evaluate_decisions.py --model-type mmoe \
    --checkpoint models/mmoe_real_multioutput_v1.pt \
    --out results/real_trace/real_decision_evaluation_mmoe.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_mmoe.csv

python scripts/evaluate_real_policies.py --model-type mmoe \
    --checkpoint models/mmoe_real_multioutput_v1.pt \
    --out results/real_trace/real_policy_evaluation_mmoe.csv

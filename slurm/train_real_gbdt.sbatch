#!/bin/bash
#SBATCH --job-name=train-real-gbdt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/train_real_gbdt_%j.out
#SBATCH --error=logs/train_real_gbdt_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs models results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

# Model-experimentation branch (decision_log.md Finding 33): GBDT trained
# on the exact same cluster3-only data/held-out-cluster discipline as the
# MLP baseline (Finding 24), so any numeric difference is attributable to
# the architecture change alone. CPU-only (no GPU request) -- training is
# seconds, not hours (sklearn HistGradientBoostingRegressor on ~130k rows).
python scripts/train_real_gbdt.py

# Same decision-level diagnostic Finding 24 used for the MLP, pointed at
# the GBDT checkpoint, writing to separate *_gbdt.csv paths.
python scripts/evaluate_decisions.py --model-type gbdt \
    --checkpoint models/gbdt_real_multioutput_v1.joblib \
    --out results/real_trace/real_decision_evaluation_gbdt.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_gbdt.csv

# Same end-to-end live-replay evaluation, GBDT checkpoint. NOTE: GBDT
# .predict() has higher per-call overhead than the MLP's NumPy forward
# pass (tree traversal vs. two matrix multiplies) -- budgeted extra time
# above (2h vs. the MLP's 1h) in case this run is noticeably slower;
# measure before assuming it's a deployment blocker (Finding 19's own
# lesson: measure, don't guess).
python scripts/evaluate_real_policies.py --model-type gbdt \
    --checkpoint models/gbdt_real_multioutput_v1.joblib \
    --out results/real_trace/real_policy_evaluation_gbdt.csv

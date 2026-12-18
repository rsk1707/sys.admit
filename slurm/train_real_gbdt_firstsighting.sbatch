#!/bin/bash
#SBATCH --job-name=train-gbdt-firstsighting
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_ACCOUNT_HERE
#SBATCH --partition=standard
#SBATCH --output=logs/train_gbdt_firstsighting_%j.out
#SBATCH --error=logs/train_gbdt_firstsighting_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[ -f "${SLURM_SUBMIT_DIR}/env.sh" ] && source "${SLURM_SUBMIT_DIR}/env.sh"
mkdir -p logs models results/real_trace

module load python/3.12.1
source ~/cad-venv/bin/activate

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export TWITTER_TRACE_ROOT="${TWITTER_TRACE_ROOT:?Set TWITTER_TRACE_ROOT in env.sh -- copy env.example.sh to env.sh and edit it first.}"

# Finding 36 fix attempt: adds is_first_sighting (derived from
# historical_frequency==0, no label regeneration) to separate "never
# seen before" from "seen long ago" -- time_since_last_access's shared
# sentinel value for both was the confirmed cause of cluster10's
# byte-benefit AUC collapsing to 0.126. Writes a SEPARATE checkpoint;
# the baseline GBDT (Finding 33/34/36) is untouched.
python scripts/train_real_gbdt.py --feature-set first_sighting

python scripts/evaluate_decisions.py --model-type gbdt \
    --checkpoint models/gbdt_real_multioutput_firstsighting_v1.joblib \
    --out results/real_trace/real_decision_evaluation_gbdt_firstsighting.csv \
    --diag-out results/real_trace/real_label_auc_diagnostics_gbdt_firstsighting.csv

python scripts/evaluate_real_policies.py --model-type gbdt \
    --checkpoint models/gbdt_real_multioutput_firstsighting_v1.joblib \
    --out results/real_trace/real_policy_evaluation_gbdt_firstsighting.csv

#!/bin/bash
# Personal environment configuration for the real-trace (Twitter) pipeline.
#
# Copy this file to env.sh (gitignored -- it will not be committed) and
# edit the value below to point at your own copy of the traces:
#
#   cp env.example.sh env.sh
#   <edit env.sh>
#
# Every Slurm script under slurm/ that touches the raw traces sources
# env.sh automatically if it exists. If you are running a script directly
# (not via sbatch), source it yourself first:
#
#   source env.sh
#   python scripts/evaluate_real_policies.py
#
# See README.md's "Real-Trace Data Access" section for how to download
# the traces this variable should point at.

# Directory containing the six clusters' sample100 trace files
# (cluster3.oracleGeneral.sample100.zst, cluster10.oracleGeneral.sample100.zst,
# cluster45..., cluster49..., cluster50..., cluster53...).
export TWITTER_TRACE_ROOT="/path/to/twitter_traces/sample100"

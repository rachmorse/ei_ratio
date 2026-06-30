#!/bin/bash
#SBATCH --job-name=preproc          # overridden below per cohort
#SBATCH --partition=neuro_q
#SBATCH --nodes=1                   # all workers share one node
#SBATCH --cpus-per-task=21          # one core per worker (matches N_WORKERS=21), no oversubscription
#SBATCH --mem=160G                  # 8G x 21 workers; guarantees worst-case per-subject peak
#SBATCH --time=48:00:00
#SBATCH --output=preproc_fmri/logs/%x_%j.log   # %x=job name (cohort), %j=job id; stderr folded in
#SBATCH --error=preproc_fmri/logs/%x_%j.log

# Runs one cohort's preprocessing as a single SLURM job on a compute node.
# run_preproc.py's own Pool fans out across N_WORKERS subjects in parallel,
# and prints its pass/fail summary at the end of this one log file.
#
# Submit (from the repo root):
#   sbatch --job-name=adni preproc_fmri/submit_preproc.sbatch adni
#   sbatch --job-name=bacs preproc_fmri/submit_preproc.sbatch bacs
#
# Test a single subject:
#   sbatch --job-name=testsub --cpus-per-task=2 preproc_fmri/submit_preproc.sbatch 000_S_0001

set -euo pipefail

# Reap MATLAB's lingering background daemon so the job exits cleanly
trap 'pkill -s 0 -f MathWorksServiceHost 2>/dev/null || true' EXIT

cd /home/jagust/rmorse/Desktop/hurst_exponent

COHORT="${1:?pass a cohort: adni or bacs}"

source venv/bin/activate
export N_WORKERS=1                           # Run serial, one subject at a time because of ERRORS in running subs in parallel (e.g. truncated outputs)
export PYTHONUNBUFFERED=1                    # flush prints live so progress/skips show in the log

echo "Running cohort '${COHORT}' on $(hostname) with N_WORKERS=${N_WORKERS}"
python preproc_fmri/run_preproc.py "$COHORT"

#!/bin/bash
#SBATCH --job-name=preproc          # overridden below per cohort
#SBATCH --partition=neuro_q
#SBATCH --account=neuro
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2           # one worker: single-threaded MATLAB plus the Python parent
#SBATCH --mem=16G                   # one subject peaks at about 9G
#SBATCH --time=48:00:00
#SBATCH --output=logs/preproc_fmri/slurm_%x_%j.out   # %x=job name (cohort), %j=job id. stderr folded in
#SBATCH --error=logs/preproc_fmri/slurm_%x_%j.out

# Runs one cohort's preprocessing as a single SLURM job on a compute node.
# run_preproc.py runs the subjects one at a time (N_WORKERS=1) and prints
# its pass/fail summary at the end of this log and its own run log
#
# Submit from the repo root (logs/preproc_fmri/ must exist):
#   sbatch --job-name=adni preproc_fmri/submit_preproc.sbatch adni
#   sbatch --job-name=bacs preproc_fmri/submit_preproc.sbatch bacs
#
# Test a single subject:
#   sbatch --job-name=testsub preproc_fmri/submit_preproc.sbatch 000_S_0001

set -euo pipefail

# Reap MATLAB's lingering background daemon to let the job exit cleanly
trap 'pkill -s 0 -f MathWorksServiceHost 2>/dev/null || true' EXIT

cd "$SLURM_SUBMIT_DIR"

COHORT="${1:?pass a cohort (adni or bacs) or a subject ID}"

source .venv/bin/activate
export N_WORKERS=1                           # Run serial, one subject at a time because of ERRORS in running subs in parallel (e.g., truncated outputs)
export PYTHONUNBUFFERED=1                    # flush prints live to show progress and skips in the log

echo "Running '${COHORT}' on $(hostname) with N_WORKERS=${N_WORKERS}"
python preproc_fmri/run_preproc.py "$COHORT"

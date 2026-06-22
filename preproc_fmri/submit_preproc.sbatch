#!/bin/bash
#SBATCH --job-name=preproc          # overridden below per cohort
#SBATCH --partition=neuro_q
#SBATCH --nodes=1                   # all workers share one node
#SBATCH --cpus-per-task=20          # cores = parallel subjects (20 fits every node; 24 limits to nc1/nc2)
#SBATCH --mem-per-cpu=4G            # 4G per core, so total RAM scales with --cpus-per-task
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
cd /home/jagust/rmorse/Desktop/hurst_exponent

COHORT="${1:?pass a cohort: adni or bacs}"

source venv/bin/activate
export N_WORKERS="${SLURM_CPUS_PER_TASK}"   # workers auto-match the cores SLURM has allocated

echo "Running cohort '${COHORT}' on $(hostname) with N_WORKERS=${N_WORKERS}"
python preproc_fmri/run_preproc.py "$COHORT"

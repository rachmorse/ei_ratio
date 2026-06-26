#!/bin/bash
#SBATCH --job-name=conn_denoise
#SBATCH --partition=neuro_q
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2          # CONN runs single-threaded per subject
#SBATCH --mem=16G                  # headroom for ADNI 976-volume 4D loads
#SBATCH --time=04:00:00
#SBATCH --output=conn_setup/logs/slurm/%A_%a.log   # %A array job id, %a task id
#SBATCH --error=conn_setup/logs/slurm/%A_%a.log

# Native-space CONN denoising as a Slurm job array, one subject per task.

set -euo pipefail

# Reap MATLAB's lingering background daemon so the task exits cleanly
trap 'pkill -s 0 -f MathWorksServiceHost 2>/dev/null || true' EXIT

cd /home/jagust/rmorse/Desktop/hurst_exponent
source venv/bin/activate

export FSLOUTPUTTYPE=NIFTI_GZ
export PYTHONUNBUFFERED=1

# CONN renders QC figures (e.g. ART screenshot); force headless Qt so MATLAB
# doesn't crash on nodes without a display.
export QT_QPA_PLATFORM=offscreen
unset DISPLAY

echo "Task ${SLURM_ARRAY_TASK_ID} on $(hostname), scratch ${TMPDIR}"
python conn_setup/run_conn_denoise.py --index "${SLURM_ARRAY_TASK_ID}" --scratch "${TMPDIR}"

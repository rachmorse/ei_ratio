# preproc_fmri

## Run order

1. `find_subjects_to_process.py`
2. `submit_preproc.sbatch` for each cohort. It runs `run_preproc.py`.
3. `coreg_qc.py` to rate the coregistration.
4. `exclude_unacceptable.py --apply`
5. `reslice_qc.py` to rate the resliced atlas.
6. `exclude_high_motion.py --apply`
7. `smooth_fmri.py`

## Running the pipeline

- `find_subjects_to_process.py`: Generates a list of subs who meet inclusion filters and keeps each subject's earliest qualifying fMRI session.
- `run_preproc.py`: Runs the per-subject fMRI preprocessing pipeline (the `pipeline_scripts/` steps below).
- `smooth_fmri.py`: Applies an 8mm FWHM smoothing with SPM.
- `submit_preproc.sbatch`: SLURM submission script that runs one cohort's preprocessing as a single job.

## Pipeline steps (`pipeline_scripts/`)

- `stc_multiband.m`: Slice-time correction (BACS only because ADNI has a low TR).
- `realign.m`: Motion-corrects the EPI frames to each other.
- `coregister_to_t1_bbr.py`: Boundary-based registration (BBR) of the EPI to a subject's native T1.
- `make_4d.m`: Merges the corrected frames into one 4D NIfTI.
- `segment_t1.m`: Tissue-segments the T1.
- `reslice_aparcaseg.m`: Resamples the aparc+aseg parcellation into BOLD space.
- `list_epis.m`: Lists a subject's EPI frames and checks their count.
- `run_cmd.m`: Runs a shell command and stops if it fails.

## Quality control

- `coreg_qc.py`: Renders a BOLD-to-T1 overlay PNG post coregistration and prompts for a manual rating.
- `reslice_qc.py`: Same rating workflow for the aparc+aseg atlas resliced onto BOLD.
- `exclude_unacceptable.py`: Moves subjects rated unacceptable in coreg QC so the subsequent pipeline skips them.
- `exclude_high_motion.py`: Moves subjects whose mean framewise displacement exceeds 0.5 mm so the subsequent pipeline skips them.
- `qc_common.py`: Shared constants and helpers used by the QC and exclusion scripts.

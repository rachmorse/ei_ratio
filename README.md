# Hurst Exponent Analysis

Computes and visualises the Hurst exponent (H) per brain region using resting-state fMRI timeseries data. Supports the Schaefer 400 and Desikan-Killiany (aparc+aseg) atlases across multiple cohorts and sessions.

## Table of Contents

- [Folders](#folders)
  - [preproc_fmri](#preproc_fmri)
  - [conn_setup](#conn_setup)
  - [native_space_schaefer](#native_space_schaefer)
  - [fmri_hurst](#fmri_hurst)
  - [pet_suvr](#pet_suvr)
- [Top-level scripts](#top-level-scripts)
- [Dependencies](#dependencies)

## Folders

### preproc_fmri
Native-space rsfMRI preprocessing with SPM12 for the BACS and ADNI cohorts.
- **Scripts:**
    - `find_subjects_to_process.py`: Scans the BACS and ADNI sources, applies inclusion filters (age, FTP PET within 180 days, recon-all 7.1), keeps each subject's earliest qualifying session, and writes `subjects_to_process.csv`.
    - `run_preproc.py`: Runs the per-subject pipeline (the `pipeline_scripts/` steps below) for the subjects in `subjects_to_process.csv`.
    - `smooth_fmri.py`: Applies an 8mm FWHM smoothing with SPM.
- **Pipeline scripts** (`pipeline_scripts/`, the steps called by `run_preproc.py`):
    - `stc_multiband.m`: Slice-time correction (BACS only; ADNI skips it given its low TR).
    - `realign.m`: Motion-corrects the EPI frames to each other.
    - `coregister_to_t1_bbr.py`: Boundary-based registration (BBR) of the EPI to the subject's native T1 using FreeSurfer `bbregister`.
    - `make_4d.m`: Merges the corrected frames into one 4D NIfTI.
    - `segment_t1.m`: Tissue-segments the T1 with SPM priors.
    - `reslice_aparcaseg.m`: Resamples the aparc+aseg parcellation into BOLD space.
- **QC scripts** (visual QC run after `run_preproc.py`):
    - `coreg_qc.py`: Renders a BOLD-to-T1 overlay PNG per subject and prompts for an acceptable/borderline/unacceptable rating, flagging high motion or BBR min-cost.
    - `reslice_qc.py`: Same rating workflow for the aparc+aseg resliced onto BOLD, for subjects that passed `coreg_qc.py`.
    - `exclude_unacceptable.py`: Moves subjects rated unacceptable in coreg QC into `excluded_coreg/` so the pipeline skips them (dry run unless `--apply`).
    - `exclude_high_motion.py`: Moves subjects whose mean framewise displacement exceeds 0.5 mm into `excluded_fwd/` so the pipeline skips them (dry run unless `--apply`).
    - `qc_common.py`: Shared constants and rating helpers used by both QC scripts.
- **`submit_preproc.sbatch`**: SLURM submission script that runs one cohort's preprocessing as a single job.

### conn_setup
Native-space CONN denoising (aCompCor, motion, scrubbing) of the smoothed BOLD.
- **Scripts:**
    - `build_denoise_manifest.py`: Builds the per-subject manifest of inputs CONN needs, writing `conn_denoise_manifest.csv`.
    - `run_conn_denoise.py`: Runs CONN Setup and denoising for one subject or all, writing the denoised `ds8` 4D BOLD.
    - `conn_denoise_subject.m`: MATLAB step that builds the single-subject CONN project and applies the denoising model.

### native_space_schaefer
- **Scripts:**
    - `fsaverage_t1_pet_fmri.py`: Projects the fsaverage Schaefer 400 atlas into each subject's native PET and/or BOLD space, with QC against the pipeline's raparc+aseg.
    - `schaefer_fmri_qc.py`: Same rating workflow for the Schaefer 400 atlas warped onto BOLD, for subjects that passed `reslice_qc.py`, flagging low Schaefer-on-cortex overlap.

### fmri_hurst
- **Scripts:**
    - `extract_timeseries.py`: Loops over the CONN-denoised native BOLD files to extract mean ROI timeseries per subject, writing one CSV per subject and atlas. Subjects whose existing CSV has the wrong ROI count are re-processed.
    - `hurst_exponent.py`: Loops over per-subject timeseries CSVs and runs a MATLAB-based maximum likelihood estimator (`bfn_mfin_ml` from the [nonfractal](https://github.com/wonsang/nonfractal) toolbox) to compute H for each ROI. Results are saved as per-subject CSVs.
    - `plot_hurst_brain.py`: Averages H across subjects and projects the values onto the brain surface using [yabplot](https://github.com/teanijarv/yabplot). For the Desikan-Killiany atlas, subcortical structures are also included.

### pet_suvr
- **Scripts:**
    - `compile_dataset.py`
    - `compute_suvr_change.py`
    - `extract_suvr.py`
    - `find_paired_subjects.py`
    - `plot_suvr_brain.py`

## Top-level scripts
- `hurst_suvr_spin_correlation.py`
- `schaefer400_to_dk_mapping.py`

## Dependencies

- Python: `numpy`, `pandas`, `matplotlib`, `nibabel`, `nilearn`, `yabplot`
- MATLAB with the [nonfractal](https://github.com/wonsang/nonfractal) and [WMTSA](https://atmos.washington.edu/~wmtsa/) toolboxes (WMTSA is a dependency of `bfn_mfin_ml` which uses it internally for wavelet transforms)

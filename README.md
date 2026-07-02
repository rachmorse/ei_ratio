# Hurst Exponent Analysis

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
Native-space rsfMRI preprocessing with SPM12 and Freesurfer 7.1.
- **Scripts:**
    - `find_subjects_to_process.py`: Generates a list of subs who meet inclusion filters (age, FTP PET within 180 days, recon-all 7.1), keeps each subject's earliest qualifying fMRI session, and writes `subjects_to_process.csv`.
    - `run_preproc.py`: Runs the per-subject fMRI preprocessing pipeline (the `pipeline_scripts/` steps below) for the subjects in `subjects_to_process.csv`.
    - `smooth_fmri.py`: Applies an 8mm FWHM smoothing with SPM.
- **Pipeline scripts**:
    - `stc_multiband.m`: Slice-time correction (BACS only; ADNI skips it given its low TR).
    - `realign.m`: Motion-corrects the EPI frames to each other.
    - `coregister_to_t1_bbr.py`: Boundary-based registration (BBR) of the EPI to the subject's native T1 using FreeSurfer.
    - `make_4d.m`: Merges the corrected frames into one 4D NIfTI.
    - `segment_t1.m`: Tissue-segments the T1 with SPM priors.
    - `reslice_aparcaseg.m`: Resamples the aparc+aseg parcellation into BOLD space.
- **Quality control scripts**:
    - `coreg_qc.py`: Renders a BOLD-to-T1 overlay PNG post coregistration and prompts for an acceptable/borderline/unacceptable manual rating.
    - `reslice_qc.py`: Same rating workflow for the aparc+aseg atlas resliced onto BOLD.
    - `exclude_unacceptable.py`: Moves subjects rated unacceptable in coreg QC into `excluded_coreg/` so the pipeline skips them.
    - `exclude_high_motion.py`: Moves subjects whose mean framewise displacement exceeds 0.5 mm into `excluded_fwd/` so the pipeline skips them.
    - `qc_common.py`: Shared constants and rating helpers used by both QC scripts.
- **`submit_preproc.sbatch`**: SLURM submission script that runs one cohort's preprocessing as a single job.

### conn_setup
- **Scripts:**
    - `build_denoise_manifest.py`: Builds the per-subject manifest of inputs CONN needs, writing `conn_denoise_manifest.csv`.
    - `conn_denoise_subject.m`: MATLAB step that builds the single-subject CONN project and applies the denoising model.
    - `run_conn_denoise.py`: Runs CONN setup and denoising for one subject or all.

### native_space_schaefer
- **Scripts:**
    - `fsaverage_t1_pet_fmri.py`: Projects the fsaverage Schaefer 400 atlas into each subject's native PET and/or BOLD space.
    - `schaefer_fmri_qc.py`: Same rating workflow for the Schaefer 400 atlas warped onto BOLD.

### fmri_hurst
- **Scripts:**
    - `extract_timeseries.py`: Loops over the preprocessed BOLD files to extract mean ROI timeseries per subject.
    - `hurst_exponent.py`: Loops over per-subject timeseries CSVs and runs a MATLAB-based maximum likelihood estimator (`bfn_mfin_ml` from the [nonfractal](https://github.com/wonsang/nonfractal) toolbox) to compute H for each ROI.
    - `plot_hurst_brain.py`: Averages H across subjects and projects the values onto the brain surface using [yabplot](https://github.com/teanijarv/yabplot).

### pet_suvr
- **Scripts:**
    - `extract_suvr.py`: Loops over the preprocessed native PET images to extract SUVR per subject.
    - `compute_suvr_change.py`: Calculates annual change in SUVR by region.
    - `plot_suvr_brain.py`: Averages SUVR across subjects and projects the values onto the brain surface.
    - `compile_dataset.py`: Creates a clean dataset with demographics, SUVR, and H data.

## Top-level scripts
- `hurst_suvr_spin_correlation.py`: Runs a Spearman test on average H vs SUVR and conducts a spin test to calculate significance.

## Dependencies

- Python: `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`, `nibabel`, `nilearn`, `neuromaps`, `yabplot`
- MATLAB with the [nonfractal](https://github.com/wonsang/nonfractal) and [WMTSA](https://atmos.washington.edu/~wmtsa/) toolboxes (WMTSA is a dependency of `bfn_mfin_ml` which uses it internally for wavelet transforms)

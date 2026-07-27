# Hurst Exponent Analysis

## Table of Contents

- [Folders](#folders)
  - [preproc_fmri](#preproc_fmri)
  - [conn_setup](#conn_setup)
  - [native_space_schaefer](#native_space_schaefer)
  - [fmri_hurst](#fmri_hurst)
  - [pet_suvr](#pet_suvr)
  - [results](#results)
- [Top-level scripts](#top-level-scripts)
- [Dependencies](#dependencies)

## Folders

### preproc_fmri
- **Scripts:**
    - `find_subjects_to_process.py`: Generates a list of subs who meet inclusion filters, keeps each subject's earliest qualifying fMRI session.
    - `run_preproc.py`: Runs the per-subject fMRI preprocessing pipeline (the `pipeline_scripts/` steps below) .
    - `smooth_fmri.py`: Applies an 8mm FWHM smoothing with SPM.
- **Pipeline scripts**:
    - `stc_multiband.m`: Slice-time correction (BACS only; ADNI skips because of low TR).
    - `realign.m`: Motion-corrects the EPI frames to each other.
    - `coregister_to_t1_bbr.py`: Boundary-based registration (BBR) of the EPI to a subject's native T1.
    - `make_4d.m`: Merges the corrected frames into one 4D NIfTI.
    - `segment_t1.m`: Tissue-segments the T1.
    - `reslice_aparcaseg.m`: Resamples the aparc+aseg parcellation into BOLD space.
- **Quality control scripts**:
    - `coreg_qc.py`: Renders a BOLD-to-T1 overlay PNG post coregistration and prompts for a manual rating.
    - `reslice_qc.py`: Same rating workflow for the aparc+aseg atlas resliced onto BOLD.
    - `exclude_unacceptable.py`: Moves subjects rated unacceptable in coreg QC so the subsequent pipeline skips them.
    - `exclude_high_motion.py`: Moves subjects whose mean framewise displacement exceeds 0.5 mm so the subsequent pipeline skips them.
    - `qc_common.py`: Shared constants and rating helpers used by both QC scripts.
- **`submit_preproc.sbatch`**: SLURM submission script that runs one cohort's preprocessing as a single job.

### conn_setup
- **Scripts:**
    - `build_denoise_manifest.py`: Builds the per-subject manifest of inputs CONN needs.
    - `conn_denoise_subject.m`: MATLAB step that builds the single-subject CONN project and applies the denoising model.
    - `run_conn_denoise.py`: Runs CONN setup and denoising.

### native_space_schaefer
- **Scripts:**
    - `fsaverage_t1_pet_fmri.py`: Projects the fsaverage Schaefer 400 atlas into each subject's native PET and/or BOLD space.
    - `schaefer_fmri_qc.py`: Same rating workflow for the Schaefer 400 atlas warped onto BOLD.

### fmri_hurst
- **Scripts:**
    - `extract_timeseries.py`: Extracts timeseries from preprocessed BOLD files.
    - `hurst_exponent.py`: Runs a MATLAB-based maximum likelihood estimator (`bfn_mfin_ml` from the [nonfractal](https://github.com/wonsang/nonfractal) toolbox) to compute Hurst (H).
    - `plot_hurst_brain.py`: Averages H and creates a brain surface plot.

### pet_suvr
- **Scripts:**
    - `extract_suvr.py`: Extracts SUVR from preprocessed native PET images.
    - `compute_suvr_change.py`: Calculates annual change in SUVR by region.
    - `plot_suvr_brain.py`: Averages SUVR and creates a brain surface plot.
    - `compile_dataset.py`: Creates a clean dataset with demographics, SUVR, and H data.

### results
- **Scripts:**
    - `meta_temporal_roi.py`: Builds a bilateral meta temporal ROI and extracts its Hurst exponent and tau SUVR.
    - `demographics_table.py`: Builds the Table 1 demographics table for the analysis cohort.
    - `hurst_tau_interaction_brain.py`: Fits the per-ROI models relating H, baseline tau, and annual tau change writing FDR result tables (Tables 2 to 5) and surface figures.
    - `plot_tau_change_scatter.py`: Creates the Figure 2 scatterplots of meta temporal ROI annual tau change against amyloid and against baseline tau.
    - `plot_tau_h_binned_slopes.py`: Creates the Figure 3 plot of the baseline-tau slope on tau change within deciles of H, alongside the meta temporal ROI surface.
- **`results.Rmd`**: R Markdown write-up that assembles the result tables and figures. Figure 1 comes from `plot_hurst_brain.py` and `plot_suvr_brain.py` in the folders above. Scripts write to the top-level `tables/` and `figures/` folders.

## Dependencies

- Python: `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`, `nibabel`, `nilearn`, `neuromaps`, `yabplot`
- R: `knitr` (for rendering `prelim_results.Rmd`)
- SPM, Freesurfer, CONN
- MATLAB with the [nonfractal](https://github.com/wonsang/nonfractal) and [WMTSA](https://atmos.washington.edu/~wmtsa/) toolboxes (WMTSA is a dependency of `bfn_mfin_ml` which uses it internally for wavelet transforms)

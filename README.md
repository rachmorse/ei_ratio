# Hurst Exponent Analysis

## Table of Contents

- [Setup](#setup)
- [Folders](#folders)
  - [shared](#shared)
  - [preproc_fmri](#preproc_fmri)
  - [conn_setup](#conn_setup)
  - [fmri_hurst](#fmri_hurst)
  - [pet_suvr](#pet_suvr)
  - [build_dataset](#build_dataset)
  - [results](#results)
- [Dependencies](#dependencies)

## Setup
- `config.py`: Holds the study settings, the input files, and the paths shared by more than one script.

## Folders

### shared
- **Modules:**
    - `dk_atlas.py`: Holds the Desikan-Killiany, including the meta temporal and PFC, labels and region names.
    - `fmri_preproc.py`: Holds the fMRI acquisition settings and builds each subject's preprocessing file paths.
    - `log_utils.py`: Sets up logging, writes each run's log to `logs/<code folder>/`, and builds the summary of failed subjects.
    - `roi_extraction.py`: Loads an atlas and image and extracts one value per atlas ROI.
    - `surface_utils.py`: Holds the final analysis cohort and the figure layout shared by the brain surface figures.

### preproc_fmri
- **Scripts:**
    - `find_subjects_to_process.py`: Generates a list of subs who meet inclusion filters and keeps each subject's earliest qualifying fMRI session.
    - `run_preproc.py`: Runs the per-subject fMRI preprocessing pipeline (the `pipeline_scripts/` steps below).
    - `smooth_fmri.py`: Applies an 8mm FWHM smoothing with SPM.
- **Pipeline scripts**:
    - `stc_multiband.m`: Slice-time correction (BACS only because ADNI has a low TR).
    - `realign.m`: Motion-corrects the EPI frames to each other.
    - `coregister_to_t1_bbr.py`: Boundary-based registration (BBR) of the EPI to a subject's native T1.
    - `make_4d.m`: Merges the corrected frames into one 4D NIfTI.
    - `segment_t1.m`: Tissue-segments the T1.
    - `reslice_aparcaseg.m`: Resamples the aparc+aseg parcellation into BOLD space.
    - `list_epis.m`: Lists a subject's EPI frames and checks their count.
    - `run_cmd.m`: Runs a shell command and stops if it fails.
- **Quality control scripts**:
    - `coreg_qc.py`: Renders a BOLD-to-T1 overlay PNG post coregistration and prompts for a manual rating.
    - `reslice_qc.py`: Same rating workflow for the aparc+aseg atlas resliced onto BOLD.
    - `exclude_unacceptable.py`: Moves subjects rated unacceptable in coreg QC so the subsequent pipeline skips them.
    - `exclude_high_motion.py`: Moves subjects whose mean framewise displacement exceeds 0.5 mm so the subsequent pipeline skips them.
    - `qc_common.py`: Shared constants and helpers used by the QC and exclusion scripts.
- **`submit_preproc.sbatch`**: SLURM submission script that runs one cohort's preprocessing as a single job.

### conn_setup
- **Scripts:**
    - `build_denoise_manifest.py`: Builds the per-subject manifest of inputs CONN needs.
    - `conn_denoise_subject.m`: MATLAB step that builds the single-subject CONN project and applies the denoising model.
    - `run_conn_denoise.py`: Runs CONN setup and denoising.

### fmri_hurst
- **Scripts:**
    - `extract_timeseries.py`: Extracts timeseries from preprocessed BOLD files.
    - `hurst_exponent.py`: Runs a MATLAB-based maximum likelihood estimator (`bfn_mfin_ml` from the [nonfractal](https://github.com/wonsang/nonfractal) toolbox) to compute Hurst (H).
    - `plot_hurst_brain.py`: Averages H and creates a brain surface plot.

### pet_suvr
- **Scripts:**
    - `extract_suvr.py`: Extracts SUVR from preprocessed native PET images.
    - `compute_suvr_change.py`: Calculates annual change in SUVR by region.
    - `plot_suvr_brain.py`: Averages SUVR and annual SUVR change per region across the pooled cohorts and plots each on the brain surface.

### build_dataset
- **Scripts:**
    - `compile_dataset.py`: Creates a clean dataset with demographics, SUVR, and H data.
    - `composite_rois.py`: Builds the bilateral meta temporal and PFC ROIs and extracts their tau SUVR and the meta temporal Hurst exponent.
    - `add_mmse.py`: Gathers MMSE scores, calculates the annual MMSE slope, and adds both to the compiled dataset.
    - `pet_qc_flags.py`: Flags the tau PET scans that failed QC or followed anti amyloid treatment, and reports which subjects have no usable amyloid scan.
    - `apply_qc_exclusions.py`: Drops the flagged SUVR values and refits the annual SUVR change.
    - `harmonize_combat.py`: Employs ComBat to harmonize the H values across cohorts.
- **`run_dataset_pipeline.py`**: Runs the scripts above in order as each one rewrites the compiled dataset in place.

### results
- **Scripts:**
    - `demographics_table.py`: Builds the demographics table for the analysis cohort.
    - `fit_all_models.py`: Fits the per-ROI, meta temporal ROI, and PFC models relating H, baseline tau, annual tau change and MMSE change, writing result tables.
    - `plot_utils.py`: Holds the plot style and drawing helpers shared by the figure scripts.
    - `plot_tau_change_scatter.py`: Creates scatterplots of meta temporal ROI and PFC annual tau change against amyloid and against baseline tau.
    - `plot_age_scatter.py`: Creates scatterplots of meta temporal ROI Hurst exponent, meta temporal tau, and PFC tau against age.
    - `plot_mmse_change_scatter.py`: Creates a scatterplot of annual MMSE change against the meta temporal ROI Hurst exponent.
    - `plot_tau_h_binned_slopes.py`: Creates simple slopes plots of baseline tau and amyloid on meta temporal and PFC tau change at the mean and +/- 1 SD of H.
    - `plot_surface_grid.py`: Combines the H, baseline tau, and tau change surface renders into one figure.
- **`results.Rmd`**: R Markdown write-up that assembles the result tables and figures. 

## Dependencies

- Python, R, SPM, FreeSurfer, CONN, FSL, MATLAB
- The [nonfractal](https://github.com/wonsang/nonfractal) and [WMTSA](https://atmos.washington.edu/~wmtsa/) toolboxes (WMTSA is a dependency of `bfn_mfin_ml` which uses it internally for wavelet transforms)

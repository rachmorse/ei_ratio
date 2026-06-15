# Hurst Exponent Analysis

Computes and visualises the Hurst exponent (H) per brain region using resting-state fMRI timeseries data. Supports the Schaefer 400 and Desikan-Killiany (aparc+aseg) atlases across multiple cohorts and sessions.

## Table of Contents

- [Folders](#folders)
  - [fmri_hurst](#fmri_hurst)
  - [pet_suvr](#pet_suvr)
- [Top-level scripts](#top-level-scripts)
- [Dependencies](#dependencies)

## Folders

### fmri_hurst
- **Scripts:**
    - `extract_timeseries.py`: Loops over preprocessed BOLD NIfTI files to extract mean ROI timeseries per subject. For `bbhi` and `bbhi senior` cohorts, subjects with excessive motion (>30% of frames exceeding 0.5 mm framewise displacement) are automatically excluded.
    - `hurst_exponent.py`: Loops over per-subject timeseries CSVs and runs a MATLAB-based maximum likelihood estimator (`bfn_mfin_ml` from the [nonfractal](https://github.com/wonsang/nonfractal) toolbox) to compute H for each ROI. Results are saved as per-subject CSVs.
    - `plot_hurst_brain.py`: Averages H across subjects and projects the values onto the brain surface using [yabplot](https://github.com/teanijarv/yabplot). For the Desikan-Killiany atlas, subcortical structures are also included.
    - `smooth_fmri.py`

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

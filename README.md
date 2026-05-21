# Hurst Exponent Analysis

Computes and visualises the Hurst exponent (H) per brain region using resting-state fMRI timeseries data parcellated with the Schaefer 200 + subcortical atlas.

## What it does

**`hurst_exponent.py`** — Loops over per-subject timeseries CSVs and runs a MATLAB-based maximum likelihood estimator (`bfn_mfin_ml` from the [nonfractal](https://github.com/wonsang/nonfractal) toolbox) to compute H for each of the 214 ROIs. Results are saved as per-subject CSVs.

**`plot_hurst_brain.py`** — Averages H across subjects and projects the values onto the brain surface using [yabplot](https://github.com/teanijarv/yabplot), producing a single PNG.

## Dependencies

- Python: `numpy`, `pandas`, `matplotlib`, `yabplot`
- MATLAB with the [nonfractal](https://github.com/wonsang/nonfractal) and [WMTSA](https://atmos.washington.edu/~wmtsa/) toolboxes (WMTSA is a dependency of `bfn_mfin_ml` which uses it internally for wavelet transforms)

## Input data

- **Timeseries:** `sub-*_ses-01_subcortical_schaefer200_timeseries.csv` — one row per volume/timepoint, one column per ROI 
- **Functional connectivity matrix:** any subject's functional connectivity matrix CSV used only to read ROI names

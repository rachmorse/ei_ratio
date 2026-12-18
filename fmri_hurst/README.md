# fmri_hurst

## Run order

1. `extract_timeseries.py`
2. `hurst_exponent.py`
3. `plot_hurst_brain.py` after `build_dataset/` because it reads the compiled dataset.

## Scripts

- `extract_timeseries.py`: Extracts timeseries from preprocessed BOLD files.
- `hurst_exponent.py`: Runs a MATLAB-based maximum likelihood estimator (`bfn_mfin_ml` from the [nonfractal](https://github.com/wonsang/nonfractal) toolbox) to compute the Hurst exponent.
- `plot_hurst_brain.py`: Averages the Hurst exponent and creates a brain surface plot.

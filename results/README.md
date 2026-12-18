# results

## Run order

1. `fit_all_models.py` and `demographics_table.py`
2. `plot_hurst_brain.py` in `fmri_hurst/` and `plot_suvr_brain.py` in `pet_suvr/`
3. The `plot_*.py` scripts
4. Knit `results.Rmd`.

## Scripts

- `demographics_table.py`: Builds the demographics table for the analysis cohort.
- `fit_all_models.py`: Fits all analyses and writes results to tables.
- `plot_utils.py`: Holds the plot style and drawing helpers shared by the figure scripts.
- `plot_tau_change_scatter.py`: Creates scatterplots of meta temporal ROI and PFC annual tau change against amyloid and against baseline tau.
- `plot_age_scatter.py`: Creates scatterplots of meta temporal ROI Hurst exponent, meta temporal tau, and PFC tau against age.
- `plot_mmse_change_scatter.py`: Creates a scatterplot of annual MMSE change against the meta temporal ROI Hurst exponent.
- `plot_tau_h_binned_slopes.py`: Creates simple slopes plots of baseline tau and amyloid on meta temporal and PFC tau change at levels of the Hurst exponent.
- `plot_surface_grid.py`: Combines the Hurst exponent, baseline tau, and tau change surface renders into one figure.
- `results.Rmd`: R Markdown write-up that assembles the result tables and figures.

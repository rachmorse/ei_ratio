# pet_suvr

## Run order

1. `extract_suvr.py`
2. `compute_suvr_change.py`
3. `plot_suvr_brain.py` after `build_dataset/` because it reads the compiled dataset.

## Scripts

- `extract_suvr.py`: Extracts SUVR from preprocessed native PET images.
- `compute_suvr_change.py`: Calculates annual change in SUVR by region.
- `plot_suvr_brain.py`: Plots mean SUVR and annual SUVR change per region on the brain surface.

# build_dataset

## Run order

1. `run_dataset_pipeline.py`. It runs every script below in the order listed.

## Scripts

- `compile_dataset.py`: Creates a clean dataset with demographics, SUVR, and Hurst exponent data.
- `composite_rois.py`: Builds the bilateral meta temporal and PFC ROIs and extracts their tau SUVR and the meta temporal Hurst exponent.
- `add_mmse.py`: Gathers MMSE scores, calculates the annual MMSE slope, and adds both to the compiled dataset.
- `pet_qc_flags.py`: Flags tau PET scans that failed QC or followed anti amyloid treatment.
- `apply_qc_exclusions.py`: Drops the flagged SUVR values and refits the annual SUVR change.
- `harmonize_combat.py`: Employs ComBat to harmonize the Hurst exponent values across cohorts.
- `run_dataset_pipeline.py`: Runs the scripts above in order as each one rewrites the compiled dataset in place.

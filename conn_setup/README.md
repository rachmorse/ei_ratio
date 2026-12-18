# conn_setup

## Run order

1. `build_denoise_manifest.py`
2. `run_conn_denoise.py --all`. It calls `conn_denoise_subject.m` for each subject.

## Scripts

- `build_denoise_manifest.py`: Builds the per-subject manifest of inputs CONN needs.
- `conn_denoise_subject.m`: MATLAB step that builds the single-subject CONN project and applies the denoising model.
- `run_conn_denoise.py`: Runs CONN setup and denoising.

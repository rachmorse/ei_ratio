# Excitation-inhibition ratio and tau

This repository holds the code for the paper "The excitation-inhibition ratio moderates tau accumulation in aging and Alzheimer's disease."

## Usage

The dataset is not included in this repository. All BACS data are available upon request, and ADNI data are publicly available [here](https://adni.loni.usc.edu/). The PET preprocessing is not included here (see [Landau et al. (2025)](https://doi.org/10.1002/alz.14378) for further details on the preprocessing).

Run the folders in this order:

1. `preproc_fmri/`: Preprocesses the resting state fMRI with SPM, FSL, and FreeSurfer.
2. `conn_setup/`: Denoises the preprocessed fMRI with CONN.
3. `fmri_hurst/`: Extracts regional timeseries and computes the Hurst exponent.
4. `pet_suvr/`: Extracts regional tau SUVR and its annual change.
5. `build_dataset/`: Compiles, runs QC, and harmonizes the analysis dataset.
6. `results/`: Fits the models, makes the figures, and knits the results.

`shared/` holds the code that more than one folder uses. The README in each folder describes its scripts.

## Installation

- Python 3.12. Run `uv sync` to build `.venv/` from `pyproject.toml` and `uv.lock`.
- R 4.5.2, MATLAB R2026a, SPM12, CONN 21.a, FSL 6.0.7, and FreeSurfer 7.1.
- [nonfractal](https://github.com/wonsang/nonfractal) and [WMTSA](https://atmos.washington.edu/~wmtsa/) 0.2.6 toolboxes.
- `$FREESURFER_HOME/FreeSurferColorLUT.txt` in `software/`.

## Configuration

- `config.py` holds the study settings, the input files, and the paths shared by more than one script. Update the paths to the input data and software to your own before running the code.

## License

This code is released under the MIT License. See `LICENSE`.

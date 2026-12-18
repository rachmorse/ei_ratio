# Hurst Exponent Analysis

This repository holds the code for the paper "The excitation-inhibition ratio moderates tau accumulation in aging and Alzheimer's disease".

## Usage

The dataset is not included here. All BACS data are available upon request, and ADNI data are publicly available at [adni.loni.usc.edu](https://adni.loni.usc.edu/). The PET preprocessing is not included here. See [Landau et al. (2025)](https://doi.org/10.1002/alz.14378) for further details.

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
- R 4.5.2
- MATLAB R2026a, SPM12 (r7771), CONN 21.a, FSL 6.0.7.7, and FreeSurfer 7.1.1
- `software/` holds the [nonfractal](https://github.com/wonsang/nonfractal) and [WMTSA](https://atmos.washington.edu/~wmtsa/) 0.2.6 toolboxes and a copy of `$FREESURFER_HOME/FreeSurferColorLUT.txt`.

## Configuration

- `config.py` holds the study settings, the input files, and the paths shared by more than one script. Update the paths to the input data and software to your own before running the code.

## Citation

`CITATION.cff` holds the citation for this code. GitHub shows it under "Cite this repository". The paper citation will be added once the paper is published.

## License

This code is released under the MIT License. See `LICENSE`.

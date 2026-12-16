"""Paths and settings shared by more than one script.

A setting used by one script stays at the top of that script. TEST_SUBJECT, MULTI, and DEBUG stay in each script.
"""

from pathlib import Path
from typing import Literal

# Study
COHORTS: list[Literal["adni", "bacs"]] = ["bacs", "adni"]
ATLAS: Literal["desikan_killiany"] = "desikan_killiany"
MATCH_THRESHOLD = 180  # days: max allowed gap between fMRI and the matched (session 1) PET scan
SESSION_LABEL = "ses-{ses:02d}"  # Session numbers are ints (e.g., 1 gives ses-01)
FMRI_SESSION = 1  # fMRI session used for Hurst (baseline only)
SAMPLE_VARS = [  # Final analysis cohort: subjects with all of these at baseline
    "hurst_meta_temporal_hemi",
    "suvr_meta_temporal",
    "amyloid_centiloids",
]

# Repo folders
REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
TABLE_DIR = REPO_ROOT / "tables"
FIG_DIR = REPO_ROOT / "figures"
LOG_ROOT = REPO_ROOT / "logs"  # One subfolder per code folder (e.g., logs/fmri_hurst)

# Compiled dataset
COMPILED_DATASET = DATA_DIR / "compiled_dataset.csv"
COMBAT_DATASET = DATA_DIR / "compiled_dataset_combat.csv"
PET_QC_FLAGS = TABLE_DIR / "pet_qc_flags.csv"

# fMRI preprocessing
PREPROC_DIR = DATA_DIR / "fmri" / "preproc"
SUBJECTS_CSV = REPO_ROOT / "preproc_fmri" / "subjects_to_process.csv"
EXCLUDED_COREG_DIR = PREPROC_DIR / "excluded_coreg"  # Subjects that failed coreg QC
EXCLUDED_FD_DIR = PREPROC_DIR / "excluded_fwd"  # Subjects with high mean FD
COREG_RATINGS_CSV = PREPROC_DIR / "qc_coreg" / "coreg_qc_ratings.csv"
COREG_PREFIX = {"bacs": "craf", "adni": "crf"}  # SPM prefix per cohort
DENOISED_BOLD = "{cohort}/{subject}/rest_1/ds84D_{coreg}{subject}.nii.gz"  # CONN-denoised 4D BOLD inside PREPROC_DIR
LUT_PATH = REPO_ROOT / "preproc_fmri" / "utilities" / "FreeSurferColorLUT.txt"

# Atlas outputs
NATIVE_DIR = DATA_DIR / ATLAS / "native_space"
TIMESERIES_DIR = NATIVE_DIR / "timeseries"
TIMESERIES_FILE = "ses-{ses:02d}/{subject}_ses-{ses:02d}_{atlas}_timeseries.csv"  # Inside TIMESERIES_DIR
HURST_DIR = NATIVE_DIR / "hurst_exponent"
SUVR_DIR = NATIVE_DIR / "suvr"
SUVR_FILE = "ses-{ses:02d}/{subject}_ses-{ses:02d}_{atlas}_suvr.csv"  # Inside SUVR_DIR
SUVR_CHANGE_DIR = SUVR_DIR / "change"
SUVR_CHANGE_FILE = "{subject}_{atlas}_suvr_change.csv"  # Inside SUVR_CHANGE_DIR

# External inputs
MULTISTUDY_CSV = Path(
    "/home/jagust/petcore/projects/MULTISTUDY_BIGCSV/output/2026-04-16/"
    "MULTISTUDY_CSV_FORMAT-1_withSCAN_MRI-DEP_ALL_n9416_2026-04-16.csv"
)
ADNI_FMRI_CSV = DATA_DIR / "ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv"
SQUID = Path("/home/jagust/petcore/squid_data_aggregator")  # PET core tracer CSVs

# Software
SPM_PATH = Path("/home/jagust/ziontzja/matlab/spm12")
FSLDIR = Path("/usr/local/fsl-6.0.7.7")
MATLAB = "matlab"

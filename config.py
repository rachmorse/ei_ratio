"""Study settings, input files, and the paths shared by more than one script.

Run controls (TEST_SUBJECT, MULTI, N_JOBS, and DEBUG) stay at the top of each script.
"""

from pathlib import Path
from typing import Literal

# Study
COHORTS: list[Literal["adni", "bacs"]] = ["bacs", "adni"]
ATLAS: Literal["desikan_killiany"] = "desikan_killiany"
FMRI_SESSION = 1  # fMRI session used for Hurst (baseline only)

# Sample selection
PET_MAX_DAYS = 180  # days: max allowed gap between fMRI and the matched (session 1) PET scan
AMYLOID_MAX_DAYS = 365  # Maximum days between fMRI and amyloid scan to report status (else NaN)
MMSE_MAX_DAYS = 365  # days: max allowed gap between fMRI and the MMSE used as baseline
AMYLOID_CL_CUTOFF = 18  # Centiloids above this are amyloid positive (Blazhenets et al., 2026, JAMA)
PET_QC_PASS = [2, 1]  # Pass or partial pass for QC
MIN_TIMEPOINTS = 2  # Fewest visits or scans needed to fit an MMSE slope or an SUVR change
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

# Inputs in the repo
ADNI_FMRI_CSV = DATA_DIR / "ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv"
ANTIAMY_TX = DATA_DIR / "pet_qc" / "ANTIAMYTX_30Jul2026.csv"  # ADNI record of anti amyloid treatment
LUT_PATH = REPO_ROOT / "preproc_fmri" / "utilities" / "FreeSurferColorLUT.txt"

# Inputs from the PET core
MULTISTUDY_CSV = Path(
    "/home/jagust/petcore/projects/MULTISTUDY_BIGCSV/output/2026-04-16/"
    "MULTISTUDY_CSV_FORMAT-1_withSCAN_MRI-DEP_ALL_n9416_2026-04-16.csv"
)
SQUID = Path("/home/jagust/petcore/squid_data_aggregator")  # PET core tracer CSVs
# Amyloid exports hold more scans than the MULTISTUDY CSV and include a QC flag
ADNI_AMYLOID = SQUID / "adni/csv_tracer_formatted/AMYLOID/ADNI_AMYLOID_2026-07-30.csv"
BACS_AMYLOID = SQUID / "bacs/csv_tracer_formatted/PIB-SUVR/LONI_BACS_PIB-SUVR_2026-04-07.csv"
BACS_AMYLOID_QC = SQUID / "bacs/csv_tracer_formatted/PIB-DVR/LONI_BACS_PIB-DVR_2026-04-07.csv"  # BACS amyloid QC flag
# Tau exports with the QC flag of each tau PET scan
ADNI_TAU_QC = SQUID / "adni/csv_tracer_formatted/TAU/ADNI_TAU_2026-07-30.csv"
BACS_TAU_QC = SQUID / "bacs/csv_tracer_formatted/FTP/LONI_BACS_FTP_2026-04-07.csv"

# fMRI preprocessing outputs
PREPROC_DIR = DATA_DIR / "fmri" / "preproc"
SUBJECTS_CSV = REPO_ROOT / "preproc_fmri" / "subjects_to_process.csv"
EXCLUDED_COREG_DIR = PREPROC_DIR / "excluded_coreg"  # Subjects that failed coreg QC
EXCLUDED_FD_DIR = PREPROC_DIR / "excluded_fwd"  # Subjects with high mean FD
COREG_RATINGS_CSV = PREPROC_DIR / "qc_coreg" / "coreg_qc_ratings.csv"
COREG_PREFIX = {"bacs": "craf", "adni": "crf"}  # SPM prefix per cohort
DENOISED_BOLD = "{cohort}/{subject}/rest_1/ds84D_{coreg}{subject}.nii.gz"  # CONN-denoised 4D BOLD inside PREPROC_DIR

# Atlas outputs
SESSION_LABEL = "ses-{ses:02d}"  # Session numbers are ints (e.g., 1 gives ses-01)
NATIVE_DIR = DATA_DIR / ATLAS / "native_space"
TIMESERIES_DIR = NATIVE_DIR / "timeseries"
TIMESERIES_FILE = "ses-{ses:02d}/{subject}_ses-{ses:02d}_{atlas}_timeseries.csv"  # Inside TIMESERIES_DIR
HURST_DIR = NATIVE_DIR / "hurst_exponent"
HURST_FILE = "{subject}_ses-{ses:02d}_{atlas}_hurst_results.csv"  # Inside HURST_DIR
SUVR_DIR = NATIVE_DIR / "suvr"
SUVR_FILE = "ses-{ses:02d}/{subject}_ses-{ses:02d}_{atlas}_suvr.csv"  # Inside SUVR_DIR
SUVR_CHANGE_DIR = SUVR_DIR / "change"
SUVR_CHANGE_FILE = "{subject}_{atlas}_suvr_change.csv"  # Inside SUVR_CHANGE_DIR

# Compiled dataset
COMPILED_DATASET = DATA_DIR / "compiled_dataset.csv"
COMBAT_DATASET = DATA_DIR / "compiled_dataset_combat.csv"
PET_QC_FLAGS = TABLE_DIR / "pet_qc_flags.csv"

# Software
SPM_PATH = Path("/home/jagust/ziontzja/matlab/spm12")
FSLDIR = Path("/usr/local/fsl-6.0.7.7")
MATLAB = "matlab"

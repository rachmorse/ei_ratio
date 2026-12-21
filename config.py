"""Study settings, input files, and the paths shared by more than one script.

Run controls (TEST_SUBJECT, MULTI, N_JOBS, and DEBUG) stay at the top of each script.
"""

from pathlib import Path
from typing import Literal

# Study
COHORTS: list[Literal["adni", "bacs"]] = ["bacs", "adni"]
ATLAS: Literal["desikan_killiany"] = "desikan_killiany"
FMRI_SESSION = 1  # fMRI session used for Hurst (baseline only)
SESSION_LABEL = "ses-{ses:02d}"  # Session numbers are ints (e.g., 1 gives ses-01)

# Sample selection
PET_MAX_DAYS = 180  # days: max allowed gap between fMRI and the matched (session 1) PET scan
AMYLOID_MAX_DAYS = 365  # Maximum days between fMRI and amyloid scan to report status (else NaN)
MMSE_MAX_DAYS = 365  # days: max allowed gap between fMRI and the MMSE used as baseline
AMYLOID_CL_CUTOFF = 18  # Centiloids above this are amyloid positive (Blazhenets et al., 2026, JAMA)
PET_QC_PASS = [2, 1]  # Pass or partial pass for QC
MIN_TIMEPOINTS = 2  # Fewest visits or scans needed to fit an MMSE slope or an SUVR change
MIN_AGE_AT_FMRI = 50  # years: youngest age at fMRI included (excludes young controls)
MEAN_FD_THRESHOLD = 0.5  # mm: subjects with a higher mean framewise displacement are excluded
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
NATIVE_DIR = DATA_DIR / ATLAS / "native_space"

# Software
SPM_PATH = Path("/home/jagust/ziontzja/matlab/spm12")
CONN_PATH = Path("/home/jagust/ziontzja/matlab/conn")
FSLDIR = Path("/usr/local/fsl-6.0.7.7")
FREESURFER_HOME = Path("/usr/local/freesurfer_x86_64-7.1.1")
REQUIRED_RECON_VERSION = "7.1"  # FreeSurfer version the recon-all of the fMRI session must come from
FS_IMAGE = FREESURFER_HOME / "freesurfer-7.1.1-rocky8.sif"  # Apptainer image that runs the BBR commands
FS_IMAGE_BIND = Path("/home/jagust")  # Folder the image reads the EPIs, T1s, and recons from
MATLAB = "matlab"

# Inputs: data
# Birth date, sex, education, APOE, and MMSE
MULTISTUDY_CSV = Path(
    "/home/jagust/petcore/projects/MULTISTUDY_BIGCSV/output/2026-04-16/"
    "MULTISTUDY_CSV_FORMAT-1_withSCAN_MRI-DEP_ALL_n9416_2026-04-16.csv"
)
# ADNI fMRI dates and diagnosis, sex, and age at fMRI
ADNI_FMRI_CSV = DATA_DIR / "ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv"
SQUID = Path("/home/jagust/petcore/squid_data_aggregator")  # PET core tracer CSVs
# Amyloid PET CSVs from the PET core with centiloids and a QC flag. They hold more scans than the MULTISTUDY CSV
ADNI_AMYLOID = SQUID / "adni/csv_tracer_formatted/AMYLOID/ADNI_AMYLOID_2026-07-30.csv"
BACS_AMYLOID = SQUID / "bacs/csv_tracer_formatted/PIB-SUVR/LONI_BACS_PIB-SUVR_2026-04-07.csv"

# Inputs: PET QC
BACS_AMYLOID_QC = SQUID / "bacs/csv_tracer_formatted/PIB-DVR/LONI_BACS_PIB-DVR_2026-04-07.csv"  # BACS amyloid QC flag
# Tau PET CSVs from the PET core. Only their QC flag is used
ADNI_TAU_QC = SQUID / "adni/csv_tracer_formatted/TAU/ADNI_TAU_2026-07-30.csv"
BACS_TAU_QC = SQUID / "bacs/csv_tracer_formatted/FTP/LONI_BACS_FTP_2026-04-07.csv"
ANTIAMY_TX = DATA_DIR / "pet_qc" / "ANTIAMYTX_30Jul2026.csv"  # ADNI record of anti amyloid treatment
MANUAL_TAU_QC = DATA_DIR / "pet_qc" / "manual_tau_qc.csv"  # Tau PET QC done manually for new image acquisitions. Overrides the PETcore flag

# Inputs: image folders
BACS_ARDA = Path("/home/jagust-readonly/arda/lblid")  # BACS raw MRI sessions
ADNI_JACOB = Path("/home/jagust/ziontzja/rsfmri_networks/ADNI_sample/data/ADNI")  # ADNI resting tarballs (main source)
ADNI_FMRI3 = Path("/home/jagust/ADNI3_fMRI/data")  # ADNI3 multiband frames (used when ADNI_JACOB lacks the session)
XNAT_SQUID = Path("/home/jagust/xnat/squid")  # PET and FreeSurfer folders of each subject (<cohort>/<subject>)

# Inputs: fMRI preprocessing (preproc_fmri/)
# Repetition time (s), slices, volumes, and whether slice-time correction runs. ADNI skips it because of the low TR
ACQUISITION = {
    "bacs": {"tr": 1.067, "n_slices": 60, "n_vols": 300, "do_stc": True},
    "adni": {"tr": 0.607, "n_slices": 64, "n_vols": 976, "do_stc": False},
}
# BACS slice times in ms (.mat with the variable slice_time)
BACS_SLICE_TIMES = Path("/home/jagust/rs_fMRI/scripts/subfunctions/Dicoms_for_STC/slicetimes_from_Dicom.mat")
LUT_PATH = REPO_ROOT / "software" / "FreeSurferColorLUT.txt"  # Copy of $FREESURFER_HOME/FreeSurferColorLUT.txt

# Outputs: fMRI preprocessing (preproc_fmri/)
PREPROC_DIR = DATA_DIR / "fmri" / "preproc"
SUBJECTS_CSV = REPO_ROOT / "preproc_fmri" / "subjects_to_process.csv"
EXCLUDED_COREG_DIR = PREPROC_DIR / "excluded_coreg"  # Subjects that failed coreg QC
EXCLUDED_FD_DIR = PREPROC_DIR / "excluded_fwd"  # Subjects with high mean FD
COREG_RATINGS_CSV = PREPROC_DIR / "qc_coreg" / "coreg_qc_ratings.csv"
# Files for each subject inside PREPROC_DIR. preproc_path in shared/fmri_preproc.py fills them in
T1 = "{cohort}/{subject}/struct_1/{subject}_rnu.nii"  # Native T1 from the FreeSurfer recon
TISSUE_MAP = "{cohort}/{subject}/struct_1/c{tissue}{subject}_rnu.nii"  # SPM tissue class (1 GM, 2 WM, 3 CSF)
MEAN_FUNC = "{cohort}/{subject}/struct_1/{coreg}{subject}_meanFunc_rest.nii"  # Mean of the coregistered EPI frames
BBR_MINCOST = "{cohort}/{subject}/struct_1/{coreg}{subject}_bbr_mincost.txt"  # BBR coregistration cost
RESLICED_ATLAS = "{cohort}/{subject}/struct_1/reslicedtorest_{subject}_raparc+aseg.nii"  # aparc+aseg on the BOLD grid
PREPROC_BOLD = "{cohort}/{subject}/rest_1/4D_{coreg}{subject}.nii.gz"  # Native 4D BOLD
MOTION_PARAMS = "{cohort}/{subject}/rest_1/rp_4D_{coreg}{subject}.txt"  # SPM realignment params
SMOOTHED_BOLD = "{cohort}/{subject}/rest_1/s84D_{coreg}{subject}.nii.gz"  # 8 mm smoothed 4D BOLD
DENOISED_BOLD = "{cohort}/{subject}/rest_1/ds84D_{coreg}{subject}.nii.gz"  # CONN-denoised 4D BOLD

# Outputs: CONN denoising (conn_setup/)
CONN_MANIFEST = REPO_ROOT / "conn_setup" / "conn_denoise_manifest.csv"

# Outputs: timeseries and Hurst (fmri_hurst/)
TIMESERIES_DIR = NATIVE_DIR / "timeseries"
TIMESERIES_FILE = "ses-{ses:02d}/{subject}_ses-{ses:02d}_{atlas}_timeseries.csv"  # Inside TIMESERIES_DIR
HURST_DIR = NATIVE_DIR / "hurst_exponent"
HURST_FILE = "{subject}_ses-{ses:02d}_{atlas}_hurst_results.csv"  # Inside HURST_DIR

# Outputs: SUVR (pet_suvr/)
SUVR_DIR = NATIVE_DIR / "suvr"
SUVR_FILE = "ses-{ses:02d}/{subject}_ses-{ses:02d}_{atlas}_suvr.csv"  # Inside SUVR_DIR
SUVR_CHANGE_DIR = SUVR_DIR / "change"
SUVR_CHANGE_FILE = "{subject}_{atlas}_suvr_change.csv"  # Inside SUVR_CHANGE_DIR

# Outputs: dataset (build_dataset/)
COMPILED_DATASET = DATA_DIR / "compiled_dataset.csv"
COMBAT_DATASET = DATA_DIR / "compiled_dataset_combat.csv"
PET_QC_FLAGS = TABLE_DIR / "pet_qc_flags.csv"

# Outputs: figures
SURFACE_FIG = "{measure}_surface_{atlas}_{cohorts}.png"  # Inside FIG_DIR. The measure is hurst, suvr, or change

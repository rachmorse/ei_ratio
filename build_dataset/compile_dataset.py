"""Compiles demographics, amyloid, motion, H, and tau SUVR into one row per subject per PET session."""

import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ADNI_AMYLOID,
    ADNI_FMRI_CSV,
    AMYLOID_CL_CUTOFF,
    AMYLOID_MAX_DAYS,
    ATLAS,
    BACS_AMYLOID,
    BACS_AMYLOID_QC,
    COHORTS,
    COMPILED_DATASET,
    FMRI_SESSION,
    HURST_DIR,
    MULTISTUDY_CSV,
    PET_MAX_DAYS,
    PET_QC_PASS,
    PREPROC_DIR,
    REPO_ROOT,
    SUVR_CHANGE_DIR,
    SUVR_DIR,
)
from shared.log_utils import run_log_path, setup_logging

# Import functions from the fMRI, PET, and preprocessing scripts
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
sys.path.insert(0, str(REPO_ROOT / "pet_suvr"))
sys.path.insert(0, str(REPO_ROOT / "preproc_fmri"))
from compute_suvr_change import change_path
from exclude_high_motion import mean_fd
from extract_suvr import EXPECTED_ROIS as SUVR_ROIS
from extract_suvr import suvr_path
from extract_timeseries import EXPECTED_ROIS as TIMESERIES_ROIS
from find_subjects_to_process import get_fmri_date, get_subjects_with_pet_sessions
from hurst_exponent import hurst_path

# Configure
DEBUG = False  # Show debug messages

REALIGNMENT_GLOB = "rest_*/rp_*.txt"  # SPM realignment params inside PREPROC_DIR/<cohort>/<subject>

AMYLOID_VALUES = {  # PET core column: dataset column
    "CENTILOIDS": "amyloid_centiloids",
}

# ADNI Group simplified diagnosis (CN / MCI / AD)
# fmt: off
ADNI_DIAGNOSIS_MAP = {
    "CN":   "CN",
    "SMC":  "CN",
    "EMCI": "MCI",
    "MCI":  "MCI",
    "LMCI": "MCI",
    "AD":   "AD",
}
# fmt: on

logger = logging.getLogger(__name__)


def load_multistudy(path: Path) -> pd.DataFrame:
    """Loads the MULTISTUDY CSV, retaining only demographic columns.

    Args:
        path: Path to the MULTISTUDY FORMAT-1 CSV.

    Returns:
        Subset of the CSV with parsed date columns.
    """
    cols = ["SUBJECT", "Study", "TAU_LBLID_1", "TAU_PTID_1", "Sex", "date_of_birth", "Edu_yrs", "APOE_Genotype_E4nonE4"]
    df = pd.read_csv(path, low_memory=False, usecols=cols)
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    return df


def build_demo_lookup(demo: pd.DataFrame) -> dict[str, pd.Series]:
    """Builds a subject ID row lookup from the MULTISTUDY DataFrame.

    BACS subjects are indexed by TAU_LBLID_1 (e.g., 'B00-001').
    ADNI subjects are indexed by TAU_PTID_1 (e.g., '000_S_0001' with underscores).

    Args:
        demo: Output of load_multistudy.

    Returns:
        The MULTISTUDY row of each subject ID.
    """
    lookup = {}
    for _, row in demo.iterrows():
        lblid = row.get("TAU_LBLID_1")
        ptid = row.get("TAU_PTID_1")
        if pd.notna(lblid):
            lookup[str(lblid).strip()] = row
        if pd.notna(ptid):
            lookup[str(ptid).strip()] = row
    return lookup


def load_adni_fmri_meta(path: Path) -> pd.DataFrame:
    """Loads ADNI diagnosis, sex, and age at fMRI from the ADNI fMRI metadata CSV.

    These fields are anchored to the fMRI scan date.

    Args:
        path: Path to the ADNI fMRI metadata CSV.

    Returns:
        Table indexed by ID with columns Group, Sex, and Age.
    """
    df = pd.read_csv(path, usecols=["SID", "Group", "Sex", "Age"])
    return df.drop_duplicates("SID").set_index("SID")


def amyloid_positive(centiloids: pd.Series) -> pd.Series:
    """Classifies amyloid status from centiloids using AMYLOID_CL_CUTOFF.

    Args:
        centiloids: Centiloid value of each scan.

    Returns:
        1.0 above the cutoff, 0.0 at or below it, and NaN where the centiloid value is missing.
    """
    return (centiloids > AMYLOID_CL_CUTOFF).astype(float).where(centiloids.notna())


def load_amyloid(apply_qc: bool = True) -> pd.DataFrame:
    """Loads the amyloid scans in both cohorts that passed QC.

    BACS values come from the PIB SUVR export and its QC flag from the PIB DVR
    export. Amyloid status is derived from centiloids with amyloid_positive.

    Args:
        apply_qc: Drop the scans that failed QC. False keeps every scan
            which is how pet_qc_flags.py measures what QC removed.

    Returns:
        One row per kept scan, with the subject ID, scan date, amyloid status, and centiloids.
    """
    adni = pd.read_csv(ADNI_AMYLOID, low_memory=False).rename(columns={"PTID": "id"})
    bacs = pd.read_csv(BACS_AMYLOID, low_memory=False).rename(columns={"LBLID": "id"})
    qc = pd.read_csv(BACS_AMYLOID_QC, low_memory=False).rename(columns={"LBLID": "id"})
    bacs = bacs.drop(columns="qc_flag").merge(qc[["id", "SCANDATE", "qc_flag"]], on=["id", "SCANDATE"], how="left")

    cols = ["id", "SCANDATE", "qc_flag", *AMYLOID_VALUES]
    amy = pd.concat([adni.reindex(columns=cols), bacs.reindex(columns=cols)])

    # Only an explicit fail drops a scan. An unscored one still counts
    if apply_qc:
        amy = amy[amy["qc_flag"].isin(PET_QC_PASS) | amy["qc_flag"].isna()]

    amy = amy.rename(columns=AMYLOID_VALUES)
    amy["amyloid_status"] = amyloid_positive(amy["amyloid_centiloids"])
    amy["amyloid_date"] = pd.to_datetime(amy["SCANDATE"])
    return amy


def amyloid_at_fmri(scans: pd.DataFrame, subject: str, fmri_date: datetime | None) -> pd.Series:
    """Finds amyloid status and centiloids from the scan closest to the fMRI date.

    Every value comes from the single selected scan.

    Args:
        scans: Output of load_amyloid.
        subject: Subject ID.
        fmri_date: fMRI scan date, or None if the subject has none.

    Returns:
        Amyloid status, centiloids, and amyloid_days_from_fmri. All are NaN if no passing scan
        falls within AMYLOID_MAX_DAYS.
    """
    fields = ["amyloid_status", *AMYLOID_VALUES.values(), "amyloid_days_from_fmri"]
    if not fmri_date:
        return pd.Series(np.nan, index=fields)

    sub = scans[scans["id"] == subject].copy()
    sub["amyloid_days_from_fmri"] = (sub["amyloid_date"] - pd.Timestamp(fmri_date)).dt.days.abs()
    sub = sub[sub["amyloid_days_from_fmri"] <= AMYLOID_MAX_DAYS]
    if sub.empty:
        return pd.Series(np.nan, index=fields)
    return sub.loc[sub["amyloid_days_from_fmri"].idxmin(), fields]


def get_mean_fd(subject: str, cohort: str) -> float:
    """Returns the subject's mean framewise displacement from the SPM realignment file.

    Args:
        subject: Subject ID.
        cohort: Cohort name (e.g., 'adni', 'bacs').

    Returns:
        Mean FD in mm, or NaN if no realignment file is found.
    """
    rp_files = sorted((PREPROC_DIR / cohort / subject).glob(REALIGNMENT_GLOB))
    if not rp_files:
        return np.nan
    return mean_fd(rp_files[0])


def load_roi_csv(path: Path, n_rois: int) -> np.ndarray:
    """Loads a single-row ROI CSV and returns a 1D array of length n_rois.

    Returns a NaN-filled array if the file is missing. It also warns if the file is unreadable
    or does not contain exactly n_rois values.

    Args:
        path: Path to the CSV file.
        n_rois: Expected number of ROIs.

    Returns:
        Array of shape (n_rois,). It is NaN-filled if the file is missing, unreadable, or the wrong length.
    """
    if not path.exists():
        return np.full(n_rois, np.nan)
    try:
        arr = np.loadtxt(path, delimiter=",").flatten()
    except (OSError, ValueError) as e:
        logger.warning(f"could not read {path.name}: {e}. Filling with NaN.")
        return np.full(n_rois, np.nan)
    if arr.size != n_rois:
        logger.warning(f"{path.name} has {arr.size} values, expected {n_rois}. Filling with NaN.")
        return np.full(n_rois, np.nan)
    return arr


def has_hurst(subject: str) -> bool:
    """Checks whether the subject has Hurst results.

    Subjects who failed fMRI QC have PET but no Hurst. They are dropped from the compiled dataset.

    Args:
        subject: Subject ID.

    Returns:
        True if the subject's Hurst CSV exists.
    """
    return hurst_path(HURST_DIR, subject, ATLAS).exists()


def compile_dataset() -> pd.DataFrame:
    """Builds a long-format CSV with one row per subject per PET session.

    Subjects with matched PET but no Hurst results are skipped entirely.

    Pulls session backbone from find_subjects_to_process, demographics from the
    MULTISTUDY CSV, ADNI diagnosis from the ADNI fMRI CSV, amyloid status from
    the PETCORE amyloid exports (closest QC passing scan to fMRI date), and
    per-ROI Hurst / SUVR / SUVR-change values from the data directory.

    Returns:
        Compiled dataset, also saved to COMPILED_DATASET.
    """
    print("Loading reference tables...")
    demo = load_multistudy(MULTISTUDY_CSV)
    demo_lookup = build_demo_lookup(demo)
    adni_fmri_meta = load_adni_fmri_meta(ADNI_FMRI_CSV)
    amyloid_scans = load_amyloid()

    rows = []
    unmatched_demo = []  # subjects with no MULTISTUDY demographics row
    unmatched_adni = []  # ADNI subjects with no ADNI fMRI metadata row
    no_hurst = []  # subjects with PET but no Hurst, dropped from the dataset

    for cohort in COHORTS:
        print(f"\nProcessing {cohort}...")
        sessions_list = get_subjects_with_pet_sessions(cohort, PET_MAX_DAYS)

        for subject, sessions in sessions_list:
            if not has_hurst(subject):
                no_hurst.append(subject)
                continue

            fmri_date = get_fmri_date(subject, cohort)
            baseline_pet = sessions[0][1]

            demo_row = demo_lookup.get(subject)
            if demo_row is None:
                unmatched_demo.append(subject)
                demo_row = pd.Series(dtype=object)

            # Time-invariant fields
            dob = demo_row.get("date_of_birth", pd.NaT)
            edu = demo_row.get("Edu_yrs", np.nan)
            apoe = demo_row.get("APOE_Genotype_E4nonE4", np.nan)
            mean_fd_val = get_mean_fd(subject, cohort)

            if cohort == "adni":
                # ADNI fMRI CSV has complete sex, age, and diagnosis at fMRI date
                if subject in adni_fmri_meta.index:
                    adni_meta = adni_fmri_meta.loc[subject]
                else:
                    adni_meta = pd.Series(dtype=object)
                    unmatched_adni.append(subject)
                sex = adni_meta.get("Sex", np.nan)
                group = adni_meta.get("Group")
                diagnosis = ADNI_DIAGNOSIS_MAP.get(group, np.nan)
                if pd.notna(group) and group not in ADNI_DIAGNOSIS_MAP:
                    logger.warning(f"{subject}: unmapped ADNI Group '{group}'. Diagnosis set to NaN.")
            else:
                sex = demo_row.get("Sex", np.nan)
                diagnosis = "CN"

            amyloid = amyloid_at_fmri(amyloid_scans, subject, fmri_date)

            # SUVR change is per-subject (one file, repeated across sessions)
            dk_change = load_roi_csv(change_path(SUVR_CHANGE_DIR, subject, ATLAS), SUVR_ROIS[ATLAS])

            for ses_num, pet_date, _pet_path in sessions:
                years_bl = (pet_date - baseline_pet).days / 365.25
                age_fmri = (pd.Timestamp(fmri_date) - dob).days / 365.25 if fmri_date and pd.notna(dob) else np.nan
                age_pet = (pd.Timestamp(pet_date) - dob).days / 365.25 if pd.notna(dob) else np.nan
                days_fmri_pet = abs((pd.Timestamp(pet_date) - pd.Timestamp(fmri_date)).days) if fmri_date else np.nan

                # Per-session imaging data. H only exists for the fMRI session
                h_dk = (
                    load_roi_csv(hurst_path(HURST_DIR, subject, ATLAS), TIMESERIES_ROIS[ATLAS])
                    if ses_num == FMRI_SESSION
                    else np.full(TIMESERIES_ROIS[ATLAS], np.nan)
                )
                dk_suvr = load_roi_csv(suvr_path(SUVR_DIR, subject, ses_num, ATLAS), SUVR_ROIS[ATLAS])

                row = {
                    "id": subject,
                    "cohort": cohort,
                    "timepoint": ses_num,
                    "fmri_date": fmri_date,
                    "pet_date": pet_date.date(),
                    "days_fmri_pet": days_fmri_pet,
                    "time": round(years_bl, 4),
                    "dob": dob.date() if pd.notna(dob) else np.nan,
                    "age_at_fmri": round(age_fmri, 4) if pd.notna(age_fmri) else np.nan,
                    "age_at_pet": round(age_pet, 4) if pd.notna(age_pet) else np.nan,
                    "sex": sex,
                    "edu": edu,
                    "apoe_e4": apoe,
                    "mean_fd": round(mean_fd_val, 4) if pd.notna(mean_fd_val) else np.nan,
                    "diagnosis": diagnosis,
                    **amyloid,
                }
                row.update({f"hurst_dk_{i}": v for i, v in enumerate(h_dk, 1)})
                row.update({f"suvr_dk_{i}": v for i, v in enumerate(dk_suvr, 1)})
                row.update({f"suvr_change_dk_{i}": v for i, v in enumerate(dk_change, 1)})

                rows.append(row)

    df = pd.DataFrame(rows)
    print(f"\nTotal rows: {len(df)}  |  Columns: {len(df.columns)}")
    if unmatched_demo:
        logger.warning(f"{len(unmatched_demo)} subjects had no MULTISTUDY demographics: {unmatched_demo}")
    if unmatched_adni:
        logger.warning(f"{len(unmatched_adni)} ADNI subjects had no ADNI fMRI metadata: {unmatched_adni}")
    if no_hurst:
        print(f"Dropped {len(no_hurst)} subjects with PET but no Hurst: {no_hurst}")
    df.to_csv(COMPILED_DATASET, index=False)
    print(f"Saved to {COMPILED_DATASET}")
    return df


def main() -> None:
    """Builds the compiled dataset and saves it."""
    setup_logging(run_log_path(__file__, "compile_dataset", ATLAS), DEBUG)
    compile_dataset()


if __name__ == "__main__":
    main()

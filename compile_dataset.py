import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from find_paired_subjects import get_subjects_with_pet_sessions, parse_fmri_date


# Configure
COHORTS         = ["adni", "bacs"]
MATCH_THRESHOLD = 90    # days — must match extract_surv.py / compute_surv_change.py

ROOT     = "/home/jagust/rmorse/Desktop/"
DATA_DIR = Path(ROOT + "hurst_exponent/data/")
OUTPUT   = DATA_DIR / "compiled_dataset.csv"

MULTISTUDY_CSV = Path(
    "/home/jagust/petcore/projects/MULTISTUDY_BIGCSV/output/2026-04-16/"
    "MULTISTUDY_CSV_FORMAT-1_withSCAN_MRI-DEP_ALL_n9416_2026-04-16.csv"
)
ADNI_FMRI_CSV = DATA_DIR / "ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv"

# Petcore TAU/FTP CSV directories for DK SURV extraction
PETCORE_DIRS = {
    "bacs": Path("/home/jagust/petcore/squid_data_aggregator/bacs/csv_tracer_formatted/FTP"),
    "adni": Path("/home/jagust/petcore/squid_data_aggregator/adni/csv_tracer_formatted/TAU"),
}

# Subject ID column in petcore CSV per cohort
# Note: ADNI petcore TAU CSV uses dashes (000-S-0001); our pipeline uses underscores
PETCORE_SUBJECT_COL = {
    "bacs": "LBLID",    # format: B00-001
    "adni": "PTID",     # format: 000-S-0001 (dashes in petcore CSV)
}

# Maximum days between fMRI and amyloid scan to report status (else NaN)
AMYLOID_MAX_DAYS = 365

# Number of expected ROIs per atlas
N_ROIS = {
    "schaefer400":      400,
    "desikan_killiany": 82,
}

# Maximum number of amyloid scan slots in the MULTISTUDY CSV
N_AMYLOID_SCANS = 8

# ADNI Group → simplified diagnosis (CN / MCI / AD)
# SMC (Subjective Memory Concern) = objectively normal → CN
# EMCI / LMCI collapsed into MCI
ADNI_DIAGNOSIS_MAP = {
    "CN":   "CN",
    "SMC":  "CN",
    "EMCI": "MCI",
    "MCI":  "MCI",
    "LMCI": "MCI",
    "AD":   "AD",
}

# =============================================================================


def load_multistudy(path: Path) -> pd.DataFrame:
    """Loads the MULTISTUDY CSV, retaining only demographic and amyloid columns.

    Args:
        path (Path): Path to the MULTISTUDY FORMAT-1 CSV.

    Returns:
        pd.DataFrame: Subset of the CSV with parsed date columns.
    """
    cols = (
        ["SUBJECT", "Study", "TAU_LBLID_1", "TAU_PTID_1",
         "Sex", "date_of_birth", "Edu_yrs", "APOE_Genotype_E4nonE4"] +
        [f"AMYLOID_EXAMDATE_{i}"       for i in range(1, N_AMYLOID_SCANS + 1)] +
        [f"AMYLOID_AMYLOID_STATUS_{i}" for i in range(1, N_AMYLOID_SCANS + 1)]
    )
    df = pd.read_csv(path, low_memory=False, usecols=cols)
    for i in range(1, N_AMYLOID_SCANS + 1):
        df[f"AMYLOID_EXAMDATE_{i}"] = pd.to_datetime(df[f"AMYLOID_EXAMDATE_{i}"], errors="coerce")
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    return df


def build_demo_lookup(demo: pd.DataFrame) -> dict:
    """Builds a subject ID → row lookup from the MULTISTUDY DataFrame.

    BACS subjects are keyed by TAU_LBLID_1 (e.g. 'B00-001').
    ADNI subjects are keyed by TAU_PTID_1 (e.g. '000_S_0001', underscores).

    Args:
        demo (pd.DataFrame): Output of load_multistudy.

    Returns:
        dict: {subject_id: pd.Series} mapping.
    """
    lookup = {}
    for _, row in demo.iterrows():
        lblid = row.get("TAU_LBLID_1")
        ptid  = row.get("TAU_PTID_1")
        if pd.notna(lblid):
            lookup[str(lblid).strip()] = row
        if pd.notna(ptid):
            lookup[str(ptid).strip()] = row
    return lookup


def load_adni_fmri_meta(path: Path) -> pd.DataFrame:
    """Loads ADNI diagnosis, sex, and age at fMRI from the ADNI fMRI metadata CSV.

    These fields are anchored to the fMRI scan date, making them the preferred
    source for ADNI demographics over the MULTISTUDY CSV (which has incomplete
    ADNI demographic coverage).

    Args:
        path (Path): Path to ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv.

    Returns:
        pd.DataFrame: Indexed by SID (underscores) with columns Group, Sex, Age.
    """
    df = pd.read_csv(path, usecols=["SID", "Group", "Sex", "Age"])
    return df.drop_duplicates("SID").set_index("SID")


def load_petcore(cohort: str) -> pd.DataFrame:
    """Loads the most recently dated petcore TAU/FTP CSV for a cohort.

    Args:
        cohort (str): Cohort name (e.g., 'adni', 'bacs').

    Returns:
        pd.DataFrame: Petcore CSV with SCANDATE parsed, or empty DataFrame if unavailable.
    """
    csv_dir = PETCORE_DIRS.get(cohort)
    if csv_dir is None or not csv_dir.exists():
        return pd.DataFrame()
    csvs = sorted(csv_dir.glob("*.csv"))
    if not csvs:
        return pd.DataFrame()
    return pd.read_csv(csvs[-1], parse_dates=["SCANDATE"], low_memory=False)


def get_dk_roi_cols(petcore_df: pd.DataFrame) -> list:
    """Returns ordered list of cortical CTX_LH/CTX_RH SUVR column names from petcore CSV.

    Args:
        petcore_df (pd.DataFrame): Loaded petcore CSV.

    Returns:
        list: Column names in the order they appear in the CSV.
    """
    return [
        c for c in petcore_df.columns
        if (c.startswith("CTX_LH_") or c.startswith("CTX_RH_")) and c.endswith("_SUVR")
    ]


def amyloid_at_fmri(demo_row: pd.Series, fmri_date) -> tuple:
    """Finds amyloid status from the scan closest to the fMRI date.

    Args:
        demo_row (pd.Series): Row from the MULTISTUDY CSV for this subject.
        fmri_date: fMRI scan date (datetime or date).

    Returns:
        tuple: (amyloid_status, days_from_fmri) — both NaN if no amyloid scans available.
    """
    fmri_ts = pd.Timestamp(fmri_date)
    best_status, best_days = np.nan, np.inf
    for i in range(1, N_AMYLOID_SCANS + 1):
        exam_date = demo_row.get(f"AMYLOID_EXAMDATE_{i}")
        status    = demo_row.get(f"AMYLOID_AMYLOID_STATUS_{i}")
        if pd.isna(exam_date) or pd.isna(status):
            continue
        days = abs((exam_date - fmri_ts).days)
        if days < best_days:
            best_days   = days
            best_status = status
    if best_days == np.inf or best_days > AMYLOID_MAX_DAYS:
        return np.nan, np.nan
    return best_status, best_days


def load_roi_csv(path: Path, n_rois: int) -> np.ndarray:
    """Loads a single-row ROI CSV and returns a 1D array.

    Args:
        path (Path): Path to the CSV file.
        n_rois (int): Expected number of ROIs; used to size the NaN fallback.

    Returns:
        np.ndarray: Shape (n_rois,) — NaN-filled if file is missing or unreadable.
    """
    if not path.exists():
        return np.full(n_rois, np.nan)
    try:
        return np.loadtxt(path, delimiter=",").flatten()
    except Exception:
        return np.full(n_rois, np.nan)


def get_dk_surv_petcore(
    petcore_df: pd.DataFrame,
    subject: str,
    pet_date,
    subject_col: str,
    roi_cols: list,
    tolerance_days: int = 3,
) -> np.ndarray:
    """Extracts DK SURV values from the petcore row closest to pet_date.

    Args:
        petcore_df (pd.DataFrame): Loaded petcore CSV.
        subject (str): Subject ID in petcore format (LBLID or PTID).
        pet_date: PET scan date (datetime or date).
        subject_col (str): Name of the subject ID column in petcore_df.
        roi_cols (list): Ordered list of SUVR column names to extract.
        tolerance_days (int): Maximum allowed days between pet_date and matched row.

    Returns:
        np.ndarray: Shape (n_rois,) — NaN-filled if no match within tolerance.
    """
    n = len(roi_cols)
    if petcore_df.empty or not roi_cols:
        return np.full(n, np.nan)

    # ADNI petcore CSV uses dashes (000-S-0001); normalize from underscores
    lookup_subject = subject.replace("_", "-") if subject_col == "PTID" else subject
    sub = petcore_df[petcore_df[subject_col] == lookup_subject].copy()
    if sub.empty:
        return np.full(n, np.nan)

    sub["_days"] = (sub["SCANDATE"] - pd.Timestamp(pet_date)).dt.days.abs()
    closest = sub.nsmallest(1, "_days").iloc[0]

    if closest["_days"] > tolerance_days:
        return np.full(n, np.nan)

    return closest[roi_cols].values.astype(float)


# =============================================================================


def compile_dataset() -> pd.DataFrame:
    """Builds a long-format CSV with one row per subject per PET session.

    Pulls session backbone from find_paired_subjects, demographics from the
    MULTISTUDY CSV, ADNI diagnosis from the ADNI fMRI CSV, amyloid status from
    the longitudinal MULTISTUDY amyloid records (closest scan to fMRI date),
    and per-ROI Hurst / SURV / SURV-change values from the data directory.

    Returns:
        pd.DataFrame: Compiled dataset, also saved to OUTPUT.
    """
    print("Loading reference tables...")
    demo          = load_multistudy(MULTISTUDY_CSV)
    demo_lookup   = build_demo_lookup(demo)
    adni_fmri_meta = load_adni_fmri_meta(ADNI_FMRI_CSV)
    petcore     = {c: load_petcore(c) for c in COHORTS}
    dk_roi_cols = {c: get_dk_roi_cols(petcore[c]) for c in COHORTS}
    n_dk_surv   = max((len(dk_roi_cols[c]) for c in COHORTS), default=0)

    rows = []

    for cohort in COHORTS:
        print(f"\nProcessing {cohort}...")
        sessions_list = get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)

        for subject, sessions in sessions_list:
            fmri_date    = parse_fmri_date(subject, cohort)
            baseline_pet = sessions[0][1]
            demo_row     = demo_lookup.get(subject, pd.Series(dtype=object))

            # Time-invariant fields
            dob  = demo_row.get("date_of_birth", pd.NaT)
            edu  = demo_row.get("Edu_yrs",               np.nan)
            apoe = demo_row.get("APOE_Genotype_E4nonE4", np.nan)

            if cohort == "adni":
                # ADNI fMRI CSV has complete sex, age, and diagnosis at fMRI date
                adni_meta = adni_fmri_meta.loc[subject] if subject in adni_fmri_meta.index else pd.Series(dtype=object)
                sex       = adni_meta.get("Sex",  np.nan)
                diagnosis = ADNI_DIAGNOSIS_MAP.get(adni_meta.get("Group"), np.nan)
                # Age at fMRI is directly available; DOB computed if MULTISTUDY has it
                age_fmri_direct = adni_meta.get("Age", np.nan)
            else:
                sex             = demo_row.get("Sex", np.nan)
                diagnosis       = "CN"
                age_fmri_direct = np.nan

            amyloid_status, amyloid_days = (
                amyloid_at_fmri(demo_row, fmri_date)
                if fmri_date else (np.nan, np.nan)
            )

            # SURV change is per-subject (one file, repeated across sessions)
            s400_change = load_roi_csv(
                DATA_DIR / "schaefer400" / "mni_space" / "surv" / "change" /
                f"{subject}_schaefer400_surv_change.csv",
                N_ROIS["schaefer400"],
            )
            dk_change = load_roi_csv(
                DATA_DIR / "desikan_killiany" / "mni_space" / "surv" / "change" /
                f"{subject}_desikan_killiany_surv_change.csv",
                n_dk_surv,  # 68 cortical ROIs from petcore, not full 82 DK atlas
            )

            for ses_num, pet_date, _pet_path in sessions:
                years_bl  = (pet_date - baseline_pet).days / 365.25
                age_fmri  = (
                    (pd.Timestamp(fmri_date) - dob).days / 365.25
                    if fmri_date and pd.notna(dob) else np.nan
                )
                age_pet   = (
                    (pd.Timestamp(pet_date) - dob).days / 365.25
                    if pd.notna(dob) else np.nan
                )
                days_fmri_pet = (
                    abs((pd.Timestamp(pet_date) - pd.Timestamp(fmri_date)).days)
                    if fmri_date else np.nan
                )

                # Per-session imaging data
                h_s400 = load_roi_csv(
                    DATA_DIR / "schaefer400" / "mni_space" / "hurst_exponent" /
                    f"{subject}_ses-0{ses_num}_schaefer400_hurst_results.csv",
                    N_ROIS["schaefer400"],
                )
                h_dk = load_roi_csv(
                    DATA_DIR / "desikan_killiany" / "mni_space" / "hurst_exponent" /
                    f"{subject}_ses-0{ses_num}_desikan_killiany_hurst_results.csv",
                    N_ROIS["desikan_killiany"],
                )
                s400_surv = load_roi_csv(
                    DATA_DIR / "schaefer400" / "mni_space" / "surv" / f"ses-0{ses_num}" /
                    f"{subject}_ses-0{ses_num}_schaefer400_surv.csv",
                    N_ROIS["schaefer400"],
                )
                dk_surv = get_dk_surv_petcore(
                    petcore[cohort], subject, pet_date,
                    PETCORE_SUBJECT_COL[cohort], dk_roi_cols[cohort],
                )

                row = {
                    "subject_id":            subject,
                    "cohort":                cohort,
                    "session":               ses_num,
                    "fmri_date":             fmri_date,
                    "pet_date":              pet_date.date(),
                    "days_fmri_pet":         days_fmri_pet,
                    "years_from_baseline":   round(years_bl, 4),
                    "dob":                   dob.date() if pd.notna(dob) else np.nan,
                    "age_at_fmri":           round(age_fmri, 4) if pd.notna(age_fmri) else np.nan,
                    "age_at_pet":            round(age_pet,  4) if pd.notna(age_pet)  else np.nan,
                    "sex":                   sex,
                    "edu_yrs":               edu,
                    "apoe_e4":               apoe,
                    "diagnosis":             diagnosis,
                    "amyloid_status":        amyloid_status,
                    "amyloid_days_from_fmri": amyloid_days,
                }

                for i, v in enumerate(h_s400,     1): row[f"hurst_s400_{i}"]       = v
                for i, v in enumerate(h_dk,       1): row[f"hurst_dk_{i}"]         = v
                for i, v in enumerate(s400_surv,  1): row[f"surv_s400_{i}"]        = v
                for i, v in enumerate(dk_surv,    1): row[f"surv_dk_{i}"]          = v
                for i, v in enumerate(s400_change,1): row[f"surv_change_s400_{i}"] = v
                for i, v in enumerate(dk_change,  1): row[f"surv_change_dk_{i}"]   = v

                rows.append(row)

    df = pd.DataFrame(rows)
    print(f"\nTotal rows: {len(df)}  |  Columns: {len(df.columns)}")
    df.to_csv(OUTPUT, index=False)
    print(f"Saved to {OUTPUT}")
    return df


if __name__ == "__main__":
    compile_dataset()

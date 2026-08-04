import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "preproc_fmri"))
from find_subjects_to_process import get_subjects_with_pet_sessions, get_fmri_date
from exclude_high_motion import mean_fd


# Configure
COHORTS         = ["adni", "bacs"]
MATCH_THRESHOLD = 180   # days — must match extract_suvr.py / compute_suvr_change.py

ROOT     = "/home/jagust/rmorse/Desktop/"
DATA_DIR = Path(ROOT + "hurst_exponent/data/")
OUTPUT   = DATA_DIR / "compiled_dataset.csv"

PREPROC_DIR = DATA_DIR / "fmri" / "preproc"   # SPM realignment params: <cohort>/<subject>/rest_*/rp_*.txt

MULTISTUDY_CSV = Path(
    "/home/jagust/petcore/projects/MULTISTUDY_BIGCSV/output/2026-04-16/"
    "MULTISTUDY_CSV_FORMAT-1_withSCAN_MRI-DEP_ALL_n9416_2026-04-16.csv"
)
ADNI_FMRI_CSV = DATA_DIR / "ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv"


AMYLOID_MAX_DAYS = 365              # Maximum days between fMRI and amyloid scan to report status (else NaN)
N_ROIS = {                          # Number of expected ROIs per atlas
    "schaefer400":      400,
    "desikan_killiany": 82,
}
N_DK_SUVR_ROIS = 68 
N_AMYLOID_SCANS = 8                 # Maximum number of amyloid scan slots in the MULTISTUDY CSV

ADNI_DIAGNOSIS_MAP = {              # ADNI Group simplified diagnosis (CN / MCI / AD)
    "CN":   "CN",
    "SMC":  "CN",
    "EMCI": "MCI",
    "MCI":  "MCI",
    "LMCI": "MCI",
    "AD":   "AD",
}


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
        [f"AMYLOID_EXAMDATE_{i}"                  for i in range(1, N_AMYLOID_SCANS + 1)] +
        [f"AMYLOID_AMYLOID_STATUS_{i}"            for i in range(1, N_AMYLOID_SCANS + 1)] +
        [f"AMYLOID_CENTILOIDS_{i}"                for i in range(1, N_AMYLOID_SCANS + 1)] +
        [f"AMYLOID_AMYLOID_STATUS_COMPOSITE_REF_{i}" for i in range(1, N_AMYLOID_SCANS + 1)] +
        [f"AMYLOID_CENTILOIDS_COMPOSITE_REF_{i}"  for i in range(1, N_AMYLOID_SCANS + 1)]
    )
    df = pd.read_csv(path, low_memory=False, usecols=cols)
    for i in range(1, N_AMYLOID_SCANS + 1):
        df[f"AMYLOID_EXAMDATE_{i}"] = pd.to_datetime(df[f"AMYLOID_EXAMDATE_{i}"], errors="coerce")
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    return df


def build_demo_lookup(demo: pd.DataFrame) -> dict:
    """Builds a subject ID row lookup from the MULTISTUDY DataFrame.

    BACS subjects are indexed by TAU_LBLID_1 (e.g. 'B00-001').
    ADNI subjects are indexed by TAU_PTID_1 (e.g. '000_S_0001', underscores).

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
    These fields are anchored to the fMRI scan date.

    Args:
        path (Path): Path to ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv.

    Returns:
        pd.DataFrame: Indexed by ID with columns Group, Sex, Age.
    """
    df = pd.read_csv(path, usecols=["SID", "Group", "Sex", "Age"])
    return df.drop_duplicates("SID").set_index("SID")


def amyloid_at_fmri(demo_row: pd.Series, fmri_date) -> tuple:
    """Finds amyloid status and centiloids from the scan closest to the fMRI date.

    Reports both the default (whole-cerebellum reference) and composite-reference
    status/centiloid values for the single selected scan, so all returned values
    come from the same PET session.

    Args:
        demo_row (pd.Series): Row from the MULTISTUDY CSV for this subject.
        fmri_date: fMRI scan date (datetime or date).

    Returns:
        tuple: (amyloid_status, centiloids, status_composite_ref,
            centiloids_composite_ref, days_from_fmri) — all NaN if no amyloid
            scans available.
    """
    fmri_ts = pd.Timestamp(fmri_date)
    best_status, best_centiloids = np.nan, np.nan
    best_status_cref, best_centiloids_cref = np.nan, np.nan
    best_days = np.inf
    for i in range(1, N_AMYLOID_SCANS + 1):
        exam_date = demo_row.get(f"AMYLOID_EXAMDATE_{i}")
        # Coerce status to numeric (0/1) so downstream comparisons are reliable
        status     = pd.to_numeric(demo_row.get(f"AMYLOID_AMYLOID_STATUS_{i}"), errors="coerce")
        centiloids = pd.to_numeric(demo_row.get(f"AMYLOID_CENTILOIDS_{i}"), errors="coerce")
        status_cref     = pd.to_numeric(demo_row.get(f"AMYLOID_AMYLOID_STATUS_COMPOSITE_REF_{i}"), errors="coerce")
        centiloids_cref = pd.to_numeric(demo_row.get(f"AMYLOID_CENTILOIDS_COMPOSITE_REF_{i}"), errors="coerce")
        if pd.isna(exam_date) or pd.isna(status):
            continue
        days = abs((exam_date - fmri_ts).days)
        if days < best_days:
            best_days            = days
            best_status          = status
            best_centiloids      = centiloids
            best_status_cref     = status_cref
            best_centiloids_cref = centiloids_cref
    if best_days == np.inf or best_days > AMYLOID_MAX_DAYS:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    return best_status, best_centiloids, best_status_cref, best_centiloids_cref, best_days


def get_mean_fd(subject: str, cohort: str) -> float:
    """Returns the subject's mean framewise displacement from the SPM realignment file.

    Args:
        subject (str): Subject ID.
        cohort (str): Cohort name (e.g. 'adni', 'bacs').

    Returns:
        float: Mean FD in mm, or NaN if no rp_*.txt file is found.
    """
    rp_files = sorted((PREPROC_DIR / cohort / subject).glob("rest_*/rp_*.txt"))
    if not rp_files:
        return np.nan
    return mean_fd(rp_files[0])


def load_roi_csv(path: Path, n_rois: int) -> np.ndarray:
    """Loads a single-row ROI CSV and returns a 1D array of length n_rois.

    Returns a NaN-filled array (and warns) if the file is missing, unreadable,
    or does not contain exactly n_rois values. 

    Args:
        path (Path): Path to the CSV file.
        n_rois (int): Expected number of ROIs.

    Returns:
        np.ndarray: Shape (n_rois,) — NaN-filled if missing, unreadable, or wrong length.
    """
    if not path.exists():
        return np.full(n_rois, np.nan)
    try:
        arr = np.loadtxt(path, delimiter=",").flatten()
    except Exception as e:
        print(f"  WARNING: could not read {path.name}: {e}. Filling with NaN.")
        return np.full(n_rois, np.nan)
    if arr.size != n_rois:
        print(f"  WARNING: {path.name} has {arr.size} values, expected {n_rois}. Filling with NaN.")
        return np.full(n_rois, np.nan)
    return arr


def has_hurst(subject: str) -> bool:
    """Checks whether the subject has Hurst results in either atlas.

    These subs failed fMRI QC so they have PET but no Hurst and are 
    dropped from the compiled dataset.

    Args:
        subject (str): Subject ID.

    Returns:
        bool: True if at least one Hurst CSV exists for this subject.
    """
    for atlas in ("schaefer400", "desikan_killiany"):
        hurst_dir = DATA_DIR / atlas / "native_space" / "hurst_exponent"
        if any(hurst_dir.glob(f"{subject}_ses-*_{atlas}_hurst_results.csv")):
            return True
    return False


def compile_dataset() -> pd.DataFrame:
    """Builds a long-format CSV with one row per subject per PET session.

    Subjects with matched PET but no Hurst results are skipped entirely.

    Pulls session backbone from find_subjects_to_process, demographics from the
    MULTISTUDY CSV, ADNI diagnosis from the ADNI fMRI CSV, amyloid status from
    the longitudinal MULTISTUDY amyloid records (closest scan to fMRI date),
    and per-ROI Hurst / SUVR / SUVR-change values from the data directory.

    Returns:
        pd.DataFrame: Compiled dataset, also saved to OUTPUT.
    """
    print("Loading reference tables...")
    demo          = load_multistudy(MULTISTUDY_CSV)
    demo_lookup   = build_demo_lookup(demo)
    adni_fmri_meta = load_adni_fmri_meta(ADNI_FMRI_CSV)

    rows = []
    unmatched_demo = []  # subjects with no MULTISTUDY demographics row
    unmatched_adni = []  # ADNI subjects with no ADNI fMRI metadata row
    no_hurst       = []  # subjects with PET but no Hurst, dropped from the dataset

    for cohort in COHORTS:
        print(f"\nProcessing {cohort}...")
        sessions_list = get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)

        for subject, sessions in sessions_list:
            if not has_hurst(subject):
                no_hurst.append(subject)
                continue

            fmri_date    = get_fmri_date(subject, cohort)
            baseline_pet = sessions[0][1]

            demo_row = demo_lookup.get(subject)
            if demo_row is None:
                unmatched_demo.append(subject)
                demo_row = pd.Series(dtype=object)

            # Time-invariant fields
            dob     = demo_row.get("date_of_birth", pd.NaT)
            edu     = demo_row.get("Edu_yrs",               np.nan)
            apoe    = demo_row.get("APOE_Genotype_E4nonE4", np.nan)
            mean_fd_val = get_mean_fd(subject, cohort)

            if cohort == "adni":
                # ADNI fMRI CSV has complete sex, age, and diagnosis at fMRI date
                if subject in adni_fmri_meta.index:
                    adni_meta = adni_fmri_meta.loc[subject]
                else:
                    adni_meta = pd.Series(dtype=object)
                    unmatched_adni.append(subject)
                sex       = adni_meta.get("Sex", np.nan)
                group     = adni_meta.get("Group")
                diagnosis = ADNI_DIAGNOSIS_MAP.get(group, np.nan)
                if pd.notna(group) and group not in ADNI_DIAGNOSIS_MAP:
                    print(f"  WARNING: unmapped ADNI Group '{group}' for {subject}; diagnosis set to NaN.")
            else:
                sex       = demo_row.get("Sex", np.nan)
                diagnosis = "CN"

            (amyloid_status, amyloid_centiloids,
             amyloid_status_cref, amyloid_centiloids_cref, amyloid_days) = (
                amyloid_at_fmri(demo_row, fmri_date)
                if fmri_date else (np.nan, np.nan, np.nan, np.nan, np.nan)
            )

            # SUVR change is per-subject (one file, repeated across sessions)
            s400_change = load_roi_csv(
                DATA_DIR / "schaefer400" / "native_space" / "suvr" / "change" /
                f"{subject}_schaefer400_suvr_change.csv",
                N_ROIS["schaefer400"],
            )
            dk_change = load_roi_csv(
                DATA_DIR / "desikan_killiany" / "native_space" / "suvr" / "change" /
                f"{subject}_desikan_killiany_suvr_change.csv",
                N_DK_SUVR_ROIS,  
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
                    DATA_DIR / "schaefer400" / "native_space" / "hurst_exponent" /
                    f"{subject}_ses-0{ses_num}_schaefer400_hurst_results.csv",
                    N_ROIS["schaefer400"],
                )
                h_dk = load_roi_csv(
                    DATA_DIR / "desikan_killiany" / "native_space" / "hurst_exponent" /
                    f"{subject}_ses-0{ses_num}_desikan_killiany_hurst_results.csv",
                    N_ROIS["desikan_killiany"],
                )
                s400_suvr = load_roi_csv(
                    DATA_DIR / "schaefer400" / "native_space" / "suvr" / f"ses-0{ses_num}" /
                    f"{subject}_ses-0{ses_num}_schaefer400_suvr.csv",
                    N_ROIS["schaefer400"],
                )
                dk_suvr = load_roi_csv(
                    DATA_DIR / "desikan_killiany" / "native_space" / "suvr" / f"ses-0{ses_num}" /
                    f"{subject}_ses-0{ses_num}_desikan_killiany_suvr.csv",
                    N_DK_SUVR_ROIS,
                )

                row = {
                    "id":                    subject,
                    "cohort":                cohort,
                    "timepoint":             ses_num,
                    "fmri_date":             fmri_date,
                    "pet_date":              pet_date.date(),
                    "days_fmri_pet":         days_fmri_pet,
                    "time":                  round(years_bl, 4),
                    "dob":                   dob.date() if pd.notna(dob) else np.nan,
                    "age_at_fmri":           round(age_fmri, 4) if pd.notna(age_fmri) else np.nan,
                    "age_at_pet":            round(age_pet,  4) if pd.notna(age_pet)  else np.nan,
                    "sex":                   sex,
                    "edu":                   edu,
                    "apoe_e4":               apoe,
                    "mean_fd":               round(mean_fd_val, 4) if pd.notna(mean_fd_val) else np.nan,
                    "diagnosis":             diagnosis,
                    "amyloid_status":        amyloid_status,
                    "amyloid_centiloids":    amyloid_centiloids,
                    "amyloid_status_composite_ref":     amyloid_status_cref,
                    "amyloid_centiloids_composite_ref": amyloid_centiloids_cref,
                    "amyloid_days_from_fmri": amyloid_days,
                }

                for i, v in enumerate(h_s400,     1): row[f"hurst_s400_{i}"]       = v
                for i, v in enumerate(h_dk,       1): row[f"hurst_dk_{i}"]         = v
                for i, v in enumerate(s400_suvr,  1): row[f"suvr_s400_{i}"]        = v
                for i, v in enumerate(dk_suvr,    1): row[f"suvr_dk_{i}"]          = v
                for i, v in enumerate(s400_change,1): row[f"suvr_change_s400_{i}"] = v
                for i, v in enumerate(dk_change,  1): row[f"suvr_change_dk_{i}"]   = v

                rows.append(row)

    df = pd.DataFrame(rows)
    print(f"\nTotal rows: {len(df)}  |  Columns: {len(df.columns)}")
    if unmatched_demo:
        print(f"WARNING: {len(unmatched_demo)} subjects had no MULTISTUDY demographics: {unmatched_demo}")
    if unmatched_adni:
        print(f"WARNING: {len(unmatched_adni)} ADNI subjects had no ADNI fMRI metadata: {unmatched_adni}")
    if no_hurst:
        print(f"Dropped {len(no_hurst)} subjects with PET but no Hurst: {no_hurst}")
    df.to_csv(OUTPUT, index=False)
    print(f"Saved to {OUTPUT}")
    return df


if __name__ == "__main__":
    compile_dataset()

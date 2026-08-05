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

# Pull the amyloid data from petcore which has more data than MULTISTUDY CSV 
# and includes a QC flag
SQUID = Path("/home/jagust/petcore/squid_data_aggregator")
ADNI_AMYLOID    = SQUID / "adni/csv_tracer_formatted/AMYLOID/ADNI_AMYLOID_2026-07-30.csv"
BACS_AMYLOID    = SQUID / "bacs/csv_tracer_formatted/PIB-SUVR/LONI_BACS_PIB-SUVR_2026-04-07.csv"
BACS_AMYLOID_QC = SQUID / "bacs/csv_tracer_formatted/PIB-DVR/LONI_BACS_PIB-DVR_2026-04-07.csv"


AMYLOID_MAX_DAYS = 365              # Maximum days between fMRI and amyloid scan to report status (else NaN)
AMYLOID_QC_PASS  = [2, 1]           # Pass or partial pass for QC
AMYLOID_VALUES   = {                # PET core column: dataset column
    "AMYLOID_STATUS":               "amyloid_status",
    "CENTILOIDS":                   "amyloid_centiloids",
    "AMYLOID_STATUS_COMPOSITE_REF": "amyloid_status_composite_ref",
    "CENTILOIDS_COMPOSITE_REF":     "amyloid_centiloids_composite_ref",
}
N_ROIS = {                          # Number of expected ROIs per atlas
    "schaefer400":      400,
    "desikan_killiany": 82,
}
N_DK_SUVR_ROIS = 68

ADNI_DIAGNOSIS_MAP = {              # ADNI Group simplified diagnosis (CN / MCI / AD)
    "CN":   "CN",
    "SMC":  "CN",
    "EMCI": "MCI",
    "MCI":  "MCI",
    "LMCI": "MCI",
    "AD":   "AD",
}


def load_multistudy(path: Path) -> pd.DataFrame:
    """Loads the MULTISTUDY CSV, retaining only demographic columns.

    Args:
        path (Path): Path to the MULTISTUDY FORMAT-1 CSV.

    Returns:
        pd.DataFrame: Subset of the CSV with parsed date columns.
    """
    cols = ["SUBJECT", "Study", "TAU_LBLID_1", "TAU_PTID_1",
            "Sex", "date_of_birth", "Edu_yrs", "APOE_Genotype_E4nonE4"]
    df = pd.read_csv(path, low_memory=False, usecols=cols)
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


def load_amyloid(apply_qc: bool = True) -> pd.DataFrame:
    """Loads the amyloid scans in both cohorts that passed QC.

    BACS values come from the PIB SUVR export and its QC flag from the PIB DVR
    export.

    Args:
        apply_qc (bool): Drop the scans that failed QC. False keeps every scan
            which is how pet_qc_flags.py measures what QC removed.

    Returns:
        pd.DataFrame: One row per kept scan, with the subject ID, scan date,
            and the four amyloid columns.
    """
    adni = pd.read_csv(ADNI_AMYLOID, low_memory=False).rename(columns={"PTID": "id"})
    bacs = pd.read_csv(BACS_AMYLOID, low_memory=False).rename(columns={"LBLID": "id"})
    qc   = pd.read_csv(BACS_AMYLOID_QC, low_memory=False).rename(columns={"LBLID": "id"})
    bacs = bacs.drop(columns="qc_flag").merge(
        qc[["id", "SCANDATE", "qc_flag"]], on=["id", "SCANDATE"], how="left")

    cols = ["id", "SCANDATE", "qc_flag", *AMYLOID_VALUES]
    amy  = pd.concat([adni.reindex(columns=cols), bacs.reindex(columns=cols)])

    # Only an explicit fail drops a scan, an unscored one still counts
    if apply_qc:
        amy = amy[amy["qc_flag"].isin(AMYLOID_QC_PASS) | amy["qc_flag"].isna()]

    amy = amy.rename(columns=AMYLOID_VALUES)
    amy["amyloid_date"] = pd.to_datetime(amy["SCANDATE"])
    return amy


def amyloid_at_fmri(scans: pd.DataFrame, subject: str, fmri_date) -> pd.Series:
    """Finds amyloid status and centiloids from the scan closest to the fMRI date.

    Every value comes from the single selected scan.

    Args:
        scans (pd.DataFrame): Output of load_amyloid.
        subject (str): Subject ID.
        fmri_date: fMRI scan date, or None if the subject has none.

    Returns:
        pd.Series: The four amyloid values and amyloid_days_from_fmri, all NaN if
            no passing scan falls within AMYLOID_MAX_DAYS.
    """
    fields = [*AMYLOID_VALUES.values(), "amyloid_days_from_fmri"]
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
    the PETCORE amyloid exports (closest QC passing scan to fMRI date), and
    per-ROI Hurst / SUVR / SUVR-change values from the data directory.

    Returns:
        pd.DataFrame: Compiled dataset, also saved to OUTPUT.
    """
    print("Loading reference tables...")
    demo          = load_multistudy(MULTISTUDY_CSV)
    demo_lookup   = build_demo_lookup(demo)
    adni_fmri_meta = load_adni_fmri_meta(ADNI_FMRI_CSV)
    amyloid_scans  = load_amyloid()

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

            amyloid = amyloid_at_fmri(amyloid_scans, subject, fmri_date)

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
                    **amyloid,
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

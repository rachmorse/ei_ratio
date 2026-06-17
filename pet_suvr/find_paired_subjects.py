import random
import re
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Configure cohorts to process
COHORTS = ["bacs", "adni"]  # Options: "adni", "bacs"

# PET tracer for file lookup
PET_TRACERS = {
    "adni": ["FTP"],
    "bacs": ["FTP"],
}

# Root directories for PET data 
PET_ROOT_DIRECTORIES = {
    "adni": Path("/home/jagust/xnat/squid/adni"),
    "bacs": Path("/home/jagust/xnat/squid/bacs"),
}

# Root directories for fMRI subject folders
# Note: ADNI fMRI folders use underscores (000_S_0001), PET folders use dashes (000-S-0001)
FMRI_ROOT_DIRECTORIES = {
    "adni": Path("/home/jagust/ziontzja/rsfmri_networks/ADNI_sample/data/ADNI"),
    "bacs": Path("/home/jagust/rs_fMRI/data"),
}

# Path to ADNI fMRI metadata CSV 
ADNI_FMRI_CSV = Path("/home/jagust/rmorse/Desktop/hurst_exponent/data/ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv")

# MULTISTUDY CSV — source of date_of_birth for the age filter
MULTISTUDY_CSV = Path(
    "/home/jagust/petcore/projects/MULTISTUDY_BIGCSV/output/2026-04-16/"
    "MULTISTUDY_CSV_FORMAT-1_withSCAN_MRI-DEP_ALL_n9416_2026-04-16.csv"
)

# Minimum age (years) at fMRI for inclusion. Excludes young controls
MIN_AGE_AT_FMRI = 50

# Glob pattern to find subjects with fMRI data
FMRI_SUBJECT_GLOB = {
    "adni": "*/rest_1/meanADNI_*_I*.nii",  # Image Data ID embedded in filename
    "bacs": "*/rest_1/arda_MRI_dir_path.csv",
}

# Regex to extract the scan date from the path stored inside the fMRI CSV (BACS only)
FMRI_DATE_PATTERNS = {
    "bacs": re.compile(r"(\d{4}-\d{2}-\d{2})\s*$"),
}

# Regex to extract the date from a PET directory name (e.g., PET_2025-10-21_FTP)
PET_DIR_DATE_PATTERN = re.compile(r"^PET_(\d{4}-\d{2}-\d{2})_([A-Za-z0-9]+)$")

# Regex to extract Image Data ID from a meanADNI filename (e.g., meanADNI_..._I1270025.nii)
ADNI_IMG_ID_RE = re.compile(r"_(I\d+)\.nii$", re.IGNORECASE)


# Cached ADNI lookup with Image Data ID to acq_date 
_ADNI_FMRI_LOOKUP: Optional[Dict[str, datetime]] = None


def _load_adni_fmri_lookup() -> Dict[str, datetime]:
    """Reads ADNI_FMRI_CSV and returns {image_id: acq_date} for fMRI_useable == 1 rows.

    Cached after first load.
    """
    global _ADNI_FMRI_LOOKUP
    if _ADNI_FMRI_LOOKUP is not None:
        return _ADNI_FMRI_LOOKUP
    if not ADNI_FMRI_CSV.exists():
        print(f"  ADNI fMRI CSV not found: {ADNI_FMRI_CSV}")
        _ADNI_FMRI_LOOKUP = {}
        return _ADNI_FMRI_LOOKUP
    df = pd.read_csv(ADNI_FMRI_CSV)
    lookup = {}
    for _, row in df.iterrows():
        img_id = str(row["Image Data ID"]).strip()
        try:
            lookup[img_id] = datetime.strptime(str(row["Acq Date"]).strip(), "%m/%d/%y")
        except ValueError:
            pass
    _ADNI_FMRI_LOOKUP = lookup
    return lookup


# Cached subject ID - date_of_birth lookup 
_DOB_LOOKUP: Optional[Dict[str, pd.Timestamp]] = None


def _load_dob_lookup() -> Dict[str, pd.Timestamp]:
    """Reads MULTISTUDY_CSV and returns {subject_id: date_of_birth}.

    Keys on both TAU_LBLID_1 (BACS e.g. 'B00-001') and TAU_PTID_1 (ADNI
    e.g. '000_S_0001') so a single lookup includes all cohorts. Cached after
    first load.
    """
    global _DOB_LOOKUP
    if _DOB_LOOKUP is not None:
        return _DOB_LOOKUP
    if not MULTISTUDY_CSV.exists():
        print(f"  MULTISTUDY CSV not found: {MULTISTUDY_CSV}")
        _DOB_LOOKUP = {}
        return _DOB_LOOKUP
    df = pd.read_csv(
        MULTISTUDY_CSV, low_memory=False,
        usecols=["TAU_LBLID_1", "TAU_PTID_1", "date_of_birth"],
    )
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    lookup = {}
    for _, row in df.iterrows():
        dob = row["date_of_birth"]
        if pd.isna(dob):
            continue
        for key in (row["TAU_LBLID_1"], row["TAU_PTID_1"]):
            if pd.notna(key):
                lookup[str(key).strip()] = dob
    _DOB_LOOKUP = lookup
    return lookup


def parse_fmri_date(subject: str, cohort: str) -> Optional[datetime]:
    """Returns the fMRI scan date for a subject.

    ADNI: finds the meanADNI file in rest_1, extracts the Image Data ID from
    the filename, and looks it up in ADNI_FMRI_CSV.
    BACS: reads the date from arda_MRI_dir_path.csv in the subject folder.

    Args:
        subject: Subject ID (dashes for ADNI, e.g. '000-S-0001').
        cohort: Cohort name (e.g. 'bacs', 'adni').

    Returns:
        Parsed fMRI scan date, or None if not found.
    """
    if cohort == "adni":
        fmri_root = FMRI_ROOT_DIRECTORIES["adni"]
        if fmri_root is None:
            return None
        folder = subject
        rest1 = fmri_root / folder / "rest_1"
        if not rest1.exists():
            return None
        mean_files = list(rest1.glob("meanADNI_*_I*.nii"))
        if not mean_files:
            return None
        m = ADNI_IMG_ID_RE.search(mean_files[0].name)
        if not m:
            return None
        return _load_adni_fmri_lookup().get(m.group(1))

    fmri_root = FMRI_ROOT_DIRECTORIES.get(cohort)
    pattern   = FMRI_DATE_PATTERNS.get(cohort)
    if fmri_root is None or pattern is None:
        return None

    csv_path = fmri_root / subject / "rest_1" / "arda_MRI_dir_path.csv"
    if not csv_path.exists():
        return None

    try:
        content = csv_path.read_text().strip()
        match = pattern.search(content)
        if not match:
            print(f"  No date found in fMRI CSV for {subject}: {csv_path}")
            return None
        return datetime.strptime(match.group(1), "%Y-%m-%d")
    except Exception as e:
        print(f"  Error reading fMRI CSV for {subject}: {e}")
        return None


def get_pet_dates(subject: str, cohort: str) -> List[Tuple[datetime, str]]:
    """Finds all PET scan dates for a subject by scanning their PET directory.

    Args:
        subject: Subject ID.
        cohort: Cohort name (e.g. 'bacs', 'adni').

    Returns:
        List of (scan_date, tracer) tuples found for the subject.
    """
    pet_root = PET_ROOT_DIRECTORIES.get(cohort)
    if pet_root is None:
        return []

    pet_subject = subject.replace("_", "-") if cohort == "adni" else subject
    subject_pet_dir = pet_root / pet_subject
    if not subject_pet_dir.exists():
        return []

    allowed_tracers = set(PET_TRACERS.get(cohort, []))
    dates = []

    for entry in sorted(subject_pet_dir.iterdir()):
        if not entry.is_dir():
            continue
        match = PET_DIR_DATE_PATTERN.match(entry.name)
        if not match:
            continue
        date_str, tracer = match.group(1), match.group(2)
        if tracer not in allowed_tracers:
            continue
        try:
            dates.append((datetime.strptime(date_str, "%Y-%m-%d"), tracer))
        except ValueError:
            print(f"  Could not parse PET date from {entry.name} for {subject}")

    return dates


def _passes_age_filter(subject: str, cohort: str) -> bool:
    """Returns True if the subject is at least MIN_AGE_AT_FMRI at their fMRI scan.

    Used as the step-1 inclusion gate so young controls are excluded from every
    downstream count (summary table and compiled dataset). Subjects whose fMRI
    date or date_of_birth cannot be resolved pass through here and are dropped
    later by the usual missing-data handling.

    Args:
        subject: Subject ID.
        cohort: Cohort name (e.g., 'bacs', 'adni').

    Returns:
        True to keep the subject, False to exclude as a young control.
    """
    fmri_date = parse_fmri_date(subject, cohort)
    if fmri_date is None:
        return True
    dob = _load_dob_lookup().get(subject)
    if dob is None:
        return True
    return (pd.Timestamp(fmri_date) - dob).days / 365.25 >= MIN_AGE_AT_FMRI


def get_subjects_with_fmri(cohort: str) -> List[str]:
    """Discovers all subjects that have fMRI data in the fMRI root.

    ADNI: globs for meanADNI files, verifies each Image Data ID is in the
    ADNI CSV (fMRI_useable == 1), and returns subject IDs normalized to
    dashes (000-S-0001) to match the PET directory format.

    BACS: globs for arda_MRI_dir_path.csv files.

    Subjects under MIN_AGE_AT_FMRI at their fMRI scan (e.g. young controls) are
    excluded here, at discovery, so the exclusion propagates to every downstream
    count.

    Args:
        cohort: Cohort name (e.g., 'bacs', 'adni').

    Returns:
        Sorted list of subject IDs.
    """
    fmri_root    = FMRI_ROOT_DIRECTORIES.get(cohort)
    glob_pattern = FMRI_SUBJECT_GLOB.get(cohort)

    if fmri_root is None or glob_pattern is None:
        return []

    if not fmri_root.exists():
        print(f"  fMRI root directory not found: {fmri_root}")
        return []

    if cohort == "adni":
        lookup = _load_adni_fmri_lookup()
        subjects = set()
        for p in fmri_root.glob(glob_pattern):
            m = ADNI_IMG_ID_RE.search(p.name)
            if m and m.group(1) in lookup:
                folder = p.relative_to(fmri_root).parts[0]
                subjects.add(folder)
    else:
        subjects = {
            p.relative_to(fmri_root).parts[0]
            for p in fmri_root.glob(glob_pattern)
        }

    return sorted(s for s in subjects if _passes_age_filter(s, cohort))


def find_longitudinal_subjects(
    matched: List[Tuple[str, datetime, datetime, str]], cohort: str
) -> List[Tuple[str, datetime, List[datetime]]]:
    """Finds subjects with additional PET scans after their matched (baseline) PET scan.

    Args:
        matched: Output of find_matched_subjects — (subject, fmri_date, pet_date, tracer) tuples.
        cohort: Cohort name (e.g., 'bacs', 'adni').

    Returns:
        List of (subject_id, baseline_pet_date, follow_up_pet_dates) for subjects
        with at least one follow-up PET scan.
    """
    longitudinal = []

    for subject, _fmri_date, baseline_pet, tracer in matched:
        all_pet_dates = get_pet_dates(subject, cohort)
        followups = sorted(
            d for d, t in all_pet_dates if t == tracer and d > baseline_pet
        )
        if followups:
            longitudinal.append((subject, baseline_pet, followups))

    return longitudinal


def get_subjects_with_pet_sessions(
    cohort: str, threshold_days: int = 90
) -> List[Tuple[str, List[Tuple[int, datetime, Path]]]]:
    """Returns subjects with at least one PET scan within threshold_days of fMRI.
 
    Session 1 is the PET scan closest to the fMRI date (within the threshold).
    Sessions 2, 3, ... are subsequent same-tracer scans in chronological order.

    Args:
        cohort: Cohort name (e.g., 'bacs', 'adni').
        threshold_days: Maximum days between fMRI and matched PET scan.

    Returns:
        List of (subject_id, sessions) where sessions is a list of
        (session_number, pet_date, pet_path) tuples.
    """
    pet_root = PET_ROOT_DIRECTORIES.get(cohort)
    if pet_root is None:
        print(f"No PET root configured for cohort '{cohort}'.")
        return []

    subjects = get_subjects_with_fmri(cohort)
    if not subjects:
        print(f"No fMRI subjects found for cohort '{cohort}'.")
        return []

    result = []

    for subject in subjects:
        fmri_date = parse_fmri_date(subject, cohort)
        if fmri_date is None:
            continue

        all_pet = get_pet_dates(subject, cohort)

        close = [
            (pd, t) for pd, t in all_pet
            if abs((pd - fmri_date).days) <= threshold_days
        ]
        if not close:
            continue

        # Take the closest match as session 1
        baseline_date, tracer = min(close, key=lambda x: abs((x[0] - fmri_date).days))

        followups = sorted(
            (pd, t) for pd, t in all_pet
            if t == tracer and pd > baseline_date
        )

        sessions = []
        for ses_num, (pet_date, pet_tracer) in enumerate(
            [(baseline_date, tracer)] + followups, start=1
        ):
            date_str = pet_date.strftime("%Y-%m-%d")
            pet_folder = subject.replace("_", "-") if cohort == "adni" else subject
            pet_path = pet_root / pet_folder / f"PET_{date_str}_{pet_tracer}" / "analysis" / "wsuvr_cereg.nii"
            sessions.append((ses_num, pet_date, pet_path))

        result.append((subject, sessions))

    print(f"Cohort '{cohort}': {len(result)} subjects with matched PET sessions.")
    return result


def collect_cohort_stats(cohort: str) -> Dict:
    """Collects all summary statistics for a cohort in a single pass.

    Args:
        cohort: Cohort name (e.g., 'bacs', 'adni').

    Returns:
        Dict with n_fmri, n_any_pet, n_matched_90, n_matched_180,
        n_longitudinal, n_pet_obs, mean_followup_yr.
    """
    subjects = get_subjects_with_fmri(cohort)
    n_fmri = len(subjects)
    n_any_pet = 0
    matched_90, matched_180 = [], []

    for subject in subjects:
        fmri_date = parse_fmri_date(subject, cohort)
        if fmri_date is None:
            continue

        pet_dates = get_pet_dates(subject, cohort)
        if pet_dates:
            n_any_pet += 1

        for threshold, bucket in [(90, matched_90), (180, matched_180)]:
            close = [
                (pd, t) for pd, t in pet_dates
                if abs((pd - fmri_date).days) <= threshold
            ]
            if threshold == 90 and len(close) > 1:
                print(f"  Warning: {subject} has multiple PET scans within 90 days of fMRI")
            for pd, t in close:
                bucket.append((subject, fmri_date, pd, t))

    def _pet_obs_and_followup(matched):
        longitudinal = find_longitudinal_subjects(matched, cohort)
        n_long = len(longitudinal)
        n_subs = len({m[0] for m in matched})
        n_obs = (n_subs - n_long) + sum(1 + len(fu) for _, _, fu in longitudinal)
        mean_yr = (
            sum((fu[-1] - base).days / 365.25 for _, base, fu in longitudinal) / n_long
            if n_long else None
        )
        return n_long, n_obs, mean_yr

    n_long_90,  n_obs_90,  mean_yr_90  = _pet_obs_and_followup(matched_90)
    n_long_180, n_obs_180, mean_yr_180 = _pet_obs_and_followup(matched_180)

    return {
        "n_fmri": n_fmri,
        "n_any_pet": n_any_pet,
        "n_matched_90": len({m[0] for m in matched_90}),
        "n_matched_180": len({m[0] for m in matched_180}),
        "n_longitudinal_90": n_long_90,
        "n_longitudinal_180": n_long_180,
        "n_pet_obs_90": n_obs_90,
        "n_pet_obs_180": n_obs_180,
        "mean_followup_yr_90": mean_yr_90,
        "mean_followup_yr_180": mean_yr_180,
    }


def _fmt_yr(val):
    """Formats a float as a string with one decimal place or 'N/A' if None."""
    return f"{val:.1f}" if val is not None else "N/A"


def _fmri_source_path(subject: str, cohort: str) -> Optional[Path]:
    """Returns the file used to determine the fMRI date for a subject, or None."""
    fmri_root = FMRI_ROOT_DIRECTORIES.get(cohort)
    if fmri_root is None:
        return None
    if cohort == "adni":
        files = list((fmri_root / subject / "rest_1").glob("meanADNI_*_I*.nii"))
        return files[0] if files else None
    return fmri_root / subject / "rest_1" / "arda_MRI_dir_path.csv"


def print_sample_subjects(cohort: str, n: int = 2) -> None:
    """Prints a random sample of matched subjects with their fMRI/PET dates,
    inter-scan gaps, and file paths so each run can be spot-checked.

    Args:
        cohort: Cohort name (e.g., 'bacs', 'adni').
        n: Number of subjects to sample.
    """
    matched = get_subjects_with_pet_sessions(cohort)
    if not matched:
        return

    sample = random.sample(matched, min(n, len(matched)))
    print(f"\n--- Random sample of {len(sample)}/{len(matched)} matched subjects ({cohort}) ---")

    for subject, sessions in sample:
        fmri_date = parse_fmri_date(subject, cohort)
        print(f"Subject {subject}")
        print(f"  fMRI       {fmri_date.date()}   [{_fmri_source_path(subject, cohort)}]")

        prev = fmri_date
        for ses_num, pet_date, pet_path in sessions:
            from_fmri = (pet_date - fmri_date).days
            from_prev = (pet_date - prev).days
            status = "ok" if Path(pet_path).exists() else "MISSING"
            print(
                f"  PET ses-0{ses_num} {pet_date.date()}   "
                f"({from_fmri:+d}d from fMRI, {from_prev:+d}d from prev)   [{status}] {pet_path}"
            )
            prev = pet_date


def main():
    """Prints a summary table of paired fMRI and PET data across cohorts."""
    headers = [
        "Cohort", "fMRI", "Any PET",
        "PET≤90d", "Long(90d)", "PET obs(90d)", "Follow-up(90d)",
        "PET≤180d", "Long(180d)", "PET obs(180d)", "Follow-up(180d)",
    ]
    col_w = [8, 6, 9, 9, 10, 13, 15, 10, 11, 14, 15]

    print("  ".join(h.ljust(w) for h, w in zip(headers, col_w)))
    print("  ".join("-" * w for w in col_w))

    for cohort in COHORTS:
        s = collect_cohort_stats(cohort)
        row = [
            cohort,
            s["n_fmri"],
            s["n_any_pet"],
            s["n_matched_90"],
            s["n_longitudinal_90"],
            s["n_pet_obs_90"],
            _fmt_yr(s["mean_followup_yr_90"]),
            s["n_matched_180"],
            s["n_longitudinal_180"],
            s["n_pet_obs_180"],
            _fmt_yr(s["mean_followup_yr_180"]),
        ]
        print("  ".join(str(v).ljust(w) for v, w in zip(row, col_w)))

    for cohort in COHORTS:
        print_sample_subjects(cohort)

    print("\nDone!")


if __name__ == "__main__":
    main()

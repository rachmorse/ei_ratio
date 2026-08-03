"""Builds a list of subjects (BACS + ADNI) to run fMRI preprocessing on.

Each subject contributes their earliest qualifying fMRI session. A later 
session is used only when the earliest does not pass the filters (e.g. has no
qualifying PET scan).

BACS  raw source: /home/jagust-readonly/arda/lblid/<subj>/MRI*_3T_<date>/
      qualifying scan = the 2.6 mm iso SAG baseline resting run
      (<subj>mb_bold_mb4_2p6mmiso_SAG[_pre][_rest1]_*.tgz, excludes the
      post-drug / second runs _post and rest2), matching the lab's BACS_rsdata.py.
      Raw data come from arda. The FS 7.1 recon used for filtering comes from squid.

ADNI  raw source (hybrid): primary = Jacob's tarballs
      (.../ADNI/<SID>/rest_1/ADNI<SID>_all.tgz). Fallback = the ADNI3_fMRI
      multiband set (<sess>/func/tmp), confirmed byte-identical in voxel data +
      geometry for shared scans, used only where Jacob lacks raw or a different
      session is needed to meet the PET window. The 'source' column records which
      was used. 

Inclusion filters (evaluated per session at the session's fMRI date):
  - age >= MIN_AGE_AT_FMRI at fMRI
  - at least one FTP PET scan within PET_THRESHOLD_DAYS of fMRI
  - a completed recon-all REQUIRED_RECON_VERSION in squid for the timepoint (all subs should have this)

Output: data/subjects_to_process.csv with one row per subject:
    id, cohort, fmri_date, n_sessions, source, source_path, age_at_fmri,
    nearest_pet_days, recon_path
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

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

# Regex to extract the scan date from the path stored inside the fMRI CSV (BACS only)
FMRI_DATE_PATTERNS = {
    "bacs": re.compile(r"(\d{4}-\d{2}-\d{2})\s*$"),
}

# Regex to extract the date from a PET directory name (e.g., PET_2025-10-21_FTP)
PET_DIR_DATE_PATTERN = re.compile(r"^PET_(\d{4}-\d{2}-\d{2})_([A-Za-z0-9]+)$")

# Regex to extract Image Data ID from a meanADNI filename (e.g., meanADNI_..._I1270025.nii)
ADNI_IMG_ID_RE = re.compile(r"_(I\d+)\.nii$", re.IGNORECASE)

# Raw fMRI sources for subject discovery
BACS_ARDA = Path("/home/jagust-readonly/arda/lblid")
ADNI_JACOB = Path("/home/jagust/ziontzja/rsfmri_networks/ADNI_sample/data/ADNI")
ADNI_FMRI3 = Path("/home/jagust/ADNI3_fMRI/data")
OUTPUT = Path(__file__).parent / "subjects_to_process.csv"

# Max days between fMRI and PET
PET_THRESHOLD_DAYS = 180

REQUIRED_RECON_VERSION = "7.1"

# BACS e.g. B00-001
BACS_SUBJECT_RE = re.compile(r"^B\d{2}-\d{3}$")
# BACS e.g. MRI_3T_2015-04-20
BACS_SESSION_RE = re.compile(r"^MRI\d*_3T_(\d{4}-\d{2}-\d{2})$")
BACS_REST_RE = re.compile(
    r"mb_bold_mb4_2p6mmiso_SAG(_pre)?(_rest)?1?_\d+\.tgz$", re.IGNORECASE
)

# ADNI e.g. 000_S_0001
ADNI_SUBJECT_RE = re.compile(r"^\d{3}_S_\d+$")
# ADNI3_fMRI e.g. 000_S_0001_1900-01-01
ADNI_FMRI3_SESSION_RE = re.compile(r"^(\d{3}_S_\d+)_(\d{4}-\d{2}-\d{2})$")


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
        subject (str): Subject ID (dashes for ADNI, e.g. '000-S-0001').
        cohort (str): Cohort name (e.g. 'bacs', 'adni').

    Returns:
        Optional[datetime]: Parsed fMRI scan date, or None if not found.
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
        subject (str): Subject ID.
        cohort (str): Cohort name (e.g. 'bacs', 'adni').

    Returns:
        List[Tuple[datetime, str]]: (scan_date, tracer) tuples found for the subject.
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


def find_bacs() -> list:
    """Returns all qualifying BACS resting-BOLD sessions (one dict per session)."""
    sessions = []
    for subj_dir in sorted(p for p in BACS_ARDA.iterdir()
                           if p.is_dir() and BACS_SUBJECT_RE.match(p.name)):
        for sess in subj_dir.iterdir():
            m = BACS_SESSION_RE.match(sess.name)
            if not (m and sess.is_dir()):
                continue
            has_rest = any(
                BACS_REST_RE.search(f.name) and "sbref" not in f.name.lower()
                for f in sess.iterdir()
            )
            if has_rest:
                sessions.append({
                    "id":          subj_dir.name,
                    "cohort":      "bacs",
                    "fmri_date":   m.group(1),
                    "source_path": str(sess),
                    "source":      "arda",
                })
    return sessions


def find_adni() -> list:
    """Returns hybrid ADNI candidate sessions (one dict per session)."""
    sessions = []
    jacob_scan = {}  # sid -> Jacob's scan date (to prevent duplicates in ADNI3_fMRI)

    for subj_dir in sorted(ADNI_JACOB.iterdir()):
        sid = subj_dir.name
        if not (subj_dir.is_dir() and ADNI_SUBJECT_RE.match(sid)):
            continue
        tarball = subj_dir / "rest_1" / f"ADNI{sid}_all.tgz"
        if not tarball.exists():
            continue
        fmri_date = parse_fmri_date(sid, "adni")
        if fmri_date is None:
            continue
        ds = fmri_date.strftime("%Y-%m-%d")
        jacob_scan[sid] = ds
        sessions.append({
            "id": sid, "cohort": "adni", "fmri_date": ds,
            "source_path": str(tarball), "source": "jacob",
        })

    for sess_dir in sorted(ADNI_FMRI3.iterdir()):
        m = ADNI_FMRI3_SESSION_RE.match(sess_dir.name)
        if not (m and sess_dir.is_dir()):
            continue
        sid, ds = m.group(1), m.group(2)
        if jacob_scan.get(sid) == ds:
            continue  # Jacob's tarball already covers this scan
        tmp = sess_dir / "func" / "tmp"
        if not any(tmp.glob("ADNI_*_I*.nii")):
            continue  # raw was cleaned from this temp dir so it's unusable
        sessions.append({
            "id": sid, "cohort": "adni", "fmri_date": ds,
            "source_path": str(tmp), "source": "adni3fmri",
        })
    return sessions


def find_recon71(subject: str, cohort: str, fmri_date: str) -> str:
    """Returns the path to a completed recon-all 7.1 for the fMRI timepoint, else "".

    Checks each freesurfer* recon for the required version (build-stamp.txt),
    completion (recon-all.done), and the rnu.nii / raparc+aseg.nii that
    fMRI preproc needs.

    Args:
        subject (str): Subject ID (ADNI underscores are converted to dashes for squid).
        cohort (str): Cohort name ('bacs' or 'adni').
        fmri_date (str): fMRI session date as 'YYYY-MM-DD'.

    Returns:
        str: Path string of the qualifying recon dir, or "" if none.
    """
    squid_root = PET_ROOT_DIRECTORIES.get(cohort)
    if squid_root is None:
        return ""
    squid_subj = subject.replace("_", "-") if cohort == "adni" else subject
    subj_dir = squid_root / squid_subj
    if not subj_dir.is_dir():
        return ""

    # Some subjects have a same-day 1.5T session, so prefer the 3T T1 to match the BOLD
    sessions = sorted(subj_dir.glob(f"MRI_{fmri_date}_*"),
                      key=lambda p: "_3T" not in p.name)
    for sess in sessions:
        for fs in sess.glob("freesurfer*"):
            stamp = fs / "scripts" / "build-stamp.txt"
            done  = fs / "scripts" / "recon-all.done"
            try:
                if not (stamp.exists() and done.exists()):
                    continue
                if REQUIRED_RECON_VERSION not in stamp.read_text(errors="ignore"):
                    continue
                if (fs / "rnu.nii").exists() and (fs / "raparc+aseg.nii").exists():
                    return str(fs)
            except OSError:
                # Unreadable recon dir (e.g. permissions) — treat as not available
                continue
    return ""


def select_and_filter(sessions: list) -> pd.DataFrame:
    """Filters sessions and keeps, per subject, the earliest qualifying one.

    For every session the age / PET-window / recon-7.1 filters are applied. Among
    the sessions that pass for a subject, the earliest is kept. PET dates and DOB
    are looked up once per subject.

    Args:
        sessions (list): Session dicts from find_bacs / find_adni.

    Returns:
        pd.DataFrame: pd.DataFrame with one row per kept subject.
    """
    dob_lookup = _load_dob_lookup()

    by_subject = {}  # (id, cohort) -> list of session dicts
    for s in sessions:
        by_subject.setdefault((s["id"], s["cohort"]), []).append(s)

    kept = []
    for (subj_id, cohort), subj_sessions in by_subject.items():
        dob = dob_lookup.get(subj_id)
        pet_dates = [pd.Timestamp(d) for d, _ in get_pet_dates(subj_id, cohort)]

        candidates = []
        for s in subj_sessions:
            fmri_ts = pd.Timestamp(s["fmri_date"])

            age = (fmri_ts - dob).days / 365.25 if dob is not None else None
            if age is not None and age < MIN_AGE_AT_FMRI:
                continue

            nearest = min((abs((p - fmri_ts).days) for p in pet_dates), default=None)
            if nearest is None or nearest > PET_THRESHOLD_DAYS:
                continue

            recon_path = find_recon71(subj_id, cohort, s["fmri_date"])
            if not recon_path:
                continue

            candidates.append({
                **s,
                "age_at_fmri":      round(age, 2) if age is not None else None,
                "nearest_pet_days": nearest,
                "recon_path":       recon_path,
            })

        if not candidates:
            continue
        best = min(candidates,
                   key=lambda c: (0 if c.get("source") == "jacob" else 1,
                                  c["fmri_date"]))
        best["n_sessions"] = len(subj_sessions)
        kept.append(best)

    cols = ["id", "cohort", "fmri_date", "n_sessions", "source", "source_path",
            "age_at_fmri", "nearest_pet_days", "recon_path"]
    return pd.DataFrame(kept)[cols].sort_values(["cohort", "id"]).reset_index(drop=True)


# Cached {(cohort, subject_id): fmri_date} from the subject list CSV
_SUBJECT_FMRI_DATES: Optional[Dict[Tuple[str, str], datetime]] = None


def _load_subject_fmri_dates() -> Dict[Tuple[str, str], datetime]:
    """Reads OUTPUT and returns {(cohort, id): fmri_date}.

    The CSV is the canonical subject list written by main(); its fmri_date is
    each subject's earliest qualifying session. Cached after first load.
    """
    global _SUBJECT_FMRI_DATES
    if _SUBJECT_FMRI_DATES is not None:
        return _SUBJECT_FMRI_DATES
    if not OUTPUT.exists():
        print(f"  Subject list not found: {OUTPUT}. Run this script's main() first.")
        _SUBJECT_FMRI_DATES = {}
        return _SUBJECT_FMRI_DATES
    df = pd.read_csv(OUTPUT, usecols=["id", "cohort", "fmri_date"])
    lookup = {}
    for _, row in df.iterrows():
        lookup[(str(row["cohort"]), str(row["id"]))] = datetime.strptime(
            str(row["fmri_date"]), "%Y-%m-%d"
        )
    _SUBJECT_FMRI_DATES = lookup
    return lookup


def get_fmri_date(subject: str, cohort: str) -> Optional[datetime]:
    """Returns a subject's earliest qualifying fMRI date from the subject list.

    Args:
        subject (str): Subject ID.
        cohort (str): Cohort name (e.g. 'bacs', 'adni').

    Returns:
        Optional[datetime]: The fMRI date selected by main(), or None if the subject is not listed.
    """
    return _load_subject_fmri_dates().get((cohort, subject))


def get_subjects_with_pet_sessions(
    cohort: str, threshold_days: int = 180
) -> List[Tuple[str, List[Tuple[int, datetime, Path]]]]:
    """Returns subjects with at least one PET scan within threshold_days of fMRI.

    Args:
        cohort (str): Cohort name (e.g. 'bacs', 'adni').
        threshold_days (int): Maximum days between fMRI and matched PET scan.

    Returns:
        List[Tuple[str, List[Tuple[int, datetime, Path]]]]: (subject_id, sessions) where sessions is a list of
            (session_number, pet_date, pet_path) tuples.
    """
    pet_root = PET_ROOT_DIRECTORIES.get(cohort)
    if pet_root is None:
        print(f"No PET root configured for cohort '{cohort}'.")
        return []

    fmri_dates = _load_subject_fmri_dates()
    subjects = sorted(s for c, s in fmri_dates if c == cohort)
    if not subjects:
        print(f"No subjects listed for cohort '{cohort}'.")
        return []

    result = []

    for subject in subjects:
        fmri_date = fmri_dates[(cohort, subject)]
        all_pet = get_pet_dates(subject, cohort)

        close = [
            (pet_date, tracer) for pet_date, tracer in all_pet
            if abs((pet_date - fmri_date).days) <= threshold_days
        ]
        if not close:
            continue

        # Take the closest match as session 1
        baseline_date, tracer = min(close, key=lambda x: abs((x[0] - fmri_date).days))

        followups = sorted(
            (pet_date, t) for pet_date, t in all_pet
            if t == tracer and pet_date > baseline_date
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


def main() -> None:
    print("Scanning BACS arda...")
    bacs = find_bacs()
    print(f"  BACS qualifying sessions: {len(bacs)} "
          f"({len({s['id'] for s in bacs})} subjects)")

    print("Scanning ADNI (Jacob tarballs + ADNI3_fMRI fallback)...")
    adni = find_adni()
    print(f"  ADNI candidate sessions: {len(adni)} "
          f"({len({s['id'] for s in adni})} subjects)")

    print(f"\nFiltering (age >= {MIN_AGE_AT_FMRI}, PET within {PET_THRESHOLD_DAYS} "
          f"days, recon-all {REQUIRED_RECON_VERSION}) and selecting earliest "
          f"qualifying session per subject...")
    df = select_and_filter(bacs + adni)

    n_bacs = (df.cohort == "bacs").sum()
    n_adni = (df.cohort == "adni").sum()
    print(f"  BACS subjects kept: {n_bacs}")
    print(f"  ADNI subjects kept: {n_adni}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"\nTotal subjects: {len(df)}")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()

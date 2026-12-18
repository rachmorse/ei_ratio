"""Builds the list of BACS and ADNI subjects to run fMRI preprocessing on.

Each subject contributes their earliest fMRI session that passes the age, PET, and recon-all filters.
"""

import logging
import re
import sys
from datetime import datetime
from functools import cache
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ADNI_FMRI3,
    ADNI_FMRI_CSV,
    ADNI_JACOB,
    BACS_ARDA,
    MIN_AGE_AT_FMRI,
    MULTISTUDY_CSV,
    PET_MAX_DAYS,
    REQUIRED_RECON_VERSION,
    SUBJECTS_CSV,
    XNAT_SQUID,
)
from shared.log_utils import run_log_path, setup_logging

# Configure
DEBUG = False  # Show debug messages

# PET tracer for file lookup
PET_TRACERS = {
    "adni": ["FTP"],
    "bacs": ["FTP"],
}

# Regex to extract the date from a PET directory name (e.g., PET_2025-10-21_FTP)
PET_DIR_DATE_PATTERN = re.compile(r"^PET_(\d{4}-\d{2}-\d{2})_([A-Za-z0-9]+)$")

# Regex to extract Image Data ID from a meanADNI filename (e.g., meanADNI_..._I1270025.nii)
ADNI_IMG_ID_RE = re.compile(r"_(I\d+)\.nii$", re.IGNORECASE)

# BACS (e.g., B00-001)
BACS_SUBJECT_RE = re.compile(r"^B\d{2}-\d{3}$")
# BACS (e.g., MRI_3T_2015-04-20)
BACS_SESSION_RE = re.compile(r"^MRI\d*_3T_(\d{4}-\d{2}-\d{2})$")
# BACS resting baseline SAG run, matches BACS_rsdata.py (excludes _post and rest2)
BACS_REST_RE = re.compile(r"mb_bold_mb4_2p6mmiso_SAG(_pre)?(_rest)?1?_\d+\.tgz$", re.IGNORECASE)

# ADNI (e.g., 000_S_0001)
ADNI_SUBJECT_RE = re.compile(r"^\d{3}_S_\d+$")
# ADNI3_fMRI (e.g., 000_S_0001_1900-01-01)
ADNI_FMRI3_SESSION_RE = re.compile(r"^(\d{3}_S_\d+)_(\d{4}-\d{2}-\d{2})$")

logger = logging.getLogger(__name__)


def squid_folder(subject: str, cohort: str) -> Path:
    """Returns the subject's PET and FreeSurfer folder in squid.

    Args:
        subject: Subject ID (ADNI underscores are converted to dashes for squid).
        cohort: Cohort name ('bacs' or 'adni').

    Returns:
        Path to the subject's squid folder.
    """
    squid_subject = subject.replace("_", "-") if cohort == "adni" else subject
    return XNAT_SQUID / cohort / squid_subject


def bacs_rest_runs(session_dir: Path) -> list[Path]:
    """Returns the baseline SAG resting tarballs in a BACS arda session.

    Args:
        session_dir: arda MRI session folder.

    Returns:
        Tarballs that match BACS_REST_RE, leaving out the sbref runs.
    """
    return [f for f in session_dir.iterdir() if BACS_REST_RE.search(f.name) and "sbref" not in f.name.lower()]


@cache
def _load_adni_fmri_lookup() -> dict[str, datetime]:
    """Reads ADNI_FMRI_CSV and returns {image_id: acq_date}.

    Cached after first load.
    """
    if not ADNI_FMRI_CSV.exists():
        logger.warning(f"ADNI fMRI CSV not found: {ADNI_FMRI_CSV}")
        return {}
    df = pd.read_csv(ADNI_FMRI_CSV)
    lookup = {}
    for _, row in df.iterrows():
        img_id = str(row["Image Data ID"]).strip()
        try:
            lookup[img_id] = datetime.strptime(str(row["Acq Date"]).strip(), "%m/%d/%y")
        except ValueError:
            pass
    return lookup


@cache
def _load_dob_lookup() -> dict[str, pd.Timestamp]:
    """Reads MULTISTUDY_CSV and returns {subject_id: date_of_birth}.

    Keys on both TAU_LBLID_1 (BACS, e.g., 'B00-001') and TAU_PTID_1 (ADNI,
    e.g., '000_S_0001') to cover all cohorts in one lookup. Cached after
    first load.
    """
    if not MULTISTUDY_CSV.exists():
        logger.warning(f"MULTISTUDY CSV not found: {MULTISTUDY_CSV}")
        return {}
    df = pd.read_csv(
        MULTISTUDY_CSV,
        low_memory=False,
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
    return lookup


def adni_fmri_date(subject: str) -> datetime | None:
    """Returns the scan date of an ADNI subject's fMRI in ADNI_JACOB.

    Finds the meanADNI file in rest_1, extracts the Image Data ID from
    the filename, and looks it up in ADNI_FMRI_CSV.

    Args:
        subject: Subject ID (e.g., '000_S_0001').

    Returns:
        Parsed fMRI scan date, or None if not found.
    """
    rest1 = ADNI_JACOB / subject / "rest_1"
    if not rest1.exists():
        return None
    mean_files = list(rest1.glob("meanADNI_*_I*.nii"))
    if not mean_files:
        return None
    m = ADNI_IMG_ID_RE.search(mean_files[0].name)
    if not m:
        return None
    return _load_adni_fmri_lookup().get(m.group(1))


def get_pet_dates(subject: str, cohort: str) -> list[tuple[datetime, str]]:
    """Finds all PET scan dates for a subject by scanning their PET directory.

    Args:
        subject: Subject ID.
        cohort: Cohort name ('bacs' or 'adni').

    Returns:
        (scan_date, tracer) tuples found for the subject.
    """
    subject_pet_dir = squid_folder(subject, cohort)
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
            logger.warning(f"{subject}: could not parse PET date from {entry.name}")

    return dates


def find_bacs() -> list[dict[str, str]]:
    """Returns all qualifying BACS resting-BOLD sessions (one dict per session)."""
    sessions = []
    for subj_dir in sorted(p for p in BACS_ARDA.iterdir() if p.is_dir() and BACS_SUBJECT_RE.match(p.name)):
        for sess in subj_dir.iterdir():
            m = BACS_SESSION_RE.match(sess.name)
            if not (m and sess.is_dir()):
                continue
            if bacs_rest_runs(sess):
                sessions.append(
                    {
                        "id": subj_dir.name,
                        "cohort": "bacs",
                        "fmri_date": m.group(1),
                        "source_path": str(sess),
                        "source": "arda",
                    }
                )
    return sessions


def find_adni() -> list[dict[str, str]]:
    """Returns hybrid ADNI candidate sessions (one dict per session).

    Jacob's tarballs are the main source. The ADNI3_fMRI frames are added only for
    sessions Jacob does not have. Their voxel data and geometry match Jacob's for shared scans.
    """
    sessions = []
    jacob_scan = {}  # sid -> Jacob's scan date (to prevent duplicates in ADNI3_fMRI)

    for subj_dir in sorted(ADNI_JACOB.iterdir()):
        sid = subj_dir.name
        if not (subj_dir.is_dir() and ADNI_SUBJECT_RE.match(sid)):
            continue
        tarball = subj_dir / "rest_1" / f"ADNI{sid}_all.tgz"
        if not tarball.exists():
            continue
        fmri_date = adni_fmri_date(sid)
        if fmri_date is None:
            continue
        ds = fmri_date.strftime("%Y-%m-%d")
        jacob_scan[sid] = ds
        sessions.append(
            {
                "id": sid,
                "cohort": "adni",
                "fmri_date": ds,
                "source_path": str(tarball),
                "source": "jacob",
            }
        )

    for sess_dir in sorted(ADNI_FMRI3.iterdir()):
        m = ADNI_FMRI3_SESSION_RE.match(sess_dir.name)
        if not (m and sess_dir.is_dir()):
            continue
        sid, ds = m.group(1), m.group(2)
        if jacob_scan.get(sid) == ds:
            continue  # Jacob's tarball already covers this scan
        tmp = sess_dir / "func" / "tmp"
        if not any(tmp.glob("ADNI_*_I*.nii")):
            continue  # raw was cleaned from this temp dir and cannot be used
        sessions.append(
            {
                "id": sid,
                "cohort": "adni",
                "fmri_date": ds,
                "source_path": str(tmp),
                "source": "adni3fmri",
            }
        )
    return sessions


def find_recon71(subject: str, cohort: str, fmri_date: str) -> str:
    """Returns the path to a completed recon-all 7.1 for the fMRI timepoint, else "".

    Checks each freesurfer* recon for the required version (build-stamp.txt),
    completion (recon-all.done), and the rnu.nii and raparc+aseg.nii that
    fMRI preproc needs.

    Args:
        subject: Subject ID.
        cohort: Cohort name ('bacs' or 'adni').
        fmri_date: fMRI session date as 'YYYY-MM-DD'.

    Returns:
        Path string of the qualifying recon dir, or "" if none.
    """
    subj_dir = squid_folder(subject, cohort)
    if not subj_dir.is_dir():
        return ""

    # Some subjects have a same-day 1.5T session. Prefer the 3T T1 to match the BOLD
    sessions = sorted(subj_dir.glob(f"MRI_{fmri_date}_*"), key=lambda p: "_3T" not in p.name)
    for sess in sessions:
        for fs in sess.glob("freesurfer*"):
            stamp = fs / "scripts" / "build-stamp.txt"
            done = fs / "scripts" / "recon-all.done"
            try:
                if not (stamp.exists() and done.exists()):
                    continue
                if REQUIRED_RECON_VERSION not in stamp.read_text(errors="ignore"):
                    continue
                if (fs / "rnu.nii").exists() and (fs / "raparc+aseg.nii").exists():
                    return str(fs)
            except OSError:
                # Unreadable recon dir (e.g., permissions) is treated as not available
                continue
    return ""


def select_and_filter(sessions: list[dict[str, str]]) -> pd.DataFrame:
    """Filters sessions and keeps, per subject, the earliest qualifying one.

    For every session the age, PET window, and recon-7.1 filters are applied. Among
    the sessions that pass for a subject, the earliest is kept. PET dates and DOB
    are looked up once per subject.

    Args:
        sessions: Session dicts from find_bacs and find_adni.

    Returns:
        One row per kept subject.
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
            if nearest is None or nearest > PET_MAX_DAYS:
                continue

            recon_path = find_recon71(subj_id, cohort, s["fmri_date"])
            if not recon_path:
                continue

            candidates.append(
                {
                    **s,
                    "age_at_fmri": round(age, 2) if age is not None else None,
                    "nearest_pet_days": nearest,
                    "recon_path": recon_path,
                }
            )

        if not candidates:
            continue
        best = min(candidates, key=lambda c: (0 if c.get("source") == "jacob" else 1, c["fmri_date"]))
        best["n_sessions"] = len(subj_sessions)
        kept.append(best)

    cols = [
        "id",
        "cohort",
        "fmri_date",
        "n_sessions",
        "source",
        "source_path",
        "age_at_fmri",
        "nearest_pet_days",
        "recon_path",
    ]
    return pd.DataFrame(kept)[cols].sort_values(["cohort", "id"]).reset_index(drop=True)


@cache
def _load_subject_fmri_dates() -> dict[tuple[str, str], datetime]:
    """Reads SUBJECTS_CSV and returns {(cohort, id): fmri_date}.

    The CSV is the subject list written by main(). Its fmri_date is
    each subject's earliest qualifying session. Cached after first load.
    """
    if not SUBJECTS_CSV.exists():
        logger.warning(f"Subject list not found: {SUBJECTS_CSV}. Run find_subjects_to_process.py first.")
        return {}
    df = pd.read_csv(SUBJECTS_CSV, usecols=["id", "cohort", "fmri_date"])
    lookup = {}
    for _, row in df.iterrows():
        lookup[(str(row["cohort"]), str(row["id"]))] = datetime.strptime(str(row["fmri_date"]), "%Y-%m-%d")
    return lookup


def get_fmri_date(subject: str, cohort: str) -> datetime | None:
    """Returns a subject's earliest qualifying fMRI date from the subject list.

    Args:
        subject: Subject ID.
        cohort: Cohort name ('bacs' or 'adni').

    Returns:
        The fMRI date selected by main(), or None if the subject is not listed.
    """
    return _load_subject_fmri_dates().get((cohort, subject))


def get_subjects_with_pet_sessions(
    cohort: str, threshold_days: int
) -> list[tuple[str, list[tuple[int, datetime, Path]]]]:
    """Returns subjects with at least one PET scan within threshold_days of fMRI.

    Args:
        cohort: Cohort name ('bacs' or 'adni').
        threshold_days: Maximum days between fMRI and matched PET scan.

    Returns:
        (subject_id, sessions) where sessions is a list of (session_number, pet_date, pet_path) tuples.
    """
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
            (pet_date, tracer) for pet_date, tracer in all_pet if abs((pet_date - fmri_date).days) <= threshold_days
        ]
        if not close:
            continue

        # Take the closest match as session 1
        baseline_date, tracer = min(close, key=lambda x: abs((x[0] - fmri_date).days))

        followups = sorted((pet_date, t) for pet_date, t in all_pet if t == tracer and pet_date > baseline_date)

        sessions = []
        for ses_num, (pet_date, pet_tracer) in enumerate([(baseline_date, tracer)] + followups, start=1):
            date_str = pet_date.strftime("%Y-%m-%d")
            pet_path = squid_folder(subject, cohort) / f"PET_{date_str}_{pet_tracer}" / "analysis" / "wsuvr_cereg.nii"
            sessions.append((ses_num, pet_date, pet_path))

        result.append((subject, sessions))

    print(f"Cohort '{cohort}': {len(result)} subjects with matched PET sessions.")
    return result


def main() -> None:
    """Finds the qualifying sessions of each cohort and writes the subject list."""
    setup_logging(run_log_path(__file__, "find_subjects_to_process", None), DEBUG)

    print("Scanning BACS arda...")
    bacs = find_bacs()
    print(f"  BACS qualifying sessions: {len(bacs)} ({len({s['id'] for s in bacs})} subjects)")

    print("Scanning ADNI (Jacob tarballs + ADNI3_fMRI fallback)...")
    adni = find_adni()
    print(f"  ADNI candidate sessions: {len(adni)} ({len({s['id'] for s in adni})} subjects)")

    print(
        f"\nFiltering (age >= {MIN_AGE_AT_FMRI}, PET within {PET_MAX_DAYS} "
        f"days, recon-all {REQUIRED_RECON_VERSION}) and selecting earliest "
        f"qualifying session per subject..."
    )
    df = select_and_filter(bacs + adni)

    n_bacs = (df.cohort == "bacs").sum()
    n_adni = (df.cohort == "adni").sum()
    print(f"  BACS subjects kept: {n_bacs}")
    print(f"  ADNI subjects kept: {n_adni}")

    SUBJECTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SUBJECTS_CSV, index=False)
    print(f"\nTotal subjects: {len(df)}")
    print(f"Saved to {SUBJECTS_CSV}")


if __name__ == "__main__":
    main()

"""Builds a list of subjects (BACS + ADNI) to (re)run fMRI preprocessing on.

Each subject contributes their earliest qualifying fMRI session (the session
that will actually be processed). A later session is used only when the earliest
does not pass the filters, which recovers subjects whose baseline fMRI has no PET
within the window but a follow-up does.

BACS  raw source: /home/jagust-readonly/arda/lblid/<subj>/MRI*_3T_<date>/
      qualifying scan = the 2.6 mm iso SAG baseline resting run
      (<subj>mb_bold_mb4_2p6mmiso_SAG[_pre][_rest1]_*.tgz; excludes SBRef and the
      post-drug / second runs _post and rest2), matching the lab's BACS_rsdata.py.
      Matches the hard-coded STC_multiband.m params (TR 1.067 s, 60 slices, 300
      vols). Raw comes from arda (squid SCANS has unpacked-.nii gaps); the FS 7.1
      recon used for filtering comes from squid (arda only has older FS runs).

ADNI  raw source (hybrid): primary = Jacob's tarballs
      (.../ADNI/<SID>/rest_1/ADNI<SID>_all.tgz). Fallback = the ADNI3_fMRI
      multiband set (<sess>/func/tmp), confirmed byte-identical in voxel data +
      geometry for shared scans, used only where Jacob lacks raw or a different
      session is needed to meet the PET window. The 'source' column records which
      was used. 

Inclusion filters (evaluated per session at the session's fMRI date):
  - age >= MIN_AGE_AT_FMRI at fMRI (subjects with no resolvable DOB pass)
  - at least one same-cohort FTP PET scan within PET_THRESHOLD_DAYS of fMRI
  - a completed recon-all REQUIRED_RECON_VERSION in squid for the timepoint

Output: data/subjects_to_preprocess.csv with one row per subject:
    id, cohort, fmri_date, n_sessions, source, source_path, age_at_fmri,
    nearest_pet_days, recon_path
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "pet_suvr"))
from find_paired_subjects import (  # noqa: E402
    MIN_AGE_AT_FMRI,
    PET_ROOT_DIRECTORIES,
    _load_dob_lookup,
    get_pet_dates,
    parse_fmri_date,
)

# Configure
BACS_ARDA = Path("/home/jagust-readonly/arda/lblid")
ADNI_JACOB = Path("/home/jagust/ziontzja/rsfmri_networks/ADNI_sample/data/ADNI")
ADNI_FMRI3 = Path("/home/jagust/ADNI3_fMRI/data")
ADNI_USEABLE_CSV = (
    Path(__file__).parent.parent / "data" / "ADNI3_rsfMRI_TR.607_02_28_2023_N352.csv"
)
OUTPUT = Path(__file__).parent.parent / "data" / "subjects_to_preprocess.csv"

PET_THRESHOLD_DAYS = 180

REQUIRED_RECON_VERSION = "7.1"

# BACS: subject dirs look like B00-001; skip the freesurfer_<N> recon dirs
BACS_SUBJECT_RE = re.compile(r"^B\d{2}-\d{3}$")
# BACS: 3T MRI session folders, e.g. MRI_3T_2015-04-20 or MRI2_3T_2016-08-01
BACS_SESSION_RE = re.compile(r"^MRI\d*_3T_(\d{4}-\d{2}-\d{2})$")
BACS_REST_RE = re.compile(
    r"mb_bold_mb4_2p6mmiso_SAG(_pre)?(_rest)?1?_\d+\.tgz$", re.IGNORECASE
)

# ADNI: subject dir name, e.g. 000_S_0001
ADNI_SUBJECT_RE = re.compile(r"^\d{3}_S_\d+$")
# ADNI3_fMRI session dir name, e.g. 000_S_0001_1900-01-01 -> (SID, date)
ADNI_FMRI3_SESSION_RE = re.compile(r"^(\d{3}_S_\d+)_(\d{4}-\d{2}-\d{2})$")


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


def find_adni(useable_sids: set | None = None) -> list:
    """Returns hybrid ADNI candidate sessions (one dict per session).

    Primary: Jacob's raw tarball per subject (rest_1/ADNI<SID>_all.tgz), date from
    the meanADNI Image Data ID via parse_fmri_date; tagged source 'jacob'.
    Fallback: ADNI3_fMRI sessions whose func/tmp still holds raw volumes, tagged
    source 'adni3fmri' -- added for every (subject, date) not already covered by
    Jacob's exact scan, so subjects/sessions Jacob lacks can still be selected.

    select_and_filter prefers the 'jacob' candidate when it passes the filters.
    If useable_sids is given, subjects are restricted to that set.
    """
    sessions = []
    jacob_scan = {}  # sid -> Jacob's scan date (to dedupe against ADNI3_fMRI)

    for subj_dir in sorted(ADNI_JACOB.iterdir()):
        sid = subj_dir.name
        if not (subj_dir.is_dir() and ADNI_SUBJECT_RE.match(sid)):
            continue
        if useable_sids is not None and sid not in useable_sids:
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
        if useable_sids is not None and sid not in useable_sids:
            continue
        if jacob_scan.get(sid) == ds:
            continue  # Jacob's authoritative tarball already covers this scan
        tmp = sess_dir / "func" / "tmp"
        if not any(tmp.glob("ADNI_*_I*.nii")):
            continue  # raw was cleaned from this temp dir; unusable
        sessions.append({
            "id": sid, "cohort": "adni", "fmri_date": ds,
            "source_path": str(tmp), "source": "adni3fmri",
        })
    return sessions


def find_recon71(subject: str, cohort: str, fmri_date: str) -> str:
    """Returns the path to a completed recon-all 7.1 for the fMRI timepoint, else "".

    Looks under the subject's squid directory for an MRI session dated to
    fmri_date and checks each freesurfer* recon for the required version
    (scripts/build-stamp.txt) and completion (scripts/recon-all.done).

    Args:
        subject: Subject ID (ADNI underscores are converted to dashes for squid).
        cohort: Cohort name ('bacs' or 'adni').
        fmri_date: fMRI session date as 'YYYY-MM-DD'.

    Returns:
        Path string of the qualifying recon dir, or "" if none.
    """
    squid_root = PET_ROOT_DIRECTORIES.get(cohort)
    if squid_root is None:
        return ""
    squid_subj = subject.replace("_", "-") if cohort == "adni" else subject
    subj_dir = squid_root / squid_subj
    if not subj_dir.is_dir():
        return ""

    for sess in subj_dir.glob(f"MRI_{fmri_date}_*"):
        for fs in sess.glob("freesurfer*"):
            stamp = fs / "scripts" / "build-stamp.txt"
            done  = fs / "scripts" / "recon-all.done"
            try:
                if not (stamp.exists() and done.exists()):
                    continue
                if REQUIRED_RECON_VERSION in stamp.read_text(errors="ignore"):
                    return str(fs)
            except OSError:
                # Unreadable recon dir (e.g. permissions) — treat as not available
                continue
    return ""


def select_and_filter(sessions: list) -> pd.DataFrame:
    """Filters sessions and keeps, per subject, the earliest qualifying one.

    For every session the age / PET-window / recon-7.1 filters are applied; among
    the sessions that pass for a subject, the earliest is kept. PET dates and DOB
    are looked up once per subject.

    Args:
        sessions: Session dicts from find_bacs / find_adni.

    Returns:
        pd.DataFrame with one row per kept subject.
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
        # Prefer the authoritative 'jacob' source when it qualifies, then earliest
        # qualifying session (a later one / fallback source is used only if the
        # preferred earlier ones failed the filters and were dropped above).
        best = min(candidates,
                   key=lambda c: (0 if c.get("source") == "jacob" else 1,
                                  c["fmri_date"]))
        best["n_sessions"] = len(subj_sessions)
        kept.append(best)

    cols = ["id", "cohort", "fmri_date", "n_sessions", "source", "source_path",
            "age_at_fmri", "nearest_pet_days", "recon_path"]
    return pd.DataFrame(kept)[cols].sort_values(["cohort", "id"]).reset_index(drop=True)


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

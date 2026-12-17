"""Computes annual SUVR change per ROI for every subject with two or more SUVR sessions in each cohort."""

import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ATLAS,
    COHORTS,
    COMPILED_DATASET,
    MIN_TIMEPOINTS,
    PET_MAX_DAYS,
    SESSION_LABEL,
    SUVR_CHANGE_DIR,
    SUVR_CHANGE_FILE,
    SUVR_DIR,
)
from shared.log_utils import run_log_path, setup_logging, summary_entry, summary_text

# Import functions from extract_suvr.py and find_subjects_to_process.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preproc_fmri"))
from extract_suvr import suvr_path
from find_subjects_to_process import get_subjects_with_pet_sessions

# Configure
TEST_SUBJECT: str | None = None  # Set to a subject ID to run on one test sub only or None
DEBUG = False  # Show debug messages

# Subjects per cohort to print detailed verification for basically just to see everything is working ok
N_DETAIL_CHECKS = 2

# Column index of a tau-spared (motor) and a tau-prone (temporal) ROI in the
# per-ROI order produced by extract_suvr.py. Used only for the detailed check
# fmt: off
CHECK_ROIS = {
    "desikan_killiany": {
        "motor (precentral)":         22,
        "temporal (inferiortemporal)": 7,
    },
}
# fmt: on

# Change of one subject: (subject, times, suvr_matrix, change, pet_dates, pet_paths)
Record = tuple[str, np.ndarray, np.ndarray, np.ndarray, list, list]

logger = logging.getLogger(__name__)


def change_path(output_dir: Path, subject: str, atlas: str) -> Path:
    """Returns the annual SUVR change CSV path for a subject.

    Args:
        output_dir: Root output directory.
        subject: Subject ID.
        atlas: Atlas name ('desikan_killiany').

    Returns:
        Path to the subject's SUVR change CSV.
    """
    return output_dir / SUVR_CHANGE_FILE.format(subject=subject, atlas=atlas)


def _load_diagnosis() -> dict[str, str]:
    """Returns {id: diagnosis} from the compiled dataset, or an empty dict if it does not exist yet."""
    if not COMPILED_DATASET.exists():
        logger.warning(f"Diagnosis labels not found: {COMPILED_DATASET}. Skipping the AD check.")
        return {}
    df = pd.read_csv(COMPILED_DATASET, usecols=["id", "diagnosis"])
    return dict(zip(df["id"].astype(str), df["diagnosis"]))


def _print_ad_check(cohort: str, atlas: str, ad_records: list[Record]) -> None:
    """Prints the detailed per-subject check for every AD subject.

    Args:
        cohort: Cohort name.
        atlas: Atlas name, passed through to the per-subject check.
        ad_records: List of (subject, times, suvr_matrix, change, pet_dates, pet_paths).
    """
    if not ad_records:
        return

    print(f"  === AD check ({cohort}): {len(ad_records)} subjects ===")
    for subject, times, suvr, change, pet_dates, pet_paths in ad_records:
        _print_change_check(subject, times, suvr, change, atlas, pet_dates, pet_paths)


def compute_annual_change(times: np.ndarray, suvr_matrix: np.ndarray) -> np.ndarray:
    """Fits a linear regression of SUVR ~ time per ROI and returns the slope.

    Args:
        times: 1D array of shape (n_sessions,) with time in years from the baseline (session 1) PET scan.
        suvr_matrix: 2D array of shape (n_sessions, n_rois).

    Returns:
        1D array of shape (n_rois,) with annual SUVR change per ROI.
    """
    coeffs = np.polyfit(times, suvr_matrix, deg=1)
    return coeffs[0]  # slopes (n_rois,)


def _print_change_check(
    subject: str,
    times: np.ndarray,
    suvr_matrix: np.ndarray,
    change: np.ndarray,
    atlas: str,
    pet_dates: list,
    pet_paths: list,
) -> None:
    """Prints a sanity check of the change computation for one subject.

    Args:
        subject: Subject ID.
        times: 1D array (n_sessions,) of years from baseline.
        suvr_matrix: 2D array (n_sessions, n_rois) of per-session SUVR.
        change: 1D array (n_rois,) of computed annual change (OLS slope).
        atlas: Atlas name, used to look up the reference ROI columns.
        pet_dates: Per-session PET scan dates, aligned to the rows of suvr_matrix.
        pet_paths: Per-session PET file paths, aligned to the rows of suvr_matrix.
    """
    print(f"  --- CHECK {subject} ---")
    print(f"    times (yr from baseline): {np.round(times, 2).tolist()}")
    print(f"    PET dates:                {[d.strftime('%Y-%m-%d') for d in pet_dates]}")
    print(f"    per-session mean SUVR:    {np.round(suvr_matrix.mean(axis=1), 3).tolist()}")
    for label, roi in CHECK_ROIS.get(atlas, {}).items():
        print(f"    {label} [col {roi}]: {np.round(suvr_matrix[:, roi], 3).tolist()} -> {change[roi]:+.4f}/yr")
    print(f"    ROIs negative: {100 * np.mean(change < 0):.0f}%  |  range [{change.min():+.4f}, {change.max():+.4f}]")
    print("    PET files:")
    for d, p in zip(pet_dates, pet_paths):
        print(f"      {d.strftime('%Y-%m-%d')}: {p}")


def compute_subject_change(subject: str, sessions: list[tuple], csv_paths: list[Path]) -> Record | None:
    """Computes the annual SUVR change per ROI of one subject from their session SUVR CSVs.

    Args:
        subject: Subject ID.
        sessions: (ses_num, pet_date, pet_path) of each PET session. Session 1 comes first.
        csv_paths: SUVR CSV of each session, in the same order as sessions.

    Returns:
        (subject, times, suvr_matrix, change, pet_dates, pet_paths), or None if fewer than MIN_TIMEPOINTS
        sessions have SUVR CSVs.
    """
    suvr_rows = []
    times_yr = []
    pet_dates = []
    pet_paths = []
    # The first session is the reference point. All times are measured from it
    baseline_date = sessions[0][1]

    for (ses_num, pet_date, pet_path), csv_path in zip(sessions, csv_paths, strict=True):
        if not csv_path.exists():
            logger.warning(f"{subject} {SESSION_LABEL.format(ses=ses_num)}: SUVR CSV not found: {csv_path}")
            continue
        suvr_rows.append(np.loadtxt(csv_path, delimiter=",").flatten())
        times_yr.append((pet_date - baseline_date).days / 365.25)
        pet_dates.append(pet_date)
        pet_paths.append(pet_path)

    if len(suvr_rows) < MIN_TIMEPOINTS:
        return None

    times_arr = np.array(times_yr)
    suvr_arr = np.array(suvr_rows)
    annual_change = compute_annual_change(times_arr, suvr_arr)
    return (subject, times_arr, suvr_arr, annual_change, pet_dates, pet_paths)


def process_cohort(cohort: str, atlas: str, diagnosis: dict[str, str]) -> tuple[int, list[str]]:
    """Computes and saves the annual SUVR change per ROI of every subject in a cohort.

    Requires at least MIN_TIMEPOINTS sessions with SUVR CSVs per subject. Saves one CSV per subject to
    SUVR_CHANGE_DIR and replaces any change file from an earlier run.

    Args:
        cohort: Cohort name ('adni' or 'bacs').
        atlas: Atlas name ('desikan_killiany').
        diagnosis: {id: diagnosis} used to pick the subjects for the AD check.

    Returns:
        Number of change files saved and the IDs of the subjects that failed.
    """
    all_sessions = get_subjects_with_pet_sessions(cohort, PET_MAX_DAYS)

    if TEST_SUBJECT is not None:
        all_sessions = [(s, sess) for s, sess in all_sessions if s == TEST_SUBJECT]

    eligible = [subj for subj, sess in all_sessions if len(sess) >= MIN_TIMEPOINTS]
    print(f"  {len(eligible)}/{len(all_sessions)} subjects have ≥{MIN_TIMEPOINTS} sessions.")

    # Pick random subjects to verify each run
    check_subjects = set(random.sample(eligible, min(N_DETAIL_CHECKS, len(eligible))))

    # AD sanity check: print the detailed check for each AD subject
    ad_records = []

    saved = 0
    failed = []
    for subject, sessions in all_sessions:
        out_path = change_path(SUVR_CHANGE_DIR, subject, atlas)

        try:
            csv_paths = [suvr_path(SUVR_DIR, subject, ses_num, atlas) for ses_num, _, _ in sessions]
            record = compute_subject_change(subject, sessions, csv_paths)
            if record is not None:
                np.savetxt(out_path, record[3].reshape(1, -1), delimiter=",")
        except (OSError, ValueError):
            logger.exception(f"{subject}: SUVR change failed")
            failed.append(subject)
            continue

        if record is None:
            print(f"  Skipping {subject}: fewer than {MIN_TIMEPOINTS} sessions with SUVR data on disk.")
            if out_path.exists():
                logger.warning(
                    f"{subject}: fewer than {MIN_TIMEPOINTS} sessions with SUVR data. "
                    f"Kept the old change file: {out_path}"
                )
            continue

        _subject, times_arr, suvr_arr, annual_change, pet_dates, pet_paths = record
        print(f"  {subject}: {len(times_arr)} sessions, span {times_arr[-1]:.1f} yr → saved.")
        saved += 1

        if diagnosis.get(subject) == "AD":
            ad_records.append(record)

        if subject in check_subjects:
            _print_change_check(subject, times_arr, suvr_arr, annual_change, atlas, pet_dates, pet_paths)

    _print_ad_check(cohort, atlas, ad_records)
    print(f"  Done! {saved} change files written.")
    return saved, failed


def main() -> None:
    """Computes SUVR change for every cohort and prints the summary of successful and failed subjects."""
    setup_logging(run_log_path(__file__, "compute_suvr_change", ATLAS, TEST_SUBJECT), DEBUG)
    SUVR_CHANGE_DIR.mkdir(parents=True, exist_ok=True)
    diagnosis = _load_diagnosis()

    entries: list[dict[str, Any]] = []
    for cohort in COHORTS:
        print("-------------------------")
        print(f"Computing change: {cohort} | {ATLAS}")
        print("-------------------------")

        saved, failed = process_cohort(cohort, ATLAS, diagnosis)
        entries.append(summary_entry(__file__, cohort, None, saved, failed))

    print(summary_text(entries, ATLAS))


if __name__ == "__main__":
    main()

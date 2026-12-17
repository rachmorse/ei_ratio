"""Estimates the Hurst exponent (H) of every ROI timeseries with bfn_mfin_ml in MATLAB for every subject in each cohort."""

import logging
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Import functions from extract_timeseries.py
from extract_timeseries import EXPECTED_ROIS, denoised_subjects, timeseries_path

from config import (
    ATLAS,
    COHORTS,
    FMRI_SESSION,
    HURST_DIR,
    HURST_FILE,
    MATLAB,
    REPO_ROOT,
    SESSION_LABEL,
    TIMESERIES_DIR,
)
from shared.log_utils import run_log_path, setup_logging, summary_entry, summary_text

# Configure
MULTI = True  # True enables parallel processing
N_JOBS = 20  # Number of parallel worker processes when MULTI is True
TEST_SUBJECT: str | None = None  # Set to a subject ID to run on one test sub only or None
DEBUG = False  # Show debug messages

# MATLAB toolboxes that bfn_mfin_ml needs
NONFRACTAL_PATH = REPO_ROOT / "software" / "nonfractal"
WMTSA_PATH = REPO_ROOT / "software" / "wmtsa-matlab-0.2.6" / "wmtsa"

# Result of one subject: (subject, status, message)
Result = tuple[str, str, str]
FAILED_STATUSES = ("missing", "failed")
LOG_LEVELS = {"missing": logging.WARNING, "failed": logging.ERROR}

logger = logging.getLogger(__name__)


def hurst_path(output_dir: Path, subject: str, atlas: str) -> Path:
    """Returns the H results CSV path for a subject.

    Args:
        output_dir: Root output directory.
        subject: Subject ID.
        atlas: Atlas name ('desikan_killiany').

    Returns:
        Path to the subject's H results CSV.
    """
    return output_dir / HURST_FILE.format(ses=FMRI_SESSION, subject=subject, atlas=atlas)


def count_rows(csv_file: Path) -> int:
    """Counts the lines of a CSV file.

    Args:
        csv_file: Path to the CSV.

    Returns:
        Number of lines.
    """
    with open(csv_file) as f:
        return sum(1 for _ in f)


def run_hurst_matlab(timeseries_file: Path, out_file: Path) -> subprocess.CompletedProcess:
    """Runs bfn_mfin_ml in MATLAB on a timeseries CSV and writes one H per column to out_file.

    MATLAB's output is captured and returned for the caller to log.

    Args:
        timeseries_file: CSV with one timeseries per column.
        out_file: CSV to write H to, one row per column of the timeseries.

    Returns:
        The finished MATLAB process with its exit code and output.
    """
    # bfn_mfin_ml returns H per timeseries
    matlab_cmd = (
        f"addpath(genpath('{NONFRACTAL_PATH}')); "
        f"addpath(genpath('{WMTSA_PATH}')); "
        f"X = readmatrix('{timeseries_file}'); "
        f"[H,~,~] = bfn_mfin_ml(X,'filter','Haar','lb',[-0.5,0],'ub',[1.5,10]); "
        f"writematrix(H', '{out_file}');"
    )
    cmd = [
        MATLAB,
        "-nodisplay",
        "-nosplash",
        "-batch", matlab_cmd,
    ]  # fmt: skip

    # In the output:
    # q = ROI #
    # signew3 = variance
    # fval = likelihood score for the fitted d (lower = better fit)
    # Rep. = number of iterations for the optimizer to converge on d
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def process_subject_hurst(subject: str, atlas: str, output_dir: Path) -> Result:
    """Processes a single subject. Estimates H per ROI and saves it.

    Runs in a worker process when MULTI is True. Errors are returned in the message for the main process to log.

    Args:
        subject: Subject ID.
        atlas: Atlas name ('desikan_killiany').
        output_dir: Directory where the H results are saved.

    Returns:
        (subject, status, message). Status is "ok", "missing", or "failed".
    """
    timeseries_file = timeseries_path(TIMESERIES_DIR, subject, atlas)
    out_file = hurst_path(output_dir, subject, atlas)

    print(f"--- Processing subject: {subject} ({atlas}) ---")

    if not timeseries_file.exists():
        return (subject, "missing", f"missing timeseries: {timeseries_file}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    result = run_hurst_matlab(timeseries_file, out_file)
    if result.returncode != 0:
        return (subject, "failed", f"bfn_mfin_ml failed (exit {result.returncode}):\n{result.stdout}{result.stderr}")
    if not out_file.exists():
        return (subject, "failed", f"bfn_mfin_ml wrote no output:\n{result.stdout}{result.stderr}")

    n_rows = count_rows(out_file)
    if n_rows != EXPECTED_ROIS[atlas]:
        return (subject, "failed", f"unexpected ROI count: got {n_rows}, expected {EXPECTED_ROIS[atlas]}")

    print(f"Processing completed for subject: {subject}")
    return (subject, "ok", str(out_file))


def get_subjects_to_process(output_dir: Path, cohort: str, atlas: str) -> list[tuple]:
    """Returns (subject, atlas, output_dir) tuples for subjects not yet processed.

    A subject is re-processed if their existing CSV has fewer rows than the ROI count.

    Args:
        output_dir: Root output directory.
        cohort: Cohort name ('bacs' or 'adni').
        atlas: Atlas name ('desikan_killiany').

    Returns:
        Args tuples ready to pass to process_subject_hurst.
    """
    subjects = denoised_subjects(cohort)

    if TEST_SUBJECT is not None:
        subjects = [s for s in subjects if s == TEST_SUBJECT]

    to_process = []
    skipped = 0

    for subject in subjects:
        output_path = hurst_path(output_dir, subject, atlas)

        if output_path.exists():
            n_rows = count_rows(output_path)
            if n_rows >= EXPECTED_ROIS[atlas]:
                skipped += 1
                continue
            logger.warning(
                f"{subject}: existing H is incomplete ({n_rows}/{EXPECTED_ROIS[atlas]} rows). Re-processing."
            )

        to_process.append((subject, atlas, output_dir))

    print(f"Number of subjects to process: {len(to_process)}")
    print(f"Number of subjects already done: {skipped}")
    return to_process


def process_cohort(cohort: str, atlas: str, output_dir: Path, multi: bool = False) -> list[Result]:
    """Estimates H for the subjects of a cohort that still need it.

    Args:
        cohort: Cohort name ('bacs' or 'adni').
        atlas: Atlas name ('desikan_killiany').
        output_dir: Root directory where per-subject CSVs are saved.
        multi: Enable parallel processing with multiprocessing if True.

    Returns:
        (subject, status, message) tuples for each attempted subject.
    """
    subjects = get_subjects_to_process(output_dir, cohort, atlas)

    if multi:
        with Pool(N_JOBS) as pool:
            results = pool.starmap(process_subject_hurst, subjects)
    else:
        results = [process_subject_hurst(*args) for args in subjects]

    # Log the errors returned by process_subject_hurst
    for subject, status, message in results:
        if status in LOG_LEVELS:
            logger.log(LOG_LEVELS[status], f"{subject}: {message}")

    print("Done!")
    return results


def main() -> None:
    """Estimates H for every cohort and prints the summary of successful and failed subjects."""
    setup_logging(run_log_path(__file__, "hurst_exponent", ATLAS, TEST_SUBJECT), DEBUG)

    entries: list[dict[str, Any]] = []
    for cohort in COHORTS:
        print("-------------------------")
        print(f"Processing {cohort} {SESSION_LABEL.format(ses=FMRI_SESSION)} {ATLAS}")
        print("-------------------------")

        results = process_cohort(cohort, ATLAS, HURST_DIR, MULTI)
        failed = [subject for subject, status, _msg in results if status in FAILED_STATUSES]
        n_successful = len(results) - len(failed)
        entries.append(summary_entry(__file__, cohort, SESSION_LABEL.format(ses=FMRI_SESSION), n_successful, failed))

    print(summary_text(entries, ATLAS))


if __name__ == "__main__":
    main()

"""Smooths the native 4D BOLD of every subject in each cohort with SPM."""

import gzip
import logging
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    COHORTS,
    COREG_PREFIX,
    FMRI_SESSION,
    MATLAB,
    PREPROC_BOLD,
    PREPROC_DIR,
    SESSION_LABEL,
    SMOOTHED_BOLD,
    SPM_PATH,
)
from shared.fmri_preproc import preproc_path
from shared.log_utils import run_log_path, setup_logging, summary_entry, summary_text

# Configure
FWHM = 8  # smoothing kernel FWHM in mm
TEST_SUBJECT: str | None = None  # Set to a subject ID to smooth one test subject only or None
MULTI = True
N_WORKERS = 1  # Run serially because subs are silently failing when done in parallel
DEBUG = False  # Show debug messages

# Result of one subject: (subject, status, message)
Result = tuple[str, str, str]
FAILED_STATUSES = ("missing", "failed")
LOG_LEVELS = {"missing": logging.WARNING, "failed": logging.ERROR}

logger = logging.getLogger(__name__)


def get_subjects(cohort: str) -> list[str]:
    """Return subjects with a preprocessed 4D file from the
    run_preproc.py output.

    Args:
        cohort: Cohort name (e.g., 'bacs').

    Returns:
        Subject IDs with a source 4D in this cohort.
    """
    pattern = PREPROC_BOLD.format(cohort=cohort, subject="*", coreg=COREG_PREFIX[cohort])
    subjects = sorted(f.parents[1].name for f in PREPROC_DIR.glob(pattern))
    if TEST_SUBJECT is not None:
        subjects = [s for s in subjects if s == TEST_SUBJECT]
    return subjects


def process_subject(subject: str, cohort: str) -> Result:
    """Smooth one subject's 4D to FWHM mm with SPM.

    The 4D is gzipped but SPM can't read .gz. It is unzipped to node-local
    $TMPDIR. SPM smooths there and only the recompressed result is written
    back to SMOOTHED_BOLD.

    Args:
        subject: Subject ID.
        cohort: Cohort name (e.g., 'adni').

    Returns:
        (subject, status, message). Status is "smoothed", "skipped", "missing", or "failed".
    """
    src = preproc_path(PREPROC_BOLD, cohort, subject)
    out_file = preproc_path(SMOOTHED_BOLD, cohort, subject)

    # Skip if already smoothed
    if out_file.exists() and out_file.stat().st_size > 0:
        print(f"  Skipping {subject} (already done)")
        return (subject, "skipped", str(out_file))

    if not src.exists():
        return (subject, "missing", f"source not found: {src}")

    print(f"  Processing {subject}...")
    fwhm = str(FWHM)
    with tempfile.TemporaryDirectory() as tmp:  # node-local scratch ($TMPDIR)
        local_src = Path(tmp) / src.name[:-3]  # strip '.gz' -> 4D_...nii
        local_out = local_src.parent / f"s{fwhm}{local_src.name}"  # SPM writes beside input
        with gzip.open(src, "rb") as fi, open(local_src, "wb") as fo:
            shutil.copyfileobj(fi, fo)  # unzip .gz -> local .nii

        matlab_cmd = (
            "addpath('" + str(SPM_PATH) + "'); "
            "spm('defaults','fmri'); spm_jobman('initcfg'); "
            "frames = cellstr(spm_select('expand','" + str(local_src) + "')); "
            "matlabbatch{1}.spm.spatial.smooth.data = frames; "
            "matlabbatch{1}.spm.spatial.smooth.fwhm = [" + fwhm + " " + fwhm + " " + fwhm + "]; "
            "matlabbatch{1}.spm.spatial.smooth.dtype = 0; "
            "matlabbatch{1}.spm.spatial.smooth.im = 0; "
            "matlabbatch{1}.spm.spatial.smooth.prefix = 's" + fwhm + "'; "
            "spm_jobman('run',matlabbatch);"
        )
        result = subprocess.run([MATLAB, "-nodisplay", "-nosplash", "-batch", matlab_cmd], check=False)

        if result.returncode != 0 or not local_out.exists():
            return (subject, "failed", "SPM smoothing failed (see the MATLAB output above)")
        with open(local_out, "rb") as fi, gzip.open(out_file, "wb") as fo:
            shutil.copyfileobj(fi, fo)  # recompress -> NFS .gz
    print(f"  Saved {out_file}")
    return (subject, "smoothed", str(out_file))


def main() -> None:
    """Smooths every cohort and prints the summary of successful and failed subjects."""
    setup_logging(run_log_path(__file__, "smooth_fmri", None, TEST_SUBJECT), DEBUG)

    entries: list[dict[str, Any]] = []
    for cohort in COHORTS:
        session = SESSION_LABEL.format(ses=FMRI_SESSION)
        print(f"\n=== Cohort: {cohort}, Session: {session} ===")

        subjects = get_subjects(cohort)
        print(f"Subjects found: {len(subjects)}")

        args = [(subject, cohort) for subject in subjects]

        if MULTI:
            with Pool(N_WORKERS) as pool:
                results = pool.starmap(process_subject, args)
        else:
            results = [process_subject(*arg) for arg in args]

        # Log the warnings and errors returned by process_subject
        for subject, status, message in results:
            if status in LOG_LEVELS:
                logger.log(LOG_LEVELS[status], f"{subject}: {message}")

        failed = [subject for subject, status, _msg in results if status in FAILED_STATUSES]
        n_smoothed = sum(status == "smoothed" for _subject, status, _msg in results)
        n_skipped = sum(status == "skipped" for _subject, status, _msg in results)
        print(f"Smoothed {n_smoothed} this run, skipped {n_skipped} (already done).")
        entries.append(summary_entry(__file__, cohort, session, n_smoothed + n_skipped, failed))

    print(summary_text(entries, None))


if __name__ == "__main__":
    main()

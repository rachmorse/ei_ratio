"""Extracts the atlas ROI timeseries from the CONN-denoised native BOLD of every subject in each cohort."""

import logging
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from nibabel.filebasedimages import ImageFileError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ATLAS,
    COHORTS,
    COREG_PREFIX,
    DENOISED_BOLD,
    FMRI_SESSION,
    PREPROC_DIR,
    SESSION_LABEL,
    TIMESERIES_DIR,
    TIMESERIES_FILE,
)
from shared.dk_atlas import DK_CORTICAL_LABELS, DK_SUBCORTICAL_LABELS
from shared.log_utils import run_log_path, setup_logging, summary_entry, summary_text
from shared.roi_extraction import keep_labels, load_matched_images, roi_values

# Configure
MULTI = True  # True enables parallel processing
N_JOBS = 20  # Number of parallel worker processes when MULTI is True
TEST_SUBJECT: str | None = None  # Set to a subject ID to run on one test sub only or None
DEBUG = False  # Show debug messages

# Per-subject native-space atlas masks resliced onto the BOLD
ATLAS_TEMPLATES = {
    "desikan_killiany": "{cohort}/{subject}/struct_1/reslicedtorest_{subject}_raparc+aseg.nii",  # Inside PREPROC_DIR
}

ATLAS_LABELS = {
    "desikan_killiany": set(DK_SUBCORTICAL_LABELS + DK_CORTICAL_LABELS),
}

EXPECTED_ROIS = {
    "desikan_killiany": 82,
}

# Fixed column order per atlas. Each column position always maps to the same parcel
ATLAS_LABEL_ORDER = {
    "desikan_killiany": DK_SUBCORTICAL_LABELS + DK_CORTICAL_LABELS,
}

# Result of one subject: (subject, status, message)
Result = tuple[str, str, str]
FAILED_STATUSES = ("missing", "failed")
LOG_LEVELS = {"warn": logging.WARNING, "missing": logging.WARNING, "failed": logging.ERROR}

logger = logging.getLogger(__name__)


def resolve_bold_path(subject: str, cohort: str) -> Path:
    """Builds the CONN-denoised native BOLD path for a subject.

    Args:
        subject: Subject ID.
        cohort: Cohort name ('bacs' or 'adni').

    Returns:
        Path to the subject's denoised 4D BOLD file.
    """
    return PREPROC_DIR / DENOISED_BOLD.format(cohort=cohort, subject=subject, coreg=COREG_PREFIX[cohort])


def resolve_bold_atlas_path(atlas: str, cohort: str, subject: str) -> Path:
    """Builds the path to a subject's native atlas resliced onto the BOLD.

    Args:
        atlas: Atlas name ('desikan_killiany').
        cohort: Cohort name ('bacs' or 'adni').
        subject: Subject ID.

    Returns:
        Path to the per-subject native atlas mask.
    """
    return PREPROC_DIR / ATLAS_TEMPLATES[atlas].format(cohort=cohort, subject=subject)


def timeseries_path(output_dir: Path, subject: str, atlas: str) -> Path:
    """Returns the timeseries CSV path for a subject.

    Args:
        output_dir: Root output directory.
        subject: Subject ID.
        atlas: Atlas name ('desikan_killiany').

    Returns:
        Path to the subject's timeseries CSV.
    """
    return output_dir / TIMESERIES_FILE.format(ses=FMRI_SESSION, subject=subject, atlas=atlas)


def denoised_subjects(cohort: str) -> list[str]:
    """Lists the subjects of a cohort with a denoised 4D BOLD file on disk.

    Unprocessed or excluded subjects have no denoised file and are left out.

    Args:
        cohort: Cohort name ('bacs' or 'adni').

    Returns:
        Subject IDs in sorted order.
    """
    pattern = DENOISED_BOLD.format(cohort=cohort, subject="*", coreg=COREG_PREFIX[cohort])
    subjects = sorted(f.parents[1].name for f in PREPROC_DIR.glob(pattern))
    print(f"{cohort}: {len(subjects)} denoised subject(s) found")
    return subjects


def extract_timeseries(
    atlas_file: str | Path,
    fmri_file: str | Path,
    labels_to_keep: set[int] | None = None,
    label_order: list[int] | None = None,
) -> np.ndarray:
    """Extracts timeseries data from a BOLD image using an atlas mask.

    Args:
        atlas_file: Path to the atlas file (mask).
        fmri_file: Path to the fMRI preprocessed BOLD image file.
        labels_to_keep: Optional set of atlas label integers to restrict extraction.
        label_order: Optional list of label integers giving a fixed column order.
            Parcels absent from the atlas are returned as NaN.

    Returns:
        2D array of shape (n_volumes, n_rois) with the mean BOLD signal per ROI.

    Raises:
        FileNotFoundError: If the BOLD or atlas file is not found.
        ValueError: If the spatial dimensions or affines do not match, or the atlas has labels not in label_order.
    """
    atlas_img, fmri_img = load_matched_images(atlas_file, fmri_file)

    # Optionally restrict atlas to a specific set of labels
    atlas_img = keep_labels(atlas_img, labels_to_keep)

    print("Extracting timeseries...")
    timeseries = roi_values(atlas_img, fmri_img, label_order)

    print("Timeseries extraction complete.")
    return timeseries


def process_subject_extract(subject: str, cohort: str, atlas: str, output_dir: Path) -> Result:
    """Processes a single subject. Extracts timeseries and saves it.

    Runs in a worker process when MULTI is True. Errors are returned in the message for the main process to log.

    Args:
        subject: Subject ID.
        cohort: Cohort name ('bacs' or 'adni').
        atlas: Atlas name ('desikan_killiany').
        output_dir: Directory where processed data is saved.

    Returns:
        (subject, status, message). Status is "ok", "warn", "missing", or "failed".
    """
    bold_path = resolve_bold_path(subject, cohort)
    atlas_file = resolve_bold_atlas_path(atlas, cohort, subject)

    print(f"--- Processing subject: {subject} ({cohort}, {atlas}) ---")

    if not atlas_file.exists():
        return (subject, "missing", f"missing {atlas} atlas: {atlas_file}")

    try:
        timeseries = extract_timeseries(
            atlas_file, bold_path, labels_to_keep=ATLAS_LABELS[atlas], label_order=ATLAS_LABEL_ORDER[atlas]
        )
    except (OSError, ValueError, ImageFileError) as e:
        return (subject, "failed", f"timeseries extraction failed: {e}\n{traceback.format_exc()}")

    # Check if there is no valid timeseries
    if timeseries.size == 0:
        return (subject, "failed", "no valid timeseries extracted")

    if atlas in EXPECTED_ROIS and timeseries.shape[1] != EXPECTED_ROIS[atlas]:
        return (
            subject,
            "failed",
            f"unexpected ROI count: got {timeseries.shape[1]}, expected {EXPECTED_ROIS[atlas]}",
        )

    # Flag parcels that resampled to zero voxels (saved as all-NaN columns)
    missing_cols = np.where(np.all(np.isnan(timeseries), axis=0))[0]
    status, message = "ok", str(output_dir)
    if missing_cols.size:
        missing_labels = [ATLAS_LABEL_ORDER[atlas][c] for c in missing_cols]
        status = "warn"
        message = f"{missing_cols.size} missing parcel(s), saved as NaN -> labels {missing_labels}"

    # Save the extracted timeseries
    output_path = timeseries_path(output_dir, subject, atlas)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving extracted timeseries to {output_path}")
    np.savetxt(output_path, timeseries, delimiter=",")

    print(f"Processing completed for subject: {subject}")
    return (subject, status, message)


def get_subjects_to_process(output_dir: Path, cohort: str, atlas: str) -> list[tuple]:
    """Returns (subject, cohort, atlas, output_dir) tuples for subjects not yet processed.

    A subject is re-processed if their existing CSV has the wrong ROI count or cannot be read.

    Args:
        output_dir: Root output directory.
        cohort: Cohort name ('bacs' or 'adni').
        atlas: Atlas name ('desikan_killiany').

    Returns:
        Args tuples ready to pass to process_subject_extract.
    """
    subjects = denoised_subjects(cohort)

    if TEST_SUBJECT is not None:
        subjects = [s for s in subjects if s == TEST_SUBJECT]

    to_process = []
    skipped = 0

    for subject in subjects:
        output_path = timeseries_path(output_dir, subject, atlas)

        if output_path.exists():
            try:
                existing = pd.read_csv(output_path, header=None, nrows=1)
                if atlas in EXPECTED_ROIS and existing.shape[1] != EXPECTED_ROIS[atlas]:
                    logger.warning(f"{subject}: existing timeseries has wrong ROI count. Re-processing.")
                    to_process.append((subject, cohort, atlas, output_dir))
                else:
                    skipped += 1
            except (OSError, ValueError) as e:
                logger.warning(f"{subject}: could not read existing timeseries: {e}. Re-processing.")
                to_process.append((subject, cohort, atlas, output_dir))
        else:
            to_process.append((subject, cohort, atlas, output_dir))

    print(f"Number of subjects to process: {len(to_process)}")
    print(f"Number of subjects already done: {skipped}")
    return to_process


def process_cohort(cohort: str, atlas: str, output_dir: Path, multi: bool = False) -> list[Result]:
    """Extracts the ROI timeseries for the subjects of a cohort that still need it.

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
            results = pool.starmap(process_subject_extract, subjects)
    else:
        results = [process_subject_extract(*args) for args in subjects]

    # Log the warnings and errors returned by process_subject_extract
    for subject, status, message in results:
        if status in LOG_LEVELS:
            logger.log(LOG_LEVELS[status], f"{subject}: {message}")

    print("Done!")
    return results


def main() -> None:
    """Extracts timeseries for every cohort and prints the summary of successful and failed subjects."""
    setup_logging(run_log_path(__file__, "extract_timeseries", ATLAS, TEST_SUBJECT), DEBUG)

    entries: list[dict[str, Any]] = []
    warnings: list[Result] = []
    for cohort in COHORTS:
        print("-------------------------")
        print(f"Processing {cohort} {SESSION_LABEL.format(ses=FMRI_SESSION)} {ATLAS}")
        print("-------------------------")

        results = process_cohort(cohort, ATLAS, TIMESERIES_DIR, MULTI)
        failed = [subject for subject, status, _msg in results if status in FAILED_STATUSES]
        n_successful = len(results) - len(failed)
        entries.append(summary_entry(__file__, cohort, SESSION_LABEL.format(ses=FMRI_SESSION), n_successful, failed))
        warnings.extend(r for r in results if r[1] == "warn")

    print(summary_text(entries, ATLAS))
    if warnings:
        print(f"{len(warnings)} subject(s) saved with missing parcel(s):")
        for subject, _status, message in warnings:
            print(f"  {subject}: {message}")


if __name__ == "__main__":
    main()

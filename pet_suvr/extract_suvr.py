"""Extracts mean SUVR per atlas ROI from the native PET of every matched session in each cohort."""

import logging
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.filebasedimages import ImageFileError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ATLAS, COHORTS, MATCH_THRESHOLD, SESSION_LABEL, SUVR_DIR, SUVR_FILE
from shared.dk_atlas import DK_CORTICAL_LABELS
from shared.log_utils import run_log_path, setup_logging, summary_entry, summary_text
from shared.roi_extraction import keep_labels, load_matched_images, roi_values

# Import function from find_subjects_to_process.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preproc_fmri"))
from find_subjects_to_process import get_subjects_with_pet_sessions

# Configure
MULTI = True  # True enables parallel processing
N_JOBS = 20  # Number of parallel worker processes when MULTI is True
TEST_SUBJECT: str | None = None  # Set to a subject ID to run on one test sub only or None
DEBUG = False  # Show debug messages

# Native SUVR image, alongside the MNI-warped wsuvr_cereg.nii
NATIVE_SUVR_NAME = "suvr_cereg.nii"

# Per-subject native-space atlas masks
DK_ATLAS_NAME = "raparc+aseg.nii"

ATLAS_LABELS = {
    "desikan_killiany": set(DK_CORTICAL_LABELS),
}

EXPECTED_ROIS = {
    "desikan_killiany": 68,
}

# Fixed column order per atlas. Each column position always maps to the same parcel
ATLAS_LABEL_ORDER = {
    "desikan_killiany": DK_CORTICAL_LABELS,
}

# Result of one session: (subject, ses_num, status, message)
Result = tuple[str, int, str, str]
FAILED_STATUSES = ("missing", "failed")
LOG_LEVELS = {"warn": logging.WARNING, "missing": logging.WARNING, "failed": logging.ERROR}

logger = logging.getLogger(__name__)


def resolve_atlas_path(atlas: str, cohort: str, subject: str, ses_num: int, pet_path: Path) -> Path:
    """Returns the native-space atlas path for a subject session.

    Args:
        atlas: Atlas name ('desikan_killiany').
        cohort: Cohort name ('bacs' or 'adni').
        subject: Subject ID.
        ses_num: Session number.
        pet_path: Path to suvr_cereg.nii, whose parent is the analysis folder.

    Returns:
        Path to the per-subject native atlas mask.
    """
    return pet_path.parent / DK_ATLAS_NAME


def suvr_path(output_dir: Path, subject: str, ses_num: int, atlas: str) -> Path:
    """Returns the SUVR CSV path for a subject session.

    Args:
        output_dir: Root output directory.
        subject: Subject ID.
        ses_num: Session number.
        atlas: Atlas name ('desikan_killiany').

    Returns:
        Path to the session's SUVR CSV.
    """
    return output_dir / SUVR_FILE.format(ses=ses_num, subject=subject, atlas=atlas)


def extract_suvr(
    atlas_file: str | Path,
    pet_file: str | Path,
    labels_to_keep: set[int] | None = None,
    label_order: list[int] | None = None,
) -> np.ndarray:
    """Extracts mean SUVR per atlas ROI from a 3D PET SUVR image.

    Args:
        atlas_file: Path to the atlas file (mask).
        pet_file: Path to the native SUVR NIfTI file.
        labels_to_keep: Optional set of atlas label integers to restrict extraction.
        label_order: Optional list of label integers giving a fixed column order.
            Parcels absent from the atlas are returned as NaN.

    Returns:
        1D array of shape (n_rois,) with mean SUVR per ROI.

    Raises:
        FileNotFoundError: If the PET or atlas file is not found.
        ValueError: If the spatial dimensions or affines do not match, or the atlas has labels not in label_order.
    """
    atlas_img, pet_img = load_matched_images(atlas_file, pet_file)

    # Optionally restrict atlas to a specific set of ROIs
    atlas_img = keep_labels(atlas_img, labels_to_keep)

    # Replace non-finite voxels (NaN/Inf from reference region normalization)
    # with zero before masking. Print to check that non-finite voxels are
    # outside the atlas parcels
    pet_data = pet_img.get_fdata()
    n_nonfinite = int(np.sum(~np.isfinite(pet_data)))
    if n_nonfinite > 0:
        atlas_data = atlas_img.get_fdata()
        n_nonfinite_in_parcel = int(np.sum((~np.isfinite(pet_data)) & (atlas_data > 0)))
        print(f"Non-finite voxels: {n_nonfinite} total, {n_nonfinite_in_parcel} inside atlas parcels")
        if n_nonfinite_in_parcel > 0:
            logger.warning(
                f"{pet_file}: {n_nonfinite_in_parcel} non-finite voxels inside atlas parcels. "
                "ROI means may be affected."
            )
        pet_data = np.where(np.isfinite(pet_data), pet_data, 0.0)
        pet_img = nib.Nifti1Image(pet_data, pet_img.affine, pet_img.header)

    print("Extracting SUVR...")
    suvr = roi_values(atlas_img, pet_img, label_order)

    print("SUVR extraction complete.")
    return suvr.squeeze()


def process_subject_session(
    subject: str, ses_num: int, pet_path: Path, atlas: str, cohort: str, output_dir: Path
) -> Result:
    """Processes a single subject session. Extracts SUVR per ROI and saves it.

    Runs in a worker process when MULTI is True. Errors are returned in the message for the main process to log.

    Args:
        subject: Subject ID.
        ses_num: Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_path: Session PET path used to locate the native suvr_cereg.nii.
        atlas: Atlas name ('desikan_killiany').
        cohort: Cohort name ('adni' or 'bacs').
        output_dir: Directory where processed data is saved.

    Returns:
        (subject, ses_num, status, message). Status is "ok", "warn", "missing", or "failed".
    """
    pet_file = pet_path.with_name(NATIVE_SUVR_NAME)
    atlas_file = resolve_atlas_path(atlas, cohort, subject, ses_num, pet_file)

    print(f"--- Processing subject: {subject} {SESSION_LABEL.format(ses=ses_num)} ---")

    if not atlas_file.exists():
        return (subject, ses_num, "missing", f"missing {atlas} atlas: {atlas_file}")

    try:
        suvr = extract_suvr(
            atlas_file, pet_file, labels_to_keep=ATLAS_LABELS[atlas], label_order=ATLAS_LABEL_ORDER[atlas]
        )
    except (OSError, ValueError, ImageFileError) as e:
        return (subject, ses_num, "failed", f"SUVR extraction failed: {e}\n{traceback.format_exc()}")

    # Check if there is no valid SUVR
    if suvr is None or suvr.size == 0:
        return (subject, ses_num, "failed", "no valid SUVR extracted")

    if atlas in EXPECTED_ROIS and suvr.shape[0] != EXPECTED_ROIS[atlas]:
        return (
            subject,
            ses_num,
            "failed",
            f"unexpected ROI count: got {suvr.shape[0]}, expected {EXPECTED_ROIS[atlas]}",
        )

    # Flag parcels missing from the native atlas (saved as NaN)
    missing_cols = np.where(np.isnan(suvr))[0]
    status, message = "ok", str(output_dir)
    if missing_cols.size:
        missing_labels = [ATLAS_LABEL_ORDER[atlas][c] for c in missing_cols]
        status = "warn"
        message = f"{missing_cols.size} missing parcel(s), saved as NaN -> labels {missing_labels}"

    # Save the extracted SUVR as a single-row CSV (1 x n_rois)
    output_path = suvr_path(output_dir, subject, ses_num, atlas)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving SUVR to {output_path}")
    np.savetxt(output_path, suvr.reshape(1, -1), delimiter=",")

    print(f"Processing completed for subject: {subject} {SESSION_LABEL.format(ses=ses_num)}")
    return (subject, ses_num, status, message)


def get_sessions_to_process(output_dir: Path, cohort: str, atlas: str) -> list[tuple]:
    """Returns (subject, ses_num, pet_path, atlas, cohort, output_dir) tuples not yet processed.

    Skips sessions where a valid output file with the expected ROI count already exists.

    Args:
        output_dir: Root output directory.
        cohort: Cohort name ('adni' or 'bacs').
        atlas: Atlas name ('desikan_killiany').

    Returns:
        Args tuples ready to pass to process_subject_session.
    """
    all_sessions = get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)

    if TEST_SUBJECT is not None:
        all_sessions = [(s, sess) for s, sess in all_sessions if s == TEST_SUBJECT]

    to_process = []
    skipped = 0

    for subject, sessions in all_sessions:
        for ses_num, _pet_date, pet_path in sessions:
            output_path = suvr_path(output_dir, subject, ses_num, atlas)
            session = f"{subject} {SESSION_LABEL.format(ses=ses_num)}"

            if output_path.exists():
                try:
                    existing = np.loadtxt(output_path, delimiter=",")
                    if atlas in EXPECTED_ROIS and existing.shape[-1] != EXPECTED_ROIS[atlas]:
                        logger.warning(f"{session}: existing SUVR has wrong ROI count. Re-processing.")
                        to_process.append((subject, ses_num, pet_path, atlas, cohort, output_dir))
                    else:
                        skipped += 1
                except (OSError, ValueError) as e:
                    logger.warning(f"{session}: could not read existing SUVR: {e}. Re-processing.")
                    to_process.append((subject, ses_num, pet_path, atlas, cohort, output_dir))
            else:
                to_process.append((subject, ses_num, pet_path, atlas, cohort, output_dir))

    print(f"Number of sessions to process: {len(to_process)}")
    print(f"Number of sessions already done: {skipped}")
    return to_process


def process_cohort(cohort: str, atlas: str, output_dir: Path, multi: bool = False) -> list[Result]:
    """Extracts SUVR ROI values for all matched PET sessions in a cohort.

    Session numbering: 1 = PET scan closest to fMRI (within MATCH_THRESHOLD days),
    2, 3, ... = subsequent same-tracer follow-up scans in chronological order.

    Args:
        cohort: Cohort name ('adni' or 'bacs').
        atlas: Atlas name ('desikan_killiany').
        output_dir: Root directory where per-session CSVs are saved.
        multi: Enable parallel processing with multiprocessing if True.

    Returns:
        (subject, ses_num, status, message) tuples for each attempted session.
    """
    sessions = get_sessions_to_process(output_dir, cohort, atlas)

    if multi:
        with Pool(N_JOBS) as pool:
            results = pool.starmap(process_subject_session, sessions)
    else:
        results = [process_subject_session(*args) for args in sessions]

    # Log the warnings and errors returned by process_subject_session
    for subject, ses_num, status, message in results:
        if status in LOG_LEVELS:
            logger.log(LOG_LEVELS[status], f"{subject} {SESSION_LABEL.format(ses=ses_num)}: {message}")

    print("Done!")
    return results


def cohort_summary(cohort: str, results: list[Result]) -> list[dict[str, Any]]:
    """Counts the successful and failed sessions of one cohort.

    Args:
        cohort: Cohort name ('adni' or 'bacs').
        results: Results from process_cohort.

    Returns:
        One summary_entry per session number.
    """
    entries = []
    for ses_num in sorted({r[1] for r in results}):
        ses_results = [r for r in results if r[1] == ses_num]
        failed = [subject for subject, _ses, status, _msg in ses_results if status in FAILED_STATUSES]
        n_successful = len(ses_results) - len(failed)
        entries.append(summary_entry(__file__, cohort, SESSION_LABEL.format(ses=ses_num), n_successful, failed))
    return entries


def main() -> None:
    """Extracts SUVR for every cohort and prints the summary of successful and failed sessions."""
    setup_logging(run_log_path(__file__, "extract_suvr", ATLAS, TEST_SUBJECT), DEBUG)

    entries: list[dict[str, Any]] = []
    warnings: list[Result] = []
    for cohort in COHORTS:
        print("-------------------------")
        print(f"Processing {cohort}")
        print("-------------------------")

        results = process_cohort(cohort, ATLAS, SUVR_DIR, MULTI)
        entries.extend(cohort_summary(cohort, results))
        warnings.extend(r for r in results if r[2] == "warn")

    print(summary_text(entries, ATLAS))
    if warnings:
        print(f"{len(warnings)} session(s) saved with missing parcel(s):")
        for subject, ses_num, _status, message in warnings:
            print(f"  {subject} {SESSION_LABEL.format(ses=ses_num)}: {message}")


if __name__ == "__main__":
    main()

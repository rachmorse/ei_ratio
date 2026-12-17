"""Builds the meta temporal and PFC ROIs and extracts their tau SUVR and meta temporal Hurst exponents.

Meta temporal regions (bilateral): entorhinal, amygdala, parahippocampal, inferior
temporal, middle temporal, and fusiform.
PFC regions (bilateral): 11 Desikan-Killiany parcels from Wang et al. (2025).
Run compile_dataset.py first. The ROI columns are appended to its dataset.

Set DROP_REGIONS to leave meta temporal regions out and build a variant of the ROI.
Set HEMI_SPLIT to estimate H per hemisphere and average the two.
"""

import logging
import os
import sys
import tempfile
import traceback
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.filebasedimages import ImageFileError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ATLAS,
    COHORTS,
    COMPILED_DATASET,
    DATA_DIR,
    FMRI_SESSION,
    HURST_DIR,
    HURST_FILE,
    PET_MAX_DAYS,
    REPO_ROOT,
    SESSION_LABEL,
    SUVR_CHANGE_DIR,
    SUVR_CHANGE_FILE,
    SUVR_DIR,
    SUVR_FILE,
    TIMESERIES_DIR,
    TIMESERIES_FILE,
)
from shared.dk_atlas import META_REGIONS, PFC_REGIONS
from shared.log_utils import run_log_path, setup_logging, summary_entry, summary_text

# Reuse the pipeline modules by adding their folders to the import path
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
sys.path.insert(0, str(REPO_ROOT / "pet_suvr"))
sys.path.insert(0, str(REPO_ROOT / "preproc_fmri"))
from compute_suvr_change import compute_subject_change
from extract_suvr import NATIVE_SUVR_NAME, extract_suvr, resolve_atlas_path
from extract_timeseries import denoised_subjects, extract_timeseries, resolve_bold_atlas_path, resolve_bold_path
from find_subjects_to_process import get_subjects_with_pet_sessions
from hurst_exponent import run_hurst_matlab

# Configure
MULTI = True  # True enables parallel processing
N_JOBS = 1  # Number of parallel worker processes when MULTI is True
TEST_SUBJECT: str | None = None  # Set to a subject ID to run on one test sub only or None
DEBUG = False  # Show debug messages

# Stage toggles to rerun the script in parts
RUN_TIMESERIES = True
RUN_HURST = True
RUN_SUVR = True
RUN_CHANGE = True
RUN_MERGE = True

# Each output mirrors the atlas layout (data/<atlas>/native_space/...) with the ROI name in place of the atlas
OUTPUTS = {
    "timeseries": (TIMESERIES_DIR, TIMESERIES_FILE),
    "hurst": (HURST_DIR, HURST_FILE),
    "suvr": (SUVR_DIR, SUVR_FILE),
    "change": (SUVR_CHANGE_DIR, SUVR_CHANGE_FILE),
}

# Regions to leave out. Empty builds the full ROI
DROP_REGIONS = []

# True estimates H separately for each hemisphere and averages the two. SUVR stays pooled bilaterally
HEMI_SPLIT = True

META_LABELS = {label for region, labels in META_REGIONS.items() if region not in DROP_REGIONS for label in labels}
PFC_LABELS = {label for labels in PFC_REGIONS.values() for label in labels}
# Left hemisphere labels used to split the mask when HEMI_SPLIT is on
LEFT_LABELS = {labels[0] for region, labels in META_REGIONS.items() if region not in DROP_REGIONS}
# The dropped regions go in the name to give each variant its own files and dataset columns
META_NAME = "_".join(["meta_temporal"] + [f"no_{r}" for r in DROP_REGIONS])
# The hemisphere split H gets its own name to keep all calculated H variants
HURST_NAME = f"{META_NAME}_hemi" if HEMI_SPLIT else META_NAME
META_MASK_VALUE = 1  # single label all constituent voxels collapse to
RIGHT_MASK_VALUE = 2  # right hemisphere label when HEMI_SPLIT is on. Left keeps META_MASK_VALUE

# ROIs whose SUVR and SUVR change are extracted
SUVR_ROIS = {META_NAME: META_LABELS, "pfc": PFC_LABELS}

# Extraction only builds SUVR_ROIS but the merge restores every ROI listed here to the compiled dataset
MERGE_NAMES = list(dict.fromkeys(["meta_temporal", *SUVR_ROIS]))

# Result of one subject or session: (item, status, message)
Result = tuple[str, str, str]
FAILED_STATUSES = ("missing", "failed")
LOG_LEVELS = {"missing": logging.WARNING, "failed": logging.ERROR}

logger = logging.getLogger(__name__)


def roi_file(kind: str, name: str, subject: str = "", ses: int = FMRI_SESSION) -> Path:
    """Fills the config.py file name pattern of one output kind for one ROI.

    Args:
        kind: Key of OUTPUTS.
        name: ROI name.
        subject: Subject ID. Empty gives the ROI's folder for that kind.
        ses: Session number. The change file name has none.

    Returns:
        The file or folder under DATA_DIR.
    """
    atlas_dir, pattern = OUTPUTS[kind]
    folder = DATA_DIR / name / atlas_dir.relative_to(DATA_DIR / ATLAS)
    return folder / pattern.format(subject=subject, ses=ses, atlas=name) if subject else folder


def build_roi_mask(atlas_path: Path, out_path: Path, labels: set[int], split_hemi: bool = False) -> int:
    """Collapses the given atlas labels into a single label mask.

    Every voxel whose atlas label is in labels is set to META_MASK_VALUE, and
    all other voxels are set to zero. With split_hemi the right hemisphere
    voxels are set to RIGHT_MASK_VALUE instead. This gives one label per hemisphere.

    Args:
        atlas_path: Path to the source DK / aparc+aseg atlas NIfTI.
        out_path: Path where the mask NIfTI is written.
        labels: Atlas labels merged into the ROI.
        split_hemi: Whether to label the two hemispheres separately.

    Returns:
        Number of voxels in the merged ROI (0 means no labels were found).
    """
    atlas_img = nib.load(str(atlas_path))
    atlas_data = atlas_img.get_fdata().astype(np.int32)
    # Flag every wanted label as 1 and everything else as 0 to make one merged ROI
    in_roi = np.isin(atlas_data, list(labels))
    mask = np.where(in_roi, META_MASK_VALUE, 0).astype(np.int32)
    if split_hemi:
        # Relabel the right hemisphere to get one masker column per hemisphere
        mask[in_roi & ~np.isin(atlas_data, list(LEFT_LABELS))] = RIGHT_MASK_VALUE
    # Keep the source affine and header to keep the mask aligned to the atlas
    mask_img = nib.Nifti1Image(mask, atlas_img.affine, atlas_img.header)
    nib.save(mask_img, str(out_path))
    return int((mask > 0).sum())


def _temp_mask_path() -> Path:
    """Creates a unique temporary NIfTI path for a per subject mask.

    Allows reuse of funcs from fMRI and PET pipelines.

    Returns:
        Path to an empty temporary .nii file the caller must remove.
    """
    fd, name = tempfile.mkstemp(suffix=".nii")
    os.close(fd)
    return Path(name)


def hurst_subjects(cohort: str) -> list[tuple[str, str]]:
    """Lists the subjects of a cohort with a denoised 4D BOLD file found on disk.

    Skips unprocessed or excluded subjects.

    Args:
        cohort: Cohort name ('bacs' or 'adni').

    Returns:
        (subject, cohort) pairs for the Hurst session.
    """
    subjects = denoised_subjects(cohort)
    if TEST_SUBJECT is not None:
        subjects = [s for s in subjects if s == TEST_SUBJECT]
    return [(subject, cohort) for subject in subjects]


def pet_subjects(cohort: str) -> list[tuple[str, str, list[tuple]]]:
    """Lists every subject of a cohort with matched PET sessions.

    Args:
        cohort: Cohort name ('bacs' or 'adni').

    Returns:
        (subject, cohort, sessions) tuples. Each session is a
        (ses_num, pet_date, pet_path) tuple.
    """
    subjects = [
        (subject, cohort, sessions) for subject, sessions in get_subjects_with_pet_sessions(cohort, PET_MAX_DAYS)
    ]
    if TEST_SUBJECT is not None:
        subjects = [s for s in subjects if s[0] == TEST_SUBJECT]
    return subjects


def suvr_sessions(cohort: str) -> list[tuple[str, str, int, Path]]:
    """Lists all matched PET sessions of a cohort.

    Args:
        cohort: Cohort name ('bacs' or 'adni').

    Returns:
        (subject, cohort, ses_num, pet_path) tuples. pet_path is the session PET
        path used to locate the native suvr image and the DK atlas beside it.
    """
    return [
        (subject, cohort, ses_num, pet_path)
        for subject, cohort, sessions in pet_subjects(cohort)
        for ses_num, _pet_date, pet_path in sessions
    ]


def process_meta_timeseries(subject: str, cohort: str) -> Result:
    """Extracts the meta ROI mean BOLD timeseries for one subject.

    Writes one column for the pooled ROI, or one column per hemisphere
    (left then right) when HEMI_SPLIT is on. Runs in a worker process when MULTI is True.

    Args:
        subject: Subject ID.
        cohort: Cohort name (e.g., 'adni', 'bacs').

    Returns:
        (subject, status, message). Status is "ok", "skipped", "missing", or "failed".
    """
    bold_path = resolve_bold_path(subject, cohort)
    atlas_path = resolve_bold_atlas_path(ATLAS, cohort, subject)

    out_path = roi_file("timeseries", HURST_NAME, subject)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        print(f"  Skipping {subject} timeseries (already done)")
        return (subject, "skipped", "")

    if not atlas_path.exists():
        return (subject, "missing", f"missing DK BOLD atlas: {atlas_path}")

    mask_path = _temp_mask_path()
    try:
        n_vox = build_roi_mask(atlas_path, mask_path, META_LABELS, split_hemi=HEMI_SPLIT)
        if n_vox == 0:
            return (subject, "failed", "meta ROI has 0 voxels in BOLD space")

        timeseries = extract_timeseries(str(mask_path), str(bold_path), labels_to_keep=None, label_order=None)
    except (OSError, ValueError, ImageFileError) as e:
        return (subject, "failed", f"meta timeseries extraction failed: {e}\n{traceback.format_exc()}")
    finally:
        mask_path.unlink(missing_ok=True)

    if timeseries.size == 0:
        return (subject, "failed", "no valid meta timeseries extracted")

    # Throw an error for missing column by hemisphere
    n_expected = 2 if HEMI_SPLIT else 1
    if timeseries.shape[1] != n_expected:
        return (subject, "failed", f"expected {n_expected} meta timeseries column(s), got {timeseries.shape[1]}")

    print(f"Saving meta timeseries to {out_path}")
    np.savetxt(out_path, timeseries, delimiter=",")
    return (subject, "ok", "")


def process_meta_hurst(subject: str, _cohort: str) -> Result:
    """Runs the MATLAB Hurst estimator on one subject's meta timeseries.

    Args:
        subject: Subject ID.
        _cohort: Cohort name. It is unused but keeps the signature matching
            the (subject, cohort) pairs from hurst_subjects().

    Returns:
        (subject, status, message). Status is "ok", "skipped", "missing", or "failed".
    """
    csv_file = roi_file("timeseries", HURST_NAME, subject)
    out_file = roi_file("hurst", HURST_NAME, subject)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not csv_file.exists():
        return (subject, "missing", f"no meta timeseries: {csv_file}")

    if out_file.exists():
        print(f"  Skipping {subject} Hurst (already done)")
        return (subject, "skipped", "")

    print(f"  Processing {subject} Hurst...")

    result = run_hurst_matlab(csv_file, out_file)
    if result.returncode != 0:
        return (subject, "failed", f"MATLAB exited with {result.returncode}:\n{result.stdout}{result.stderr}")
    return (subject, "ok", "")


def process_roi_suvr(name: str, subject: str, cohort: str, ses_num: int, pet_path: Path) -> Result:
    """Extracts one ROI's mean SUVR for one PET session.

    Args:
        name: ROI name, a key of SUVR_ROIS.
        subject: Subject ID.
        cohort: Cohort name (e.g., 'adni', 'bacs').
        ses_num: Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_path: Session PET path used to locate the native suvr_cereg.nii.

    Returns:
        (subject and session, status, message). Status is "ok", "skipped", "missing", or "failed".
    """
    item = f"{subject} {SESSION_LABEL.format(ses=ses_num)}"
    pet_file = pet_path.with_name(NATIVE_SUVR_NAME)
    atlas_path = resolve_atlas_path(ATLAS, cohort, subject, ses_num, pet_file)

    out_path = roi_file("suvr", name, subject, ses_num)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        print(f"  Skipping {item} {name} SUVR (already done)")
        return (item, "skipped", "")

    if not atlas_path.exists():
        return (item, "missing", f"missing DK PET atlas: {atlas_path}")

    mask_path = _temp_mask_path()
    try:
        n_vox = build_roi_mask(atlas_path, mask_path, SUVR_ROIS[name])
        if n_vox == 0:
            return (item, "failed", f"{name} ROI has 0 voxels in PET space")

        suvr = extract_suvr(str(mask_path), str(pet_file), labels_to_keep=None, label_order=None)
    except (OSError, ValueError, ImageFileError) as e:
        return (item, "failed", f"{name} SUVR extraction failed: {e}\n{traceback.format_exc()}")
    finally:
        mask_path.unlink(missing_ok=True)

    print(f"Saving {name} SUVR to {out_path}")
    # Force the value into a single row to give every session file the same shape
    np.savetxt(out_path, np.atleast_1d(suvr).reshape(1, -1), delimiter=",")
    return (item, "ok", "")


def compute_roi_change(name: str, subject: str, _cohort: str, sessions: list[tuple]) -> Result:
    """Fits one subject's annual SUVR change across PET sessions for one ROI.

    Requires at least MIN_TIMEPOINTS PET sessions with a saved SUVR file.
    Writes one value to the ROI's change folder. Reuses the per-subject change
    fit from compute_suvr_change.py.

    Args:
        name: ROI name, a key of SUVR_ROIS.
        subject: Subject ID.
        _cohort: Cohort name. It is unused but keeps the signature matching
            the tuples from pet_subjects().
        sessions: The subject's (ses_num, pet_date, pet_path) PET sessions.

    Returns:
        (subject, status, message). Status is "ok" or "skipped".
    """
    out_path = roi_file("change", name, subject)
    if out_path.exists():
        return (subject, "skipped", "")

    csv_paths = [roi_file("suvr", name, subject, ses_num) for ses_num, _, _ in sessions]
    record = compute_subject_change(subject, sessions, csv_paths)
    if record is None:
        return (subject, "skipped", "")

    _subject, times, _suvr, annual_change, _pet_dates, _pet_paths = record
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path, annual_change.reshape(1, -1), delimiter=",")
    print(f"  {subject}: {len(times)} sessions -> saved {name} change.")
    return (subject, "ok", "")


def _load_mean_value(path: Path) -> float:
    """Reads a CSV and returns the mean of its values.

    Single value files return that value. The two value hemisphere
    split Hurst files return the average of the left and right H.

    Args:
        path: Path to a one or two value CSV.

    Returns:
        The mean value, or NaN if the file is missing or unreadable.
    """
    if not path.exists():
        return np.nan
    try:
        return float(np.loadtxt(path, delimiter=",").mean())
    except (OSError, ValueError) as e:
        logger.warning(f"could not read {path.name}: {e}. Using NaN.")
        return np.nan


def _row_value(row: pd.Series, kind: str, name: str) -> float:
    """Looks up the saved value for one dataset row.

    Args:
        row: Dataset row holding id and timepoint.
        kind: Key of OUTPUTS.
        name: ROI name.

    Returns:
        The mean value in the file, or NaN if it is missing.
    """
    return _load_mean_value(roi_file(kind, name, row["id"], int(row["timepoint"])))


def merge_into_dataset() -> None:
    """Appends each ROI's H, SUVR, and SUVR change columns to the compiled dataset.

    Alignment mirrors compile_dataset.py. Hurst and SUVR are matched per subject
    per session (id and timepoint). SUVR change is one value per subject
    repeated across that subject's rows. ROIs with a hemisphere split run also
    get a hurst_<name>_hemi column holding the left and right H average. ROIs
    with no Hurst run get no H column.
    """
    if not COMPILED_DATASET.exists():
        logger.error(f"Dataset not found: {COMPILED_DATASET}. Run compile_dataset.py first.")
        return

    df = pd.read_csv(COMPILED_DATASET)

    for name in MERGE_NAMES:
        # Each column is filled row by row from the saved file for that id and timepoint
        sources = {}
        if roi_file("hurst", name).exists():
            sources[f"hurst_{name}"] = ("hurst", name)
        sources[f"suvr_{name}"] = ("suvr", name)
        sources[f"suvr_change_{name}"] = ("change", name)
        # Only ROIs split by hemisphere get this average column
        if roi_file("hurst", f"{name}_hemi").exists():
            sources[f"hurst_{name}_hemi"] = ("hurst", f"{name}_hemi")

        # Build the ROI columns together and add them in one step. Repeated single
        # column inserts would fragment the wide dataset
        roi_cols = pd.DataFrame({col: df.apply(_row_value, axis=1, args=source) for col, source in sources.items()})
        # Drop any earlier ROI columns first. A rerun then replaces them rather than duplicating them
        df = df.drop(columns=roi_cols.columns, errors="ignore")
        df = pd.concat([df, roi_cols], axis=1)

        populated = ", ".join(f"{roi_cols[c].notna().sum()} {c}" for c in roi_cols.columns)
        print(f"  {name}: {populated} values populated.")

    df.to_csv(COMPILED_DATASET, index=False)
    print(f"  Merged {len(MERGE_NAMES)} ROI(s) into {COMPILED_DATASET.name}.")


def _print_header(title: str) -> None:
    """Prints a stage header to the log.

    Args:
        title: Text shown between the header lines.
    """
    print("-------------------------")
    print(title)
    print("-------------------------")


def _run_stage(stage: str, cohort: str, func: Callable[..., Result], args_list: list[tuple]) -> dict[str, Any]:
    """Runs one stage for one cohort in parallel when MULTI is on and logs the warnings and errors.

    Args:
        stage: Stage label for the log header and the summary.
        cohort: Cohort name ('bacs' or 'adni').
        func: Worker run on each args tuple.
        args_list: Args tuples to map over.

    Returns:
        The stage's summary entry. Skipped items count as neither successful nor failed.
    """
    _print_header(f"{cohort} {stage}: {len(args_list)} to process")

    if MULTI:
        with Pool(N_JOBS) as pool:
            results = pool.starmap(func, args_list)
    else:
        results = [func(*a) for a in args_list]

    for item, status, message in results:
        if status in LOG_LEVELS:
            logger.log(LOG_LEVELS[status], f"{item}: {message}")

    failed = [item for item, status, _msg in results if status in FAILED_STATUSES]
    n_successful = sum(status == "ok" for _item, status, _msg in results)
    return summary_entry(__file__, cohort, stage, n_successful, failed)


def main() -> None:
    """Runs the enabled composite ROI stages in order and prints the summary of successful and failed subjects."""
    setup_logging(run_log_path(__file__, "composite_rois", ATLAS, TEST_SUBJECT), DEBUG)

    entries: list[dict[str, Any]] = []
    for cohort in COHORTS:
        if RUN_TIMESERIES:
            entries.append(
                _run_stage(f"{HURST_NAME} timeseries", cohort, process_meta_timeseries, hurst_subjects(cohort))
            )

        if RUN_HURST:
            # MATLAB starts once per subject. The worker checks the inputs and skips finished subjects
            entries.append(_run_stage(f"{HURST_NAME} Hurst", cohort, process_meta_hurst, hurst_subjects(cohort)))

        if RUN_SUVR:
            for name in SUVR_ROIS:
                args = [(name, *session) for session in suvr_sessions(cohort)]
                entries.append(_run_stage(f"{name} SUVR", cohort, process_roi_suvr, args))

        if RUN_CHANGE:
            for name in SUVR_ROIS:
                args = [(name, *subject) for subject in pet_subjects(cohort)]
                entries.append(_run_stage(f"{name} SUVR change", cohort, compute_roi_change, args))

    if RUN_MERGE:
        _print_header("Merge into dataset")
        merge_into_dataset()

    print(summary_text(entries, ATLAS))


if __name__ == "__main__":
    main()

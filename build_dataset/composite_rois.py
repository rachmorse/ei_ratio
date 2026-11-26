"""Builds the meta temporal and PFC ROIs and extracts their tau SUVR and meta temporal Hurst exponents.

Meta temporal regions (bilateral): entorhinal, amygdala, parahippocampal, inferior
temporal, middle temporal, and fusiform.
PFC regions (bilateral): 11 Desikan-Killiany parcels from Wang et al. (2025).
Run compile_dataset.py first so the ROI columns can be appended to it.

Set DROP_REGIONS to leave meta temporal regions out and build a variant of the ROI.
Set HEMI_SPLIT to estimate H per hemisphere and average the two.
"""

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.filebasedimages import ImageFileError

# Configure
COHORTS: list[Literal["adni", "bacs"]] = ["adni", "bacs"]
SESSION_HURST = "1"  # fMRI session used for Hurst (baseline only)
MATCH_THRESHOLD = 180  # days: must match extract_suvr.py / compile_dataset.py
MULTI = True  # True enables parallel processing
N_WORKERS = 1
TEST_SUBJECT = None  # Set to a subject id string to run just that one subject or None

# Stage toggles so the script can be re run in parts
RUN_TIMESERIES = True
RUN_HURST = True
RUN_SUVR = True
RUN_CHANGE = True
RUN_MERGE = True

# Repo layout
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATASET = DATA_DIR / "compiled_dataset.csv"

# Output tree - mirrors the per atlas layout (data/<atlas>/native_space/...)
# Paths are relative to DATA_DIR and filled with the ROI name, subject id, and session
HURST_FOLDER = "{name}/native_space/hurst_exponent"
TIMESERIES_PATH = "{name}/native_space/timeseries/ses-0{ses}/{id}_ses-0{ses}_{name}_timeseries.csv"
HURST_PATH = HURST_FOLDER + "/{id}_ses-0{ses}_{name}_hurst_results.csv"
SUVR_PATH = "{name}/native_space/suvr/ses-0{ses}/{id}_ses-0{ses}_{name}_suvr.csv"
CHANGE_PATH = "{name}/native_space/suvr/change/{id}_{name}_suvr_change.csv"

# Reuse the pipeline modules by adding their folders to the import path
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
sys.path.insert(0, str(REPO_ROOT / "pet_suvr"))
sys.path.insert(0, str(REPO_ROOT / "preproc_fmri"))

from compute_suvr_change import _compute_annual_change
from extract_suvr import NATIVE_SUVR_NAME, extract_suvr, resolve_atlas_path
from extract_timeseries import ATLAS_TEMPLATES, COREG, PREPROC, extract_timeseries, resolve_bold_path
from find_subjects_to_process import get_subjects_with_pet_sessions
from hurst_exponent import NONFRACTAL_PATH, WMTSA_PATH

# Meta temporal ROI: (left, right) DK / aparc+aseg labels merged into one region
META_REGIONS = {
    "entorhinal": (1006, 2006),
    "amygdala": (18, 54),
    "parahippocampal": (1016, 2016),
    "inferior_temporal": (1009, 2009),
    "middle_temporal": (1015, 2015),
    "fusiform": (1007, 2007),
}

# PFC ROI from Wang et al. (2025) doi:10.1037/pag0000895
PFC_REGIONS = {
    "caudal_anterior_cingulate": (1002, 2002),
    "rostral_anterior_cingulate": (1026, 2026),
    "caudal_middle_frontal": (1003, 2003),
    "rostral_middle_frontal": (1027, 2027),
    "lateral_orbitofrontal": (1012, 2012),
    "medial_orbitofrontal": (1014, 2014),
    "pars_opercularis": (1018, 2018),
    "pars_orbitalis": (1019, 2019),
    "pars_triangularis": (1020, 2020),
    "superior_frontal": (1028, 2028),
    "frontal_pole": (1032, 2032),
}

# Regions to leave out. Empty builds the full ROI
DROP_REGIONS = []

# True estimates H separately for each hemisphere and averages the two. SUVR stays pooled bilaterally
HEMI_SPLIT = True

META_LABELS = {label for region, labels in META_REGIONS.items() if region not in DROP_REGIONS for label in labels}
PFC_LABELS = {label for labels in PFC_REGIONS.values() for label in labels}
# Left hemisphere labels used to split the mask when HEMI_SPLIT is on
LEFT_LABELS = {labels[0] for region, labels in META_REGIONS.items() if region not in DROP_REGIONS}
# The dropped regions go in the name so each variant gets its own files and dataset columns
META_NAME = "_".join(["meta_temporal"] + [f"no_{r}" for r in DROP_REGIONS])
# The hemisphere split H gets its own name to keep all calculated H variants
HURST_NAME = f"{META_NAME}_hemi" if HEMI_SPLIT else META_NAME
META_MASK_VALUE = 1  # single label all constituent voxels collapse to
RIGHT_MASK_VALUE = 2  # right hemisphere label when HEMI_SPLIT is on. Left keeps META_MASK_VALUE

# ROIs whose SUVR and SUVR change are extracted
SUVR_ROIS = {META_NAME: META_LABELS, "pfc": PFC_LABELS}

# Extraction only builds SUVR_ROIS but the merge restores every ROI listed here to the compiled dataset
MERGE_NAMES = list(
    dict.fromkeys(
        ["meta_temporal", "meta_temporal_no_inferior_temporal", "meta_temporal_no_middle_temporal", *SUVR_ROIS]
    )
)

# DK atlas in BOLD space. The preproc pipeline reslices it onto the denoised 4D BOLD
DK_BOLD_ATLAS = ATLAS_TEMPLATES["desikan_killiany"]


def roi_file(template: str, name: str, subject: str = "", ses: int | str = "") -> Path:
    """Fills one of the output path templates.

    Args:
        template: One of the *_PATH or *_FOLDER templates.
        name: ROI name.
        subject: Subject ID.
        ses: Session number.

    Returns:
        The file or folder under DATA_DIR.
    """
    return DATA_DIR / template.format(name=name, id=subject, ses=ses)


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
        # Relabel the right hemisphere so the masker returns one column per hemisphere
        mask[in_roi & ~np.isin(atlas_data, list(LEFT_LABELS))] = RIGHT_MASK_VALUE
    # Keep the source affine and header so the mask stays aligned to the atlas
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


def hurst_subjects() -> list[tuple[str, str]]:
    """Lists subjects with a denoised 4D BOLD file found on disk.

    Skips unprocessed or excluded subjects.

    Returns:
        (subject, cohort) pairs for the Hurst session.
    """
    pairs = []
    for cohort in COHORTS:
        cohort_dir = Path(PREPROC) / cohort
        prefix = f"ds84D_{COREG[cohort]}"
        subjects = sorted(f.parents[1].name for f in cohort_dir.glob(f"*/rest_1/{prefix}*.nii.gz"))
        print(f"{cohort}: {len(subjects)} denoised subject(s) found")
        pairs += [(subject, cohort) for subject in subjects]
    if TEST_SUBJECT:
        pairs = [p for p in pairs if p[0] == TEST_SUBJECT]
    return pairs


def pet_subjects() -> list[tuple[str, str, list[tuple]]]:
    """Lists every subject with matched PET sessions across cohorts.

    Returns:
        (subject, cohort, sessions) tuples. Each session is a
        (ses_num, pet_date, pet_path) tuple.
    """
    subjects = [
        (subject, cohort, sessions)
        for cohort in COHORTS
        for subject, sessions in get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)
    ]
    if TEST_SUBJECT:
        subjects = [s for s in subjects if s[0] == TEST_SUBJECT]
    return subjects


def suvr_sessions() -> list[tuple[str, str, int, Path]]:
    """Lists all matched PET sessions across cohorts.

    Returns:
        (subject, cohort, ses_num, pet_path) tuples. pet_path is the session PET
        path used to locate the native suvr image and the DK atlas beside it.
    """
    return [
        (subject, cohort, ses_num, pet_path)
        for subject, cohort, sessions in pet_subjects()
        for ses_num, _pet_date, pet_path in sessions
    ]


def process_meta_timeseries(subject: str, cohort: str) -> str | None:
    """Extracts the meta ROI mean BOLD timeseries for one subject.

    Writes one column for the pooled ROI, or one column per hemisphere
    (left then right) when HEMI_SPLIT is on.

    Args:
        subject: Subject ID.
        cohort: Cohort name (e.g., 'adni', 'bacs').

    Returns:
        A warning or error line if anything was off, else None.
    """
    bold_path = resolve_bold_path(subject, cohort)
    atlas_path = Path(DK_BOLD_ATLAS.format(cohort=cohort, subject=subject))

    out_path = roi_file(TIMESERIES_PATH, HURST_NAME, subject, SESSION_HURST)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        print(f"  Skipping {subject} timeseries (already done)")
        return None

    if not atlas_path.exists():
        msg = f"[skip] {subject} ({cohort}): missing DK BOLD atlas {atlas_path}"
        print(msg)
        return msg

    mask_path = _temp_mask_path()
    try:
        n_vox = build_roi_mask(atlas_path, mask_path, META_LABELS, split_hemi=HEMI_SPLIT)
        if n_vox == 0:
            msg = f"[warn] {subject} ({cohort}): meta ROI has 0 voxels in BOLD space"
            print(msg)
            return msg

        timeseries = extract_timeseries(str(mask_path), str(bold_path), labels_to_keep=None, label_order=None)
    finally:
        mask_path.unlink(missing_ok=True)

    if timeseries is None or timeseries.size == 0:
        msg = f"[error] {subject} ({cohort}): no valid meta timeseries extracted"
        print(msg)
        return msg

    # Throw an error for missing column by hemisphere
    n_expected = 2 if HEMI_SPLIT else 1
    if timeseries.shape[1] != n_expected:
        msg = (
            f"[error] {subject} ({cohort}): expected {n_expected} meta timeseries column(s), got {timeseries.shape[1]}"
        )
        print(msg)
        return msg

    print(f"Saving meta timeseries to {out_path}")
    np.savetxt(out_path, timeseries, delimiter=",")
    return None


def process_meta_hurst(subject: str, _cohort: str) -> None:
    """Runs the MATLAB Hurst estimator on one subject's meta timeseries.

    Args:
        subject: Subject ID.
        _cohort: Cohort name. It is unused but kept so the signature matches
            the (subject, cohort) pairs from hurst_subjects().
    """
    csv_file = roi_file(TIMESERIES_PATH, HURST_NAME, subject, SESSION_HURST)
    out_file = roi_file(HURST_PATH, HURST_NAME, subject, SESSION_HURST)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not csv_file.exists():
        print(f"  Skipping {subject} Hurst (no timeseries)")
        return

    if out_file.exists():
        print(f"  Skipping {subject} Hurst (already done)")
        return

    print(f"  Processing {subject} Hurst...")

    # bfn_mfin_ml returns H per timeseries
    matlab_cmd = (
        f"addpath(genpath('{NONFRACTAL_PATH}')); "
        f"addpath(genpath('{WMTSA_PATH}')); "
        f"X = readmatrix('{csv_file}'); "
        f"[H,~,~] = bfn_mfin_ml(X,'filter','Haar','lb',[-0.5,0],'ub',[1.5,10]); "
        f"writematrix(H', '{out_file}');"
    )
    cmd = [
        "matlab",
        "-nodisplay",
        "-nosplash",
        "-batch", matlab_cmd,
    ]  # fmt: skip
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"  ERROR for {subject} (see output above)")


def process_roi_suvr(name: str, subject: str, cohort: str, ses_num: int, pet_path: Path) -> str | None:
    """Extracts one ROI's mean SUVR for one PET session.

    Args:
        name: ROI name, a key of SUVR_ROIS.
        subject: Subject ID.
        cohort: Cohort name (e.g., 'adni', 'bacs').
        ses_num: Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_path: Session PET path used to locate the native suvr_cereg.nii.

    Returns:
        A warning or error line if anything was off, else None.
    """
    pet_file = pet_path.with_name(NATIVE_SUVR_NAME)
    atlas_path = resolve_atlas_path("desikan_killiany", cohort, subject, ses_num, pet_file)

    out_path = roi_file(SUVR_PATH, name, subject, ses_num)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        print(f"  Skipping {subject} ses-0{ses_num} {name} SUVR (already done)")
        return None

    if not atlas_path.exists():
        msg = f"[skip] {subject} ses-0{ses_num} ({cohort}): missing DK PET atlas {atlas_path}"
        print(msg)
        return msg

    mask_path = _temp_mask_path()
    try:
        n_vox = build_roi_mask(atlas_path, mask_path, SUVR_ROIS[name])
        if n_vox == 0:
            msg = f"[warn] {subject} ses-0{ses_num} ({cohort}): {name} ROI has 0 voxels in PET space"
            print(msg)
            return msg

        suvr = extract_suvr(str(mask_path), str(pet_file), labels_to_keep=None, label_order=None)
    except (OSError, ValueError, ImageFileError) as e:
        msg = f"[error] {subject} ses-0{ses_num} ({cohort}): {e!s}"
        print(msg)
        return msg
    finally:
        mask_path.unlink(missing_ok=True)

    print(f"Saving {name} SUVR to {out_path}")
    # Force the value into a single row so every session file has the same shape
    np.savetxt(out_path, np.atleast_1d(suvr).reshape(1, -1), delimiter=",")
    return None


def compute_roi_change(name: str, subject: str, _cohort: str, sessions: list[tuple]) -> None:
    """Fits one subject's annual SUVR change across PET sessions for one ROI.

    Requires at least 2 PET sessions with a saved SUVR file. Writes one value
    to the ROI's change folder. Reuses the OLS slope helper from
    compute_suvr_change.py.

    Args:
        name: ROI name, a key of SUVR_ROIS.
        subject: Subject ID.
        _cohort: Cohort name. It is unused but kept so the signature matches
            the tuples from pet_subjects().
        sessions: The subject's (ses_num, pet_date, pet_path) PET sessions.
    """
    out_path = roi_file(CHANGE_PATH, name, subject)
    if out_path.exists():
        return

    suvr_rows = []
    times_yr = []
    # First session is the reference point so all times are measured from it
    baseline_date = sessions[0][1]

    for ses_num, pet_date, _pet_path in sessions:
        csv_path = roi_file(SUVR_PATH, name, subject, ses_num)
        if not csv_path.exists():
            continue
        suvr_rows.append(np.loadtxt(csv_path, delimiter=",").flatten())
        times_yr.append((pet_date - baseline_date).days / 365.25)

    if len(suvr_rows) < 2:
        return

    annual_change = _compute_annual_change(np.array(times_yr), np.array(suvr_rows))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path, annual_change.reshape(1, -1), delimiter=",")
    print(f"  {subject}: {len(suvr_rows)} sessions -> saved {name} change.")


def _load_mean_value(path: Path) -> float:
    """Reads a CSV and returns the mean of its values.

    Single value files return that value, while the two value hemisphere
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
        print(f"  WARNING: could not read {path.name}: {e}. Using NaN.")
        return np.nan


def _row_value(row: pd.Series, template: str, name: str) -> float:
    """Looks up the saved value for one dataset row.

    Args:
        row: Dataset row holding id and timepoint.
        template: One of the *_PATH templates.
        name: ROI name.

    Returns:
        The mean value in the file, or NaN if it is missing.
    """
    return _load_mean_value(roi_file(template, name, row["id"], int(row["timepoint"])))


def merge_into_dataset() -> None:
    """Appends each ROI's H, SUVR, and SUVR change columns to compiled_dataset.csv.

    Alignment mirrors compile_dataset.py: Hurst and SUVR are matched per subject
    per session (id and timepoint), while SUVR change is one value per subject
    repeated across that subject's rows. ROIs with a hemisphere split run also
    get a hurst_<name>_hemi column holding the left and right H average. ROIs
    with no Hurst run get no H column.
    """
    if not DATASET.exists():
        print(f"  Dataset not found: {DATASET}. Run compile_dataset.py first.")
        return

    df = pd.read_csv(DATASET)

    for name in MERGE_NAMES:
        # Each column is filled row by row from the saved file for that id and timepoint
        sources = {}
        if roi_file(HURST_FOLDER, name).exists():
            sources[f"hurst_{name}"] = (HURST_PATH, name)
        sources[f"suvr_{name}"] = (SUVR_PATH, name)
        sources[f"suvr_change_{name}"] = (CHANGE_PATH, name)
        # Only ROIs split by hemisphere get this average column
        if roi_file(HURST_FOLDER, f"{name}_hemi").exists():
            sources[f"hurst_{name}_hemi"] = (HURST_PATH, f"{name}_hemi")

        # Build the ROI columns together and add them in one step so the
        # wide dataset is not fragmented by repeated single column inserts
        roi_cols = pd.DataFrame({col: df.apply(_row_value, axis=1, args=source) for col, source in sources.items()})
        # Drop any earlier ROI columns first so a re run replaces rather than duplicates them
        df = df.drop(columns=roi_cols.columns, errors="ignore")
        df = pd.concat([df, roi_cols], axis=1)

        populated = ", ".join(f"{roi_cols[c].notna().sum()} {c}" for c in roi_cols.columns)
        print(f"  {name}: {populated} values populated.")

    df.to_csv(DATASET, index=False)
    print(f"  Merged {len(MERGE_NAMES)} ROI(s) into {DATASET.name}.")


def _print_header(title: str) -> None:
    """Prints a stage header to the log.

    Args:
        title: Text shown between the header lines.
    """
    print("-------------------------")
    print(title)
    print("-------------------------")


def _run_stage(name: str, func: Callable, args_list: list[tuple]) -> None:
    """Runs one stage over a list of args in parallel when MULTI is on.

    Args:
        name: Stage label for the log header.
        func: Worker run on each args tuple. It returns a warning line or None.
        args_list: Args tuples to map over.
    """
    _print_header(f"{name}: {len(args_list)} to process")

    if MULTI:
        with Pool(N_WORKERS) as pool:
            results = pool.starmap(func, args_list)
    else:
        results = [func(*a) for a in args_list]

    warnings = [r for r in results if r]
    if warnings:
        print(f"\n{name} flagged {len(warnings)} to review:")
        for msg in warnings:
            print(f"  {msg}")


def main() -> None:
    """Runs the enabled composite ROI stages in order."""
    if RUN_TIMESERIES:
        _run_stage("Meta timeseries", process_meta_timeseries, hurst_subjects())

    if RUN_HURST:
        # MATLAB startup is per subject, so leave discovery and skip logic to the worker
        _run_stage("Meta Hurst", process_meta_hurst, hurst_subjects())

    if RUN_SUVR:
        for name in SUVR_ROIS:
            _run_stage(f"{name} SUVR", process_roi_suvr, [(name, *session) for session in suvr_sessions()])

    if RUN_CHANGE:
        for name in SUVR_ROIS:
            _run_stage(f"{name} SUVR change", compute_roi_change, [(name, *subject) for subject in pet_subjects()])

    if RUN_MERGE:
        _print_header("Merge into dataset")
        merge_into_dataset()

    print("\nDone.")


if __name__ == "__main__":
    main()

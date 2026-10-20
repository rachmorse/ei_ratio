"""Builds meta temporal ROIs and extracts their Hurst exponents and tau SUVR.

Included regions (bilateral): entorhinal, amygdala, parahippocampal, inferior
temporal, middle temporal, and fusiform.
Run compile_dataset.py first so the meta columns can be appended to it.

Set DROP_REGIONS to leave regions out, which builds a variant of the ROI.
Set HEMI_SPLIT to estimate H per hemisphere and average the two.
"""

import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
import pandas as pd

# Configure
COHORTS: list[Literal["adni", "bacs"]] = ["adni", "bacs"]
SESSION_HURST   = "1"                # fMRI session used for Hurst (baseline only)
MATCH_THRESHOLD = 180                # days: must match extract_suvr.py / compile_dataset.py
MULTI           = True               # True enables parallel processing
N_WORKERS       = 20
SUBJECT_FILTER  = None               # Set to a subject id string to run just that one subject or None

# Stage toggles so the script can be re run in parts
RUN_TIMESERIES  = True
RUN_HURST       = True
RUN_SUVR        = True
RUN_CHANGE      = True
RUN_MERGE       = True

# Repo layout
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR  = REPO_ROOT / "data"

# Reuse the pipeline modules by adding their folders to the import path
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
sys.path.insert(0, str(REPO_ROOT / "pet_suvr"))
sys.path.insert(0, str(REPO_ROOT / "preproc_fmri"))

from compute_suvr_change import _compute_annual_change
from extract_suvr import NATIVE_SUVR_NAME, extract_suvr, resolve_atlas_path
from extract_timeseries import (
    ATLAS_TEMPLATES,
    COREG,
    PREPROC,
    extract_timeseries,
    resolve_bold_path,
)
from find_subjects_to_process import get_subjects_with_pet_sessions
from hurst_exponent import NONFRACTAL_PATH, WMTSA_PATH

# Meta temporal ROI: (left, right) DK / aparc+aseg labels merged into one region
META_REGIONS = {
    "entorhinal":        (1006, 2006),
    "amygdala":          (18,   54),
    "parahippocampal":   (1016, 2016),
    "inferior_temporal": (1009, 2009),
    "middle_temporal":   (1015, 2015),
    "fusiform":          (1007, 2007),
}

# Regions to leave out. Empty builds the full ROI
DROP_REGIONS = []

# True estimates H separately for each hemisphere and averages the two. SUVR stays pooled bilaterally
HEMI_SPLIT   = True

META_LABELS = {label for region, labels in META_REGIONS.items()
               if region not in DROP_REGIONS for label in labels}
# Left hemisphere labels, used to split the mask when HEMI_SPLIT is on
LEFT_LABELS = {labels[0] for region, labels in META_REGIONS.items()
               if region not in DROP_REGIONS}
# The dropped regions go in the name so each variant gets its own files and dataset columns
META_NAME       = "_".join(["meta_temporal"] + [f"no_{r}" for r in DROP_REGIONS])
# The hemisphere split H gets its own name to keep all calculated H variants
HURST_NAME      = f"{META_NAME}_hemi" if HEMI_SPLIT else META_NAME
META_MASK_VALUE = 1                  # single label all constituent voxels collapse to
RIGHT_MASK_VALUE = 2                 # right hemisphere label when HEMI_SPLIT is on, left keeps META_MASK_VALUE

# Extraction only builds META_NAME but the merge restores every ROI listed here to the compiled dataset
MERGE_NAMES = list(dict.fromkeys(["meta_temporal", "meta_temporal_no_inferior_temporal",
                                  "meta_temporal_no_middle_temporal", META_NAME]))

# Output tree - mirrors the per atlas layout (data/<atlas>/native_space/...)
META_DIR        = DATA_DIR / META_NAME / "native_space"
HURST_META_DIR  = DATA_DIR / HURST_NAME / "native_space"
TIMESERIES_DIR  = HURST_META_DIR / "timeseries"
HURST_DIR       = HURST_META_DIR / "hurst_exponent"
SUVR_DIR        = META_DIR / "suvr"
SUVR_CHANGE_DIR = SUVR_DIR / "change"

DATASET = DATA_DIR / "compiled_dataset.csv"

# DK atlas in BOLD space, resliced onto the denoised 4D BOLD by the preproc pipeline
DK_BOLD_ATLAS = ATLAS_TEMPLATES["desikan_killiany"]


def build_meta_mask(atlas_path: Path, out_path: Path, split_hemi: bool = False) -> int:
    """Collapses the META_LABELS atlas labels into a single label mask.

    Every voxel whose atlas label is in META_LABELS is set to META_MASK_VALUE,
    all other voxels are set to zero. With split_hemi the right hemisphere
    voxels are set to RIGHT_MASK_VALUE instead, giving one label per hemisphere.

    Args:
        atlas_path (Path): Path to the source DK / aparc+aseg atlas NIfTI.
        out_path (Path): Path where the mask NIfTI is written.
        split_hemi (bool): Whether to label the two hemispheres separately.

    Returns:
        int: Number of voxels in the merged ROI (0 means no labels were found).
    """
    atlas_img  = nib.load(str(atlas_path))
    atlas_data = atlas_img.get_fdata().astype(np.int32)
    # Flag every wanted label as 1 and everything else as 0 to make one merged ROI
    in_roi = np.isin(atlas_data, list(META_LABELS))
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
        Path: Path to an empty temporary .nii file the caller must remove.
    """
    fd, name = tempfile.mkstemp(suffix=".nii")
    os.close(fd)
    return Path(name)


def hurst_subjects() -> list[tuple[str, str]]:
    """Lists subjects with a denoised 4D BOLD file, discovered from disk.

    Skips unprocessed or excluded subjects.

    Returns:
        list[tuple[str, str]]: (subject, cohort) pairs for the Hurst session.
    """
    pairs = []
    for cohort in COHORTS:
        cohort_dir = Path(PREPROC) / cohort
        prefix = f"ds84D_{COREG[cohort]}"
        subjects = sorted(f.parents[1].name for f in cohort_dir.glob(f"*/rest_1/{prefix}*.nii.gz"))
        print(f"{cohort}: {len(subjects)} denoised subject(s) found")
        pairs += [(subject, cohort) for subject in subjects]
    if SUBJECT_FILTER:
        pairs = [p for p in pairs if p[0] == SUBJECT_FILTER]
    return pairs


def suvr_sessions() -> list[tuple[str, str, int, Path]]:
    """Lists all matched PET sessions across cohorts.

    Returns:
        list[tuple[str, str, int, Path]]: (subject, cohort, ses_num, pet_path)
        tuples, where pet_path is the session PET path used to locate the
        native suvr image and the DK atlas beside it.
    """
    sessions = []
    for cohort in COHORTS:
        for subject, subject_sessions in get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD):
            for ses_num, _pet_date, pet_path in subject_sessions:
                sessions.append((subject, cohort, ses_num, pet_path))
    if SUBJECT_FILTER:
        sessions = [s for s in sessions if s[0] == SUBJECT_FILTER]
    return sessions


def process_meta_timeseries(subject: str, cohort: str) -> str | None:
    """Extracts the meta ROI mean BOLD timeseries for one subject.

    Writes one column for the pooled ROI, or one column per hemisphere
    (left then right) when HEMI_SPLIT is on.

    Args:
        subject (str): Subject ID.
        cohort (str): Cohort name (e.g., 'adni', 'bacs').

    Returns:
        str | None: A warning or error line if anything was off, else None.
    """
    ses = SESSION_HURST

    bold_path  = resolve_bold_path(subject, cohort)
    atlas_path = Path(DK_BOLD_ATLAS.format(cohort=cohort, subject=subject))

    out_dir = TIMESERIES_DIR / f"ses-0{ses}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{subject}_ses-0{ses}_{HURST_NAME}_timeseries.csv"

    if out_path.exists():
        print(f"  Skipping {subject} timeseries (already done)")
        return None

    if not atlas_path.exists():
        msg = f"[skip] {subject} ({cohort}): missing DK BOLD atlas {atlas_path}"
        print(msg)
        return msg

    mask_path = _temp_mask_path()
    try:
        n_vox = build_meta_mask(atlas_path, mask_path, split_hemi=HEMI_SPLIT)
        if n_vox == 0:
            msg = f"[warn] {subject} ({cohort}): meta ROI has 0 voxels in BOLD space"
            print(msg)
            return msg

        timeseries = extract_timeseries(str(mask_path), str(bold_path),
                                        labels_to_keep=None, label_order=None)
    finally:
        mask_path.unlink(missing_ok=True)

    if timeseries is None or timeseries.size == 0:
        msg = f"[error] {subject} ({cohort}): no valid meta timeseries extracted"
        print(msg)
        return msg

    # Throw an error for missing column by hemisphere
    n_expected = 2 if HEMI_SPLIT else 1
    if timeseries.shape[1] != n_expected:
        msg = (f"[error] {subject} ({cohort}): expected {n_expected} meta timeseries "
               f"column(s), got {timeseries.shape[1]}")
        print(msg)
        return msg

    print(f"Saving meta timeseries to {out_path}")
    np.savetxt(out_path, timeseries, delimiter=",")
    return None


def process_meta_hurst(subject: str, _cohort: str) -> None:
    """Runs the MATLAB Hurst estimator on one subject's meta timeseries.

    Args:
        subject (str): Subject ID.
        _cohort (str): Cohort name, unused but kept so the signature matches
            the (subject, cohort) pairs from hurst_subjects().
    """
    ses = SESSION_HURST

    csv_file = TIMESERIES_DIR / f"ses-0{ses}" / f"{subject}_ses-0{ses}_{HURST_NAME}_timeseries.csv"
    HURST_DIR.mkdir(parents=True, exist_ok=True)
    out_file = HURST_DIR / f"{subject}_ses-0{ses}_{HURST_NAME}_hurst_results.csv"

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
    result = subprocess.run(
        ['matlab', '-nodisplay', '-nosplash', '-batch', matlab_cmd], check=False
    )
    if result.returncode != 0:
        print(f"  ERROR for {subject} (see output above)")


def process_meta_suvr(subject: str, cohort: str, ses_num: int, pet_path: Path) -> str | None:
    """Extracts the meta ROI mean SUVR for one PET session.

    Args:
        subject (str): Subject ID.
        cohort (str): Cohort name (e.g., 'adni', 'bacs').
        ses_num (int): Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_path (Path): Session PET path used to locate the native suvr_cereg.nii.

    Returns:
        str | None: A warning or error line if anything was off, else None.
    """
    pet_file   = pet_path.with_name(NATIVE_SUVR_NAME)
    atlas_path = resolve_atlas_path("desikan_killiany", cohort, subject, ses_num, pet_file)

    out_dir = SUVR_DIR / f"ses-0{ses_num}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{subject}_ses-0{ses_num}_{META_NAME}_suvr.csv"

    if out_path.exists():
        print(f"  Skipping {subject} ses-0{ses_num} SUVR (already done)")
        return None

    if not atlas_path.exists():
        msg = f"[skip] {subject} ses-0{ses_num} ({cohort}): missing DK PET atlas {atlas_path}"
        print(msg)
        return msg

    mask_path = _temp_mask_path()
    try:
        n_vox = build_meta_mask(atlas_path, mask_path)
        if n_vox == 0:
            msg = f"[warn] {subject} ses-0{ses_num} ({cohort}): meta ROI has 0 voxels in PET space"
            print(msg)
            return msg

        suvr = extract_suvr(str(mask_path), str(pet_file), labels_to_keep=None, label_order=None)
    except Exception as e:
        msg = f"[error] {subject} ses-0{ses_num} ({cohort}): {e!s}"
        print(msg)
        return msg
    finally:
        mask_path.unlink(missing_ok=True)

    print(f"Saving meta SUVR to {out_path}")
    # Force the value into a single row so every session file has the same shape
    np.savetxt(out_path, np.atleast_1d(suvr).reshape(1, -1), delimiter=",")
    return None


def compute_meta_change() -> None:
    """Fits annual meta ROI SUVR change per subject across PET sessions.

    Requires at least 2 PET sessions with a saved meta SUVR file. Writes one
    value per subject to SUVR_CHANGE_DIR, reusing the OLS slope helper from
    compute_suvr_change.py.
    """
    SUVR_CHANGE_DIR.mkdir(parents=True, exist_ok=True)

    saved = 0
    for cohort in COHORTS:
        for subject, subject_sessions in get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD):
            if SUBJECT_FILTER and subject != SUBJECT_FILTER:
                continue
            out_path = SUVR_CHANGE_DIR / f"{subject}_{META_NAME}_suvr_change.csv"
            if out_path.exists():
                continue

            suvr_rows = []
            times_yr  = []
            # First session is the reference point so all times are measured from it
            baseline_date = subject_sessions[0][1]

            for ses_num, pet_date, _pet_path in subject_sessions:
                csv_path = SUVR_DIR / f"ses-0{ses_num}" / f"{subject}_ses-0{ses_num}_{META_NAME}_suvr.csv"
                if not csv_path.exists():
                    continue
                suvr_rows.append(np.loadtxt(csv_path, delimiter=",").flatten())
                times_yr.append((pet_date - baseline_date).days / 365.25)

            if len(suvr_rows) < 2:
                continue

            annual_change = _compute_annual_change(np.array(times_yr), np.array(suvr_rows))
            np.savetxt(out_path, annual_change.reshape(1, -1), delimiter=",")
            print(f"  {subject}: {len(suvr_rows)} sessions -> saved meta change.")
            saved += 1

    print(f"  Done! {saved} meta change files written.")


def _load_mean_value(path: Path) -> float:
    """Reads a CSV and returns the mean of its values.

    Single value files return that value, while the two value hemisphere
    split Hurst files return the average of the left and right H.

    Args:
        path (Path): Path to a one or two value CSV.

    Returns:
        float: The mean value, or NaN if the file is missing or unreadable.
    """
    if not path.exists():
        return np.nan
    try:
        return float(np.loadtxt(path, delimiter=",").mean())
    except (OSError, ValueError) as e:
        print(f"  WARNING: could not read {path.name}: {e}. Using NaN.")
        return np.nan


def merge_into_dataset() -> None:
    """Appends each ROI's H, SUVR, and SUVR change columns to compiled_dataset.csv.

    Alignment mirrors compile_dataset.py: Hurst and SUVR are matched per subject
    per session (id and timepoint), while SUVR change is one value per subject
    repeated across that subject's rows. ROIs with a hemisphere split run also
    get a hurst_<name>_hemi column holding the left and right H average.
    """
    if not DATASET.exists():
        print(f"  Dataset not found: {DATASET}. Run compile_dataset.py first.")
        return

    df = pd.read_csv(DATASET)

    for name in MERGE_NAMES:
        native     = DATA_DIR / name / "native_space"
        hurst_dir  = native / "hurst_exponent"
        suvr_dir   = native / "suvr"
        change_dir = suvr_dir / "change"
        hemi_dir   = DATA_DIR / f"{name}_hemi" / "native_space" / "hurst_exponent"

        # Each helper looks up one saved value for a given dataset row using its
        # id and timepoint, so df.apply can fill a whole column row by row
        def hurst_value(row):
            ses = int(row["timepoint"])
            return _load_mean_value(
                hurst_dir / f"{row['id']}_ses-0{ses}_{name}_hurst_results.csv"
            )

        def hemi_value(row):
            ses = int(row["timepoint"])
            return _load_mean_value(
                hemi_dir / f"{row['id']}_ses-0{ses}_{name}_hemi_hurst_results.csv"
            )

        def suvr_value(row):
            ses = int(row["timepoint"])
            return _load_mean_value(
                suvr_dir / f"ses-0{ses}" / f"{row['id']}_ses-0{ses}_{name}_suvr.csv"
            )

        def change_value(row):
            return _load_mean_value(
                change_dir / f"{row['id']}_{name}_suvr_change.csv"
            )

        # Build the meta columns together and add them in one step so the
        # wide dataset is not fragmented by repeated single column inserts
        cols = {
            f"hurst_{name}":       df.apply(hurst_value, axis=1),
            f"suvr_{name}":        df.apply(suvr_value, axis=1),
            f"suvr_change_{name}": df.apply(change_value, axis=1),
        }
        # Only ROIs split by hemisphere get this average column
        if hemi_dir.exists():
            cols[f"hurst_{name}_hemi"] = df.apply(hemi_value, axis=1)
        meta_cols = pd.DataFrame(cols)
        # Drop any earlier meta columns first so a re run replaces rather than duplicates them
        df = df.drop(columns=meta_cols.columns, errors="ignore")
        df = pd.concat([df, meta_cols], axis=1)

        n_h = df[f"hurst_{name}"].notna().sum()
        n_s = df[f"suvr_{name}"].notna().sum()
        n_c = df[f"suvr_change_{name}"].notna().sum()
        print(f"  {name}: {n_h} H, {n_s} SUVR, {n_c} change values populated.")
        if hemi_dir.exists():
            n_hemi = df[f"hurst_{name}_hemi"].notna().sum()
            print(f"  {name}: {n_hemi} hemisphere split H values populated.")

    df.to_csv(DATASET, index=False)
    print(f"  Merged {len(MERGE_NAMES)} ROI(s) into {DATASET.name}.")


def _run_stage(name: str, func, args_list) -> None:
    """Runs one extraction stage over a list of args, optionally in parallel.

    Args:
        name (str): Stage label for the log header.
        func: Per item worker returning a warning line or None, called with one
            args tuple unpacked into its parameters.
        args_list (list): List of args tuples to map over.
    """
    print("-------------------------")
    print(f"{name}: {len(args_list)} to process")
    print("-------------------------")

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
    """Runs the enabled meta temporal ROI stages in order."""
    if RUN_TIMESERIES:
        _run_stage("Meta timeseries", process_meta_timeseries, hurst_subjects())

    if RUN_HURST:
        # MATLAB startup is per subject, so leave discovery and skip logic to the worker
        print("-------------------------")
        print("Meta Hurst")
        print("-------------------------")
        subjects = hurst_subjects()
        if MULTI:
            with Pool(N_WORKERS) as pool:
                pool.starmap(process_meta_hurst, subjects)
        else:
            for s in subjects:
                process_meta_hurst(*s)

    if RUN_SUVR:
        _run_stage("Meta SUVR", process_meta_suvr, suvr_sessions())

    if RUN_CHANGE:
        print("-------------------------")
        print("Meta SUVR change")
        print("-------------------------")
        compute_meta_change()

    if RUN_MERGE:
        print("-------------------------")
        print("Merge into dataset")
        print("-------------------------")
        merge_into_dataset()

    print("\nDone.")


if __name__ == "__main__":
    main()

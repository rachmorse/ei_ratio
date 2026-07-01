import sys
from multiprocessing import Pool
from pathlib import Path
from typing import List, Tuple, Union
import numpy as np
import nibabel as nib
from nilearn.maskers import NiftiLabelsMasker

# Import function from find_subjects_to_process.py
sys.path.insert(0, str(Path(__file__).parent.parent / "preproc_fmri"))
from find_subjects_to_process import get_subjects_with_pet_sessions


# Configure
COHORTS         = ["adni", "bacs"]         # Options: "adni", "bacs"
ATLAS           = "desikan_killiany"       # Options: "schaefer400", "desikan_killiany"
MULTI           = True                     # True enables parallel processing
N_JOBS          = 20                        # Number of parallel worker processes when MULTI is True
MATCH_THRESHOLD = 180                      # days: max allowed gap between fMRI and matched (session 1) PET scan
TEST_SUBJECT    = None                     # Set to a subject ID to run on one test sub only or None

ROOT = "/home/jagust/rmorse/Desktop/"
OUTPUT_DIRECTORY = ROOT + "hurst_exponent/data/{atlas}/native_space/suvr/"

# Native SUVR image, alongside the MNI-warped wsuvr_cereg.nii
NATIVE_SUVR_NAME = "suvr_cereg.nii"

# Per-subject native-space atlas masks
SCHAEFER_TEMPLATE = (ROOT + "hurst_exponent/data/schaefer400/t1_masks/{cohort}/"
                     "ses-0{ses_num}/{subject}/{subject}_ses-0{ses_num}_schaefer400_petspace.nii.gz")
DK_ATLAS_NAME = "raparc+aseg.nii"

# DK cortical-only: 68 ROIs (34 per hemisphere)
DK_LABELS = set([*range(1001, 1036), *range(2001, 2036)])

ATLAS_LABELS = {
    "schaefer400":      None,
    "desikan_killiany": DK_LABELS,
}

EXPECTED_ROIS = {
    "schaefer400":      400,
    "desikan_killiany": 68,
}

# Fixed column order per atlas so column position always maps to the same parcel
ATLAS_LABEL_ORDER = {
    "schaefer400":      list(range(1, 401)),
    "desikan_killiany": sorted(DK_LABELS - {1004, 2004}),
}


def resolve_atlas_path(atlas: str, cohort: str, subject: str, ses_num: int, pet_path: Path) -> Path:
    """Returns the native-space atlas path for a subject session.

    Args:
        atlas: Atlas name ('schaefer400' or 'desikan_killiany').
        cohort: Cohort name ('bacs' or 'adni').
        subject: Subject ID.
        ses_num: Session number.
        pet_path: Path to suvr_cereg.nii, whose parent is the analysis folder.

    Returns:
        Path to the per-subject native atlas mask.
    """
    if atlas == "schaefer400":
        return Path(SCHAEFER_TEMPLATE.format(cohort=cohort, subject=subject, ses_num=ses_num))
    return pet_path.parent / DK_ATLAS_NAME


def extract_suvr(atlas_file: str, pet_file: str, labels_to_keep=None, label_order=None) -> np.ndarray:
    """Extracts mean SUVR per atlas ROI from a 3D PET SUVR image.

    PET SUVR images (suvr_cereg.nii - native space) are 3D — each voxel has tracer uptake
    normalised by the cerebellar reference region. The masker returns (1, n_rois)
    which is squeezed to a 1D vector of shape (n_rois,).

    Args:
        atlas_file (str): Path to the atlas file (mask).
        pet_file (str): Path to the native SUVR NIfTI file.
        labels_to_keep: Optional set of atlas label integers to restrict extraction.
        label_order: Optional list of label integers giving a fixed column order.
            Parcels absent from the atlas are returned as NaN.

    Returns:
        np.ndarray: 1D array of shape (n_rois,) with mean SUVR per ROI.

    Raises:
        FileNotFoundError: If the PET or atlas file is not found.
        ValueError: If the spatial dimensions or affines do not match.
    """
    if not Path(pet_file).exists():
        raise FileNotFoundError(f"PET file {pet_file} not found.")

    if not Path(atlas_file).exists():
        raise FileNotFoundError(f"Atlas file {atlas_file} not found.")

    # Load the atlas and PET SUVR file
    atlas_img = nib.load(atlas_file)
    pet_img   = nib.load(pet_file)

    # Check whether the atlas and PET files have the same shape
    if atlas_img.shape[:3] != pet_img.shape[:3]:
        raise ValueError(
            f"Atlas and PET images must have the same spatial dimensions. "
            f"Atlas shape: {atlas_img.shape}, PET shape: {pet_img.shape}"
        )

    # Check whether the atlas and PET files share the same affine 
    if not np.allclose(atlas_img.affine, pet_img.affine, atol=1e-3):
        raise ValueError(
            f"Atlas and PET images must have the same affine. "
            f"Atlas affine:\n{atlas_img.affine}\nPET affine:\n{pet_img.affine}"
        )

    # Optionally restrict atlas to a specific set of ROIs
    if labels_to_keep is not None:
        atlas_data = atlas_img.get_fdata().astype(np.int32)
        atlas_data[~np.isin(atlas_data, list(labels_to_keep))] = 0
        atlas_img = nib.Nifti1Image(atlas_data, atlas_img.affine, atlas_img.header)

    # Replace non-finite voxels (NaN/Inf from reference region normalization)
    # with zero before masking. Print to check that non-finite voxels are
    # outside the brain.
    pet_data = pet_img.get_fdata()
    n_nonfinite = int(np.sum(~np.isfinite(pet_data)))
    if n_nonfinite > 0:
        atlas_data = nib.load(atlas_file).get_fdata() if labels_to_keep is None else atlas_img.get_fdata()
        n_nonfinite_in_parcel = int(np.sum((~np.isfinite(pet_data)) & (atlas_data > 0)))
        print(f"Non-finite voxels: {n_nonfinite} total, {n_nonfinite_in_parcel} inside atlas parcels")
        if n_nonfinite_in_parcel > 0:
            print(f"WARNING: {n_nonfinite_in_parcel} non-finite voxels inside atlas parcels — ROI means may be affected.")
        pet_data = np.where(np.isfinite(pet_data), pet_data, 0.0)
        pet_img = nib.Nifti1Image(pet_data, pet_img.affine, pet_img.header)

    # Use NiftiLabelsMasker to extract mean SUVR per ROI
    masker = NiftiLabelsMasker(labels_img=atlas_img, standardize=False)

    print("Extracting SUVR...")
    suvr = np.atleast_2d(masker.fit_transform(pet_img))

    # Reindex onto the full label order, parcels with no voxels stay NaN
    if label_order is not None:
        present = [int(lbl) for lbl in masker.labels_ if int(lbl) != 0]
        full = np.full((suvr.shape[0], len(label_order)), np.nan)
        col_of = {lbl: i for i, lbl in enumerate(label_order)}
        for src, lbl in enumerate(present):
            full[:, col_of[lbl]] = suvr[:, src]
        suvr = full

    print("SUVR extraction complete.")
    return suvr.squeeze()


def process_subject_session(args) -> Tuple[str, int, str, str]:
    """Processes a single subject session. Extracts SUVR per ROI and saves it.

    Args:
        subject (str): Subject ID.
        ses_num (int): Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_path (Path): Session PET path used to locate the native suvr_cereg.nii.
        atlas (str): Atlas name (e.g., 'schaefer400').
        cohort (str): Cohort name (e.g., 'adni', 'bacs').
        output_dir (Path): Directory where processed data is saved.

    Returns:
        Tuple of (subject, ses_num, status, message); status is "ok", "warn", or "failed".
    """
    subject, ses_num, pet_path, atlas, cohort, output_dir = args

    pet_file   = pet_path.with_name(NATIVE_SUVR_NAME)
    atlas_file = resolve_atlas_path(atlas, cohort, subject, ses_num, pet_file)

    print(f"--- Processing subject: {subject} ses-0{ses_num} ---")

    if not atlas_file.exists():
        print(f"Missing {atlas} atlas for {subject} ses-0{ses_num}: {atlas_file}")
        return (subject, ses_num, "failed", f"missing atlas: {atlas_file}")

    try:
        suvr = extract_suvr(atlas_file, pet_file, labels_to_keep=ATLAS_LABELS[atlas],
                            label_order=ATLAS_LABEL_ORDER[atlas])
    except Exception as e:
        print(f"Error processing {pet_file}: {e!s}")
        return (subject, ses_num, "failed", str(e))

    # Check if there is no valid SUVR
    if suvr is None or suvr.size == 0:
        print(f"No valid SUVR extracted for subject {subject} ses-0{ses_num}")
        return (subject, ses_num, "failed", "no valid SUVR extracted")

    if atlas in EXPECTED_ROIS and suvr.shape[0] != EXPECTED_ROIS[atlas]:
        print(f"Unexpected ROI count for {subject} ses-0{ses_num}: got {suvr.shape[0]}, expected {EXPECTED_ROIS[atlas]}. Skipping.")
        return (subject, ses_num, "failed", f"unexpected ROI count: {suvr.shape[0]}")

    # Flag parcels missing from the native atlas (saved as NaN)
    missing_cols = np.where(np.isnan(suvr))[0]
    status, message = "ok", str(output_dir)
    if missing_cols.size:
        missing_labels = [ATLAS_LABEL_ORDER[atlas][c] for c in missing_cols]
        status = "warn"
        message = f"{missing_cols.size} missing parcel(s), saved as NaN -> labels {missing_labels}"
        print(f"[warn] {subject} ses-0{ses_num} ({atlas}): {message}")

    # Ensure the directory exists
    output_subdir = output_dir / f"ses-0{ses_num}"
    output_subdir.mkdir(parents=True, exist_ok=True)

    # Save the extracted SUVR as a single-row CSV (1 x n_rois)
    output_path = output_subdir / f"{subject}_ses-0{ses_num}_{atlas}_suvr.csv"
    print(f"Saving SUVR to {output_path}")
    np.savetxt(output_path, suvr.reshape(1, -1), delimiter=",")

    print(f"Processing completed for subject: {subject} ses-0{ses_num}")
    return (subject, ses_num, status, message)


def get_sessions_to_process(output_dir: Path, cohort: str, atlas: str) -> List:
    """Returns (subject, ses_num, pet_path, atlas, cohort, output_dir) tuples not yet processed.

    Skips sessions where a valid output file with the expected ROI count already exists.

    Args:
        output_dir (Path): Root output directory.
        cohort (str): Cohort name (e.g., 'adni', 'bacs').
        atlas (str): Atlas name (e.g., 'schaefer400').

    Returns:
        List of args tuples ready to pass to process_subject_session.
    """
    all_sessions = get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)

    if TEST_SUBJECT is not None:
        all_sessions = [(s, sess) for s, sess in all_sessions if s == TEST_SUBJECT]

    to_process = []
    skipped = 0

    for subject, sessions in all_sessions:
        for ses_num, _pet_date, pet_path in sessions:
            output_path = output_dir / f"ses-0{ses_num}" / f"{subject}_ses-0{ses_num}_{atlas}_suvr.csv"

            if output_path.exists():
                try:
                    existing = np.loadtxt(output_path, delimiter=",")
                    if atlas in EXPECTED_ROIS and existing.shape[-1] != EXPECTED_ROIS[atlas]:
                        print(f"Re-processing {subject} ses-0{ses_num}: existing SUVR has wrong ROI count.")
                        to_process.append((subject, ses_num, pet_path, atlas, cohort, output_dir))
                    else:
                        skipped += 1
                except Exception as e:
                    print(f"Could not read existing SUVR for {subject} ses-0{ses_num}: {e}. Re-processing.")
                    to_process.append((subject, ses_num, pet_path, atlas, cohort, output_dir))
            else:
                to_process.append((subject, ses_num, pet_path, atlas, cohort, output_dir))

    print(f"Number of sessions to process: {len(to_process)}")
    print(f"Number of sessions already done: {skipped}")
    return to_process


def main(cohort: str, atlas: str, output_dir: Union[str, Path], multi: bool = False) -> List[Tuple[str, int, str, str]]:
    """Extracts SUVR ROI values for all matched PET sessions in a cohort.

    Session numbering: 1 = PET scan closest to fMRI (within MATCH_THRESHOLD days),
    2, 3, ... = subsequent same-tracer follow-up scans in chronological order.

    Args:
        cohort (str): Cohort name (e.g., 'adni', 'bacs').
        atlas (str): Atlas name (e.g., 'schaefer400').
        output_dir (Union[str, Path]): Root directory where per-session CSVs are saved.
        multi (bool): If True, enables parallel processing using multiprocessing.

    Returns:
        List of (subject, ses_num, status, message) tuples for each attempted session.
    """
    output_dir = Path(output_dir)

    sessions = get_sessions_to_process(output_dir, cohort, atlas)

    if multi:
        with Pool(N_JOBS) as pool:
            results = pool.map(process_subject_session, sessions)
    else:
        results = [process_subject_session(args) for args in sessions]

    print("Done!")
    return results


if __name__ == "__main__":
    all_results: List[Tuple[str, int, str, str]] = []

    for cohort in COHORTS:
        print("-------------------------")
        print(f"Processing {cohort}")
        print("-------------------------")

        all_results.extend(
            main(
                cohort=cohort,
                atlas=ATLAS,
                output_dir=Path(OUTPUT_DIRECTORY.format(atlas=ATLAS)),
                multi=MULTI,
            )
        )

    # Summarise outcomes so silent failures are visible and exit non-zero if any
    failures = [r for r in all_results if r[2] == "failed"]
    warnings = [r for r in all_results if r[2] == "warn"]
    n_ok = len(all_results) - len(failures)
    print(f"\n{n_ok} session(s) succeeded, {len(failures)} failed.")
    if warnings:
        print(f"{len(warnings)} session(s) saved with missing parcel(s):")
        for subject, ses_num, _status, message in warnings:
            print(f"  {subject} ses-0{ses_num}: {message}")
    if failures:
        print("Failed sessions:")
        for subject, ses_num, _status, message in failures:
            print(f"  {subject} ses-0{ses_num}: {message}")
        sys.exit(1)

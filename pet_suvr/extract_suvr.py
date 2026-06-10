import sys
from multiprocessing import Pool
from pathlib import Path
from typing import List, Tuple, Union
import numpy as np
import nibabel as nib
from nilearn.maskers import NiftiLabelsMasker

# Import function from find_paired_subjects.py 
sys.path.insert(0, str(Path(__file__).parent))
from find_paired_subjects import get_subjects_with_pet_sessions


# Configure
COHORTS         = ["adni", "bacs"]          # Options: "adni", "bacs"
ATLAS           = "schaefer400"             # Options: "schaefer400", "desikan_killiany"
MULTI           = True                     # True enables parallel processing
MATCH_THRESHOLD = 90                        # days: max allowed gap between fMRI and matched (session 1) PET scan
TEST_SUBJECT    = None                          # Set to a subject ID to run on one test sub only or None

ROOT = "/home/jagust/rmorse/Desktop/"
OUTPUT_DIRECTORY = ROOT + "hurst_exponent/data/{atlas}/mni_space/suvr/"

# Fixed MNI-space atlas in PET resolution
ATLAS_TEMPLATES = {
    "schaefer400":      ROOT + "hurst_exponent/atlases/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_1mm.nii",
    "desikan_killiany": ROOT + "hurst_exponent/atlases/MNI152_DesikanKilliany_aparc+aseg_1mm.nii",
}

# DK cortical-only: 68 ROIs (34 per hemisphere; 1004/2004=corpus callosum not present in atlas)
DK_LABELS = set([*range(1001, 1036), *range(2001, 2036)])

ATLAS_LABELS = {
    "schaefer400":      None,
    "desikan_killiany": DK_LABELS,
}

EXPECTED_ROIS = {
    "schaefer400":      400,
    "desikan_killiany": 68,
}


def extract_suvr(atlas_file: str, pet_file: str, labels_to_keep=None) -> np.ndarray:
    """Extracts mean SUVR per atlas ROI from a 3D PET SUVR image.

    PET SUVR images (wsuvr_cereg.nii) are 3D — each voxel holds tracer uptake
    normalised by the cerebellar reference region. The masker returns (1, n_rois)
    which is squeezed to a 1D vector of shape (n_rois,).

    Args:
        atlas_file (str): Path to the atlas file (mask).
        pet_file (str): Path to the warped SUVR NIfTI file in MNI space.
        labels_to_keep: Optional set of atlas label integers to restrict extraction.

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

    # Check whether the atlas and PET files share the same affine — equal shapes
    # with different affines means the images are not in the same space, so ROI
    # means would be computed over misaligned voxels.
    if not np.allclose(atlas_img.affine, pet_img.affine, atol=1e-3):
        raise ValueError(
            f"Atlas and PET images must have the same affine. "
            f"Atlas affine:\n{atlas_img.affine}\nPET affine:\n{pet_img.affine}"
        )

    # Optionally restrict atlas to a specific set of labels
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
    # PET images are 3D; fit_transform returns (1, n_rois) which we squeeze to (n_rois,)
    masker = NiftiLabelsMasker(labels_img=atlas_img, standardize=False)

    print("Extracting SUVR...")
    suvr = masker.fit_transform(pet_img).squeeze()

    print("SUVR extraction complete.")
    return suvr


def process_subject_session(args) -> Tuple[str, int, str, str]:
    """Processes a single subject session. Extracts SUVR per ROI and saves it.

    Errors are caught and returned as a status tuple rather than raised, so one
    bad session does not halt the batch.

    Args:
        subject (str): Subject ID.
        ses_num (int): Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_path (Path): Path to the wsuvr_cereg.nii file.
        atlas (str): Atlas name (e.g., 'schaefer400').
        output_dir (Path): Directory where processed data is saved.

    Returns:
        Tuple of (subject, ses_num, status, message); status is "ok" or "failed".
    """
    subject, ses_num, pet_path, atlas, output_dir = args

    atlas_file = Path(ATLAS_TEMPLATES[atlas])

    print(f"--- Processing subject: {subject} ses-0{ses_num} ---")

    try:
        suvr = extract_suvr(atlas_file, pet_path, labels_to_keep=ATLAS_LABELS[atlas])
    except Exception as e:
        print(f"Error processing {pet_path}: {e!s}")
        return (subject, ses_num, "failed", str(e))

    # Check if there is no valid SUVR
    if suvr is None or suvr.size == 0:
        print(f"No valid SUVR extracted for subject {subject} ses-0{ses_num}")
        return (subject, ses_num, "failed", "no valid SUVR extracted")

    if atlas in EXPECTED_ROIS and suvr.shape[0] != EXPECTED_ROIS[atlas]:
        print(f"Unexpected ROI count for {subject} ses-0{ses_num}: got {suvr.shape[0]}, expected {EXPECTED_ROIS[atlas]}. Skipping.")
        return (subject, ses_num, "failed", f"unexpected ROI count: {suvr.shape[0]}")

    # Ensure the directory exists
    output_subdir = output_dir / f"ses-0{ses_num}"
    output_subdir.mkdir(parents=True, exist_ok=True)

    # Save the extracted SUVR as a single-row CSV (1 x n_rois)
    output_path = output_subdir / f"{subject}_ses-0{ses_num}_{atlas}_suvr.csv"
    print(f"Saving SUVR to {output_path}")
    np.savetxt(output_path, suvr.reshape(1, -1), delimiter=",")

    print(f"Processing completed for subject: {subject} ses-0{ses_num}")
    return (subject, ses_num, "ok", str(output_path))


def get_sessions_to_process(output_dir: Path, cohort: str, atlas: str) -> List:
    """Returns (subject, ses_num, pet_path, atlas, output_dir) tuples not yet processed.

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
                        to_process.append((subject, ses_num, pet_path, atlas, output_dir))
                    else:
                        skipped += 1
                except Exception as e:
                    print(f"Could not read existing SUVR for {subject} ses-0{ses_num}: {e}. Re-processing.")
                    to_process.append((subject, ses_num, pet_path, atlas, output_dir))
            else:
                to_process.append((subject, ses_num, pet_path, atlas, output_dir))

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

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    sessions = get_sessions_to_process(output_dir, cohort, atlas)

    if multi:
        with Pool(8) as pool:
            results = pool.map(process_subject_session, sessions)
    else:
        results = [process_subject_session(args) for args in sessions]

    print("Done.")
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

    # Summarise outcomes so silent failures are visible and exit non-zero if any.
    failures = [r for r in all_results if r[2] != "ok"]
    n_ok = len(all_results) - len(failures)
    print(f"\n{n_ok} session(s) succeeded, {len(failures)} failed.")
    if failures:
        print("Failed sessions:")
        for subject, ses_num, _status, message in failures:
            print(f"  {subject} ses-0{ses_num}: {message}")
        sys.exit(1)

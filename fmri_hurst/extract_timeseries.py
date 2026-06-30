import os
from multiprocessing import Pool
from pathlib import Path
from typing import List, Union, Optional
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn.maskers import NiftiLabelsMasker


# Configure paths
COHORTS  = ["bacs", "adni"]          # Options: "adni", "bacs"
SESSIONS = ["1"]                     # Options: "1", "2"
ATLASES  = ["schaefer400", "desikan_killiany"]  # Options: "schaefer400", "desikan_killiany"
MULTI    = True                      # True enables parallel processing
TEST_SUBJECT = None                  # Set to a subject ID to process only that subject or put None

ROOT    = "/home/jagust/rmorse/Desktop/"
PREPROC = ROOT + "hurst_exponent/data/fmri/preproc"  
OUTPUT_DIRECTORY = ROOT + "hurst_exponent/data/{atlas}/native_space/timeseries/"

# SPM prefix per cohort 
COREG = {"bacs": "craf", "adni": "crf"}

# CONN-denoised native 4D BOLD 
BOLD_TEMPLATE = PREPROC + "/{cohort}/{subject}/rest_1/ds84D_{coreg}{subject}.nii.gz"

# Per-subject native-space atlas masks 
ATLAS_TEMPLATES = {
    "schaefer400":      ROOT + "hurst_exponent/data/schaefer400/t1_masks/{cohort}/ses-01/{subject}/{subject}_ses-01_schaefer400_fmrispace.nii.gz",
    "desikan_killiany": PREPROC + "/{cohort}/{subject}/struct_1/reslicedtorest_{subject}_raparc+aseg.nii",
}

# Labels to keep per atlas — None means keep all (e.g. Schaefer400)
# DK = 68 cortical (aparc: 1001-1035, 2001-2035, excluding corpus callosum) + 14 subcortical grey matter (aseg)
DK_LABELS = set([
    10, 11, 12, 13, 17, 18, 26,              # L subcortical: thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens
    49, 50, 51, 52, 53, 54, 58,              # R subcortical
    *range(1001, 1036), *range(2001, 2036),  # cortical (1000/2000=unknown excluded; 1004/2004=corpus callosum not in atlas)
])

ATLAS_LABELS = {"schaefer400": None, "desikan_killiany": DK_LABELS}
EXPECTED_ROIS = {"schaefer400": 400, "desikan_killiany": 82}

# =============================================================================


def extract_timeseries(atlas_file: str, fmri_file: str, labels_to_keep=None) -> Optional[np.ndarray]:
    """Extracts timeseries data from a BOLD image using an atlas mask.

    Args:
        atlas_file (str): Path to the atlas file (mask).
        fmri_file (str): Path to the fMRI preprocessed BOLD image file.

    Returns:
        np.ndarray: Extracted timeseries data, or None if an error occurred.

    Raises:
        FileNotFoundError: If the fMRI or atlas file is not found.
        ValueError: If the mask type is not recognized.
    """
    try:
        if not os.path.exists(fmri_file):
            raise FileNotFoundError(f"BOLD file {fmri_file} not found.")

        if not os.path.exists(atlas_file):
            raise FileNotFoundError(f"Atlas file {atlas_file} not found.")

        # Load the atlas and BOLD file
        atlas_img = nib.load(atlas_file)
        fmri_img = nib.load(fmri_file)

        # Check whether the atlas and BOLD files have the same shape
        if atlas_img.shape[:3] != fmri_img.shape[:3]:
            raise ValueError(f"Atlas and fMRI images must have the same spatial dimensions. "
                           f"Atlas shape: {atlas_img.shape}, fMRI shape: {fmri_img.shape}")

        # Optionally restrict atlas to a specific set of labels
        if labels_to_keep is not None:
            atlas_data = atlas_img.get_fdata().astype(np.int32)
            atlas_data[~np.isin(atlas_data, list(labels_to_keep))] = 0
            atlas_img = nib.Nifti1Image(atlas_data, atlas_img.affine, atlas_img.header)

        # Use NiftiLabelsMasker to extract the timeseries
        masker = NiftiLabelsMasker(labels_img=atlas_img, standardize=False)

        print("Extracting timeseries...")
        timeseries = masker.fit_transform(fmri_img)

        print("Timeseries extraction complete.")
        return timeseries

    except Exception as e:
        print(f"Error processing {fmri_file}: {e!s}")
        return None


def resolve_bold_path(subject: str, cohort: str) -> Path:
    """Builds the CONN-denoised native BOLD path for a subject.

    Args:
        subject (str): Subject ID.
        cohort (str): Cohort name ('bacs' or 'adni').

    Returns:
        Path: Path to the subject's denoised 4D BOLD file.
    """
    return Path(BOLD_TEMPLATE.format(cohort=cohort, subject=subject, coreg=COREG[cohort]))


def process_subject_extract(args):
    """Processes a single subject. Extracts timeseries and saves it.

    Args:
        subject (str): Subject ID.
        ses (str): Timepoint.
        cohort (str): Cohort name (e.g., 'bbhi', 'bbhi senior', 'adni', 'bacs').
        atlas (str): Atlas name (e.g., 'schaefer400', 'desikan_killiany').
        output_dir (str): Directory where processed data and any outputs are saved.
    """
    (
        subject,
        ses,
        cohort,
        atlas,
        output_dir,
    ) = args

    bold_path = resolve_bold_path(subject, cohort)
    atlas_file = Path(ATLAS_TEMPLATES[atlas].format(cohort=cohort, subject=subject))

    print(f"--- Processing subject: {subject} ({cohort}, {atlas}) ---")

    if not atlas_file.exists():
        print(f"[skip] {subject}: missing {atlas} mask {atlas_file}")
        return

    timeseries = extract_timeseries(atlas_file, bold_path, labels_to_keep=ATLAS_LABELS[atlas])

    # Check if there is no valid timeseries
    if timeseries is None or timeseries.size == 0:
        print(f"No valid timeseries extracted for subject {subject}")
        return

    if atlas in EXPECTED_ROIS and timeseries.shape[1] != EXPECTED_ROIS[atlas]:
        print(f"Unexpected ROI count for {subject}: got {timeseries.shape[1]}, expected {EXPECTED_ROIS[atlas]}. Skipping.")
        return

    # Ensure the directory exists
    output_subdir = output_dir / f"ses-0{ses}"
    output_subdir.mkdir(parents=True, exist_ok=True)

    # Save the extracted timeseries
    timeseries_output_path = output_subdir / f"{subject}_ses-0{ses}_{atlas}_timeseries.csv"
    print(f"Saving extracted timeseries to {timeseries_output_path}")
    np.savetxt(timeseries_output_path, timeseries, delimiter=",")

    print(f"Processing completed for subject: {subject}")


def get_subjects_to_process(output_directory: Path, ses: str, cohort: str, atlas: str) -> List[str]:
    """List subjects with a denoised BOLD whose timeseries isn't already extracted.

    Subjects are discovered by globbing the CONN-denoised 4D files present on disk, so
    unprocessed or coreg-excluded subjects are skipped. A subject is re-processed if 
    its existing CSV has the wrong ROI count.

    Args:
        output_directory (Path): Directory where timeseries CSVs are saved.
        ses (str): Timepoint.
        cohort (str): Cohort name ('bacs' or 'adni').
        atlas (str): Atlas name ('schaefer400' or 'desikan_killiany').

    Returns:
        List[str]: Subject IDs to process.
    """
    cohort_dir = Path(PREPROC) / cohort
    prefix = f"ds84D_{COREG[cohort]}"
    subjects = sorted(f.parents[1].name for f in cohort_dir.glob(f"*/rest_1/{prefix}*.nii.gz"))
    print(f"{cohort}: {len(subjects)} denoised subject(s) found")

    subjects_to_process = []
    for subject in subjects:
        output_file_path = output_directory / f"ses-0{ses}" / f"{subject}_ses-0{ses}_{atlas}_timeseries.csv"
        if not output_file_path.exists():
            subjects_to_process.append(subject)
            continue
        try:
            existing = pd.read_csv(output_file_path, header=None, nrows=1)
            if atlas in EXPECTED_ROIS and existing.shape[1] != EXPECTED_ROIS[atlas]:
                print(f"Re-processing {subject}: existing timeseries has {existing.shape[1]} ROIs, expected {EXPECTED_ROIS[atlas]}.")
                subjects_to_process.append(subject)
        except Exception as e:
            print(f"Could not read existing timeseries for {subject}: {e}. Re-processing.")
            subjects_to_process.append(subject)

    print(f"  {len(subjects_to_process)} subject(s) to process for {atlas}")
    return subjects_to_process


def main(
    ses: str,
    cohort: str,
    atlas: str,
    output_dir: Union[str, Path],
    multi: bool = False,
):
    """Processes one cohort/atlas/session's timeseries, sequentially or in parallel.

    Args:
        ses (str): Timepoint.
        cohort (str): Cohort name ('bacs' or 'adni').
        atlas (str): Atlas name ('schaefer400' or 'desikan_killiany').
        output_dir (Union[str, Path]): Path where processed data will be output.
        multi (bool): If True, enables parallel processing using multiprocessing. Defaults to False.
    """
    output_dir = Path(output_dir)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    if TEST_SUBJECT is not None:
        if not resolve_bold_path(TEST_SUBJECT, cohort).exists():
            print(f"Test subject {TEST_SUBJECT} has no BOLD file for {cohort} ses-0{ses}; skipping.")
            return
        print(f"TEST MODE: processing only {TEST_SUBJECT}.")
        subjects = [TEST_SUBJECT]
        multi = False
    else:
        subjects = get_subjects_to_process(output_dir, ses, cohort, atlas)

    args = [
        (subject, ses, cohort, atlas, output_dir)
        for subject in subjects
    ]

    if multi:
        with Pool(4) as pool:
            pool.map(process_subject_extract, args)
    else:
        for arg in args:
            process_subject_extract(arg)

    print("Done.")


if __name__ == "__main__":
    for ses in SESSIONS:
        for cohort in COHORTS:
            for atlas in ATLASES:
                print("-------------------------")
                print(f"Processing {cohort} ses-0{ses} {atlas}")
                print("-------------------------")

                main(
                    ses=ses,
                    cohort=cohort,
                    atlas=atlas,
                    output_dir=Path(OUTPUT_DIRECTORY.format(atlas=atlas)),
                    multi=MULTI,
                )

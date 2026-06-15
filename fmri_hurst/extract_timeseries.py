import os
from multiprocessing import Pool
from pathlib import Path
from typing import List, Union, Optional
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn.maskers import NiftiLabelsMasker


# Configure paths
COHORTS  = ["adni", "bacs"]          # Options: "bbhi", "bbhi senior", "adni", "bacs"
SESSIONS = ["1"]                     # Options: "1", "2"
ATLAS    = "desikan_killiany"        # Options: "schaefer100", "schaefer400", "desikan_killiany"
MULTI    = True                      # True enables parallel processing
TEST_SUBJECT = None                  # Set to a subject ID to process only that subject or put None

BBHI_ROOT  = "/home/rachel/Desktop/"
OTHER_ROOT = "/home/jagust/rmorse/Desktop/"
ROOT = BBHI_ROOT if os.path.exists(BBHI_ROOT) else OTHER_ROOT
OUTPUT_DIRECTORY = ROOT + "hurst_exponent/data/{atlas}/mni_space/timeseries/"

# Automatically gathers the rest
SUBJECT_CSVS = {
    "bbhi":        Path(BBHI_ROOT + "data/superager.csv"),
    "bbhi senior": Path(BBHI_ROOT + "data/superager.csv"),
    "adni":        None,  # subjects found through BOLD files in root directory
    "bacs":        None,
}

ROOT_DIRECTORIES = {
    "bbhi": {
        "1": Path("/pool/guttmann/institut/BBHI/MRI/processed_data/resting_preproc_fs6-recon"),
        "2": Path("/pool/guttmann/institut/BBHI/MRI/processed_data/resting_preproc_fs6-recon_tp2"),
    },
    "bbhi senior": {
        "1": Path("/pool/guttmann/institut/UB/Superagers/MRI/resting_preproc_fs6-recon"),
        "2": Path("/pool/guttmann/institut/UB/Superagers/MRI/resting_preproc_fs6-recon"),
    },
    "adni": {
        "1": Path("/home/jagust/ziontzja/rsfmri_networks/ADNI_sample/data/ADNI"),
    },
    "bacs": {
        "1": Path(ROOT + "hurst_exponent/data/fmri/smoothed_8mm"),
    },
}

# {root}, {subject}, {ses} are substituted at runtime; only used for cohorts in COHORTS_WITH_SCRUBBING
BOLD_SCRUBBED_TEMPLATES = {
    "bbhi": {
        "1": "{root}/{subject}/MNI_2mm/{subject}_ses-0{ses}_run-01_rest_bold_ap_MNI-space_scrubbed-interp-05.nii.gz",
        "2": "{root}/{subject}/MNI_2mm/{subject}_ses-0{ses}_run-01_rest_bold_ap_MNI-space_scrubbed-interp-05.nii.gz",
    },
    "bbhi senior": {
        "1": "{root}/{subject}/ses-0{ses}/MNI_2mm/{subject}_ses-0{ses}_run-01_rest_bold_ap_MNI-space_scrubbed-interp-05.nii.gz",
        "2": "{root}/{subject}/ses-0{ses}/MNI_2mm/{subject}_ses-0{ses}_run-01_rest_bold_ap_MNI-space_scrubbed_0.5.nii.gz",
    },
}

BOLD_UNSCRUBBED_TEMPLATES = {
    "bbhi": {
        "1": "{root}/{subject}/MNI_2mm/{subject}_ses-0{ses}_run-01_rest_bold_ap_MNI-space.nii.gz",
        "2": "{root}/{subject}/MNI_2mm/{subject}_ses-0{ses}_run-01_rest_bold_ap_MNI-space.nii.gz",
    },
    "bbhi senior": {
        "1": "{root}/{subject}/ses-0{ses}/MNI_2mm/{subject}_ses-0{ses}_run-01_rest_bold_ap_MNI-space.nii.gz",
        "2": "{root}/{subject}/ses-0{ses}/MNI_2mm/{subject}_ses-0{ses}_run-01_rest_bold_ap_MNI-space.nii.gz",
    },
    "adni": {
        "1": "{root}/{subject}/rest_1/ds4D_wcrADNI{subject}.nii",
    },
    "bacs": {
        "1": "{root}/ds84D_wcraf{subject}.nii",
    },
}

# Used to discover subjects for cohorts without a CSV by globbing the root directory
BOLD_GLOB_PATTERNS = {
    "adni": "*/rest_1/ds4D_wcrADNI*.nii",
    "bacs": "ds84D_wcraf*.nii",
}

BOLD_SUBJECT_PREFIXES = {
    "adni": "ds4D_wcrADNI",
    "bacs": "ds84D_wcraf",
}

FD_FILE_TEMPLATES = {
    "bbhi":        "{root}/{subject}/MNI_2mm/framewise_displ.txt",
    "bbhi senior": "{root}/{subject}/ses-0{ses}/MNI_2mm/framewise_displ.txt",
    "adni":        "",
    "bacs":        "",
}

# Fixed MNI-space atlas files — single path per atlas, no per-subject substitution
ATLAS_TEMPLATES = {
    "schaefer100":      ROOT + "hurst_exponent/atlases/Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii",
    "schaefer400":      ROOT + "hurst_exponent/atlases/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii",
    "desikan_killiany": ROOT + "hurst_exponent/atlases/MNI152_DesikanKilliany_aparc+aseg.nii",
}

# Labels to keep per atlas — None means keep all (e.g. Schaefer400)
# DK = 68 cortical (aparc: 1001-1035, 2001-2035, excluding corpus callosum) + 14 subcortical grey matter (aseg)
DK_LABELS = set([
    10, 11, 12, 13, 17, 18, 26,              # L subcortical: thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens
    49, 50, 51, 52, 53, 54, 58,              # R subcortical
    *range(1001, 1036), *range(2001, 2036),  # cortical (1000/2000=unknown excluded; 1004/2004=corpus callosum not in atlas)
])

ATLAS_LABELS = {
    "schaefer100":      None,
    "schaefer400":      None,
    "desikan_killiany": DK_LABELS,
}

EXPECTED_ROIS = {
    "schaefer100":      100,
    "schaefer400":      400,
    "desikan_killiany": 82,
}

# Cohorts that use scrubbed BOLD data; all others skip scrubbing
COHORTS_WITH_SCRUBBING = {"bbhi", "bbhi senior"}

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


def resolve_bold_path(subject: str, ses: str, cohort: str) -> Path:
    """Builds the BOLD file path for a subject, preferring scrubbed data if available.

    Args:
        subject (str): Subject ID.
        ses (str): Timepoint.
        cohort (str): Cohort name (e.g., 'bbhi', 'bbhi senior', 'adni', 'bacs').

    Returns:
        Path: Path to the subject's BOLD file.
    """
    root_directory = ROOT_DIRECTORIES[cohort][ses]

    if cohort in COHORTS_WITH_SCRUBBING:
        scrubbed_tmpl = BOLD_SCRUBBED_TEMPLATES[cohort][ses]
        unscrubbed_tmpl = BOLD_UNSCRUBBED_TEMPLATES[cohort][ses]
        bold_path = Path(scrubbed_tmpl.format(root=root_directory, subject=subject, ses=ses))
        if not bold_path.exists():
            bold_path = Path(unscrubbed_tmpl.format(root=root_directory, subject=subject, ses=ses))
    else:
        unscrubbed_tmpl = BOLD_UNSCRUBBED_TEMPLATES[cohort][ses]
        bold_path = Path(unscrubbed_tmpl.format(root=root_directory, subject=subject, ses=ses))

    return bold_path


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

    bold_path = resolve_bold_path(subject, ses, cohort)
    atlas_file = Path(ATLAS_TEMPLATES[atlas])

    print(f"--- Processing subject: {subject} ---")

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


def exclude_subjects_framewise_displ(subject, fd_file):
    """Check if the subject has excessive motion (>30% of frames exceeding 0.5 mm).

    Args:
        subject (str): Subject ID.
        fd_file (Path): Path to the framewise displacement file.

    Returns:
        bool: True if the subject should be excluded due to excessive motion, False otherwise.
    """
    try:
        fd_values = pd.read_csv(fd_file, header=None).iloc[:, 0]
        fd_values = pd.to_numeric(fd_values, errors='coerce').fillna(0)
        high_motion_percentage = (fd_values > 0.5).mean() * 100

        if high_motion_percentage > 30:
            print(f"Excluding {subject} due to excessive motion: {high_motion_percentage:.2f}% of frames > 0.5mm")
            return True
    except Exception as e:
        print(f"Error reading FD file for {subject}: {str(e)}")

    return False


def get_subjects_to_process(output_directory: Path, ses: str, cohort: str, atlas: str) -> List[str]:
    """Generate a list of subjects to process based on whether they have
    BOLD data and a timeseries file already generated. For cohorts with scrubbing,
    also excludes subjects with excessive motion (>30% of frames exceeding 0.5 mm).

    Args:
        output_directory (Path): Path to the output directory where timeseries data is saved.
        ses (str): Timepoint.
        cohort (str): Cohort name (e.g., 'bbhi', 'bbhi senior', 'adni', 'bacs').
        atlas (str): Atlas name (e.g., 'schaefer200', 'schaefer400', 'desikan_killiany').

    Returns:
        List[str]: List of subject IDs to process.
    """
    subjects_to_process = []
    subjects_excluded_motion = []
    subjects_excluded_no_bold = []

    root_directory = ROOT_DIRECTORIES[cohort][ses]
    subject_csv = SUBJECT_CSVS[cohort]
    atlas_file_template = ATLAS_TEMPLATES[atlas]

    print(f"Root directory: {root_directory}")
    print(f"Root directory exists: {root_directory.exists()}")
    print(f"Atlas file: {atlas_file_template}")

    # Check atlas file once before processing any subjects
    if not atlas_file_template:
        print(f"No atlas template configured for atlas '{atlas}'.")
        return []
    if not Path(atlas_file_template).exists():
        print(f"Atlas file not found: {atlas_file_template}")
        return []

    # Iterate over all possible subject directories
    if subject_csv is None:
        # Discover subjects by scanning the root directory for matching BOLD files
        glob_pattern = BOLD_GLOB_PATTERNS[cohort].format(ses=ses)
        prefix = BOLD_SUBJECT_PREFIXES[cohort]
        subjects = [f.stem[len(prefix):] for f in sorted(root_directory.glob(glob_pattern))]
        print(f"Glob pattern: {root_directory / glob_pattern}")
        print(f"Subjects found via glob: {len(subjects)} — {subjects[:5]}{'...' if len(subjects) > 5 else ''}")
    else:
        subjects_df = pd.read_csv(subject_csv)

        if "id" not in subjects_df.columns:
            print("Error: 'id' column not found in CSV file.")
            return []

        # Add sub- prefix to subject IDs
        subjects_df["id_rewritten"] = [f"sub-{subject}" for subject in subjects_df["id"].tolist()]

        # Include subjects who were older than 60 at baseline (only for BBHI), regardless of timepoint
        subjects = subjects_df.loc[subjects_df["w1_age"] > 60, "id_rewritten"].tolist()

    for subject in subjects:
        if cohort in COHORTS_WITH_SCRUBBING:
            # Only keep subjects that belong to the current cohort by ID convention
            try:
                subject_num = int(subject.split("-")[1])
            except (IndexError, ValueError):
                print(f"Skipping {subject}: could not parse numeric ID")
                continue
            subject_cohort = "bbhi" if subject_num > 6000 else "bbhi senior"
            if subject_cohort != cohort:
                continue

        scrubbed_tmpl = BOLD_SCRUBBED_TEMPLATES[cohort][ses] if cohort in COHORTS_WITH_SCRUBBING else ""
        unscrubbed_tmpl = BOLD_UNSCRUBBED_TEMPLATES[cohort][ses]

        scrubbed_data = (
            Path(scrubbed_tmpl.format(root=root_directory, subject=subject, ses=ses))
            if scrubbed_tmpl else None
        )
        unscrubbed_file = (
            Path(unscrubbed_tmpl.format(root=root_directory, subject=subject, ses=ses))
            if unscrubbed_tmpl else None
        )

        bold_file_exists = (
            (scrubbed_data is not None and scrubbed_data.exists()) or
            (unscrubbed_file is not None and unscrubbed_file.exists())
        )

        # Track subjects with no bold file
        if not bold_file_exists:
            subjects_excluded_no_bold.append(subject)
            continue

        # If FWD file exists, check motion criteria (scrubbing cohorts only)
        if cohort in COHORTS_WITH_SCRUBBING:
            fd_tmpl = FD_FILE_TEMPLATES[cohort]
            fd_file = Path(fd_tmpl.format(root=root_directory, subject=subject, ses=ses))

            if fd_file.exists():
                if exclude_subjects_framewise_displ(subject, fd_file):
                    subjects_excluded_motion.append(subject)
                    continue
            elif cohort == "bbhi senior" and ses == "2":
                print(f"FD file not found for {subject} ses-{ses}. Skipping.")
                continue

        # Now create the output directory and check if output file exists
        output_file_path = output_directory / f"ses-0{ses}" / f"{subject}_ses-0{ses}_{atlas}_timeseries.csv"

        if output_file_path.exists():
            try:
                existing = pd.read_csv(output_file_path, header=None, nrows=1)
                if atlas in EXPECTED_ROIS and existing.shape[1] != EXPECTED_ROIS[atlas]:
                    print(f"Re-processing {subject}: existing timeseries has {existing.shape[1]} ROIs, expected {EXPECTED_ROIS[atlas]}.")
                    subjects_to_process.append(subject)
            except Exception as e:
                print(f"Could not read existing timeseries for {subject}: {e}. Re-processing.")
                subjects_to_process.append(subject)
        else:
            subjects_to_process.append(subject)

    print(f"Number of subjects to process: {len(subjects_to_process)}")
    print(f"Number of subjects excluded due to no bold file: {len(subjects_excluded_no_bold)}")
    print(f"Number of subjects excluded due to excessive motion: {len(subjects_excluded_motion)}")
    return subjects_to_process


def main(
    ses: str,
    cohort: str,
    atlas: str,
    output_dir: Union[str, Path],
    multi: bool = False,
):
    """This function defines session timepoints, data directories, and processes
    subjects' timeseries data either sequentially or in parallel based on the multi flag.

    Args:
        ses (str): Timepoint.
        cohort (str): Cohort name (e.g., 'bbhi', 'bbhi senior', 'adni', 'bacs').
        atlas (str): Atlas name (e.g., 'schaefer400', 'desikan_killiany').
        output_dir (Union[str, Path]): Path where processed data will be output.
        multi (bool): If True, enables parallel processing using multiprocessing. Defaults to False.
    """
    output_dir = Path(output_dir)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    if TEST_SUBJECT is not None:
        if not resolve_bold_path(TEST_SUBJECT, ses, cohort).exists():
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
            print("-------------------------")
            print(f"Processing {cohort} ses-0{ses}")
            print("-------------------------")

            main(
                ses=ses,
                cohort=cohort,
                atlas=ATLAS,
                output_dir=Path(OUTPUT_DIRECTORY.format(atlas=ATLAS)),
                multi=MULTI,
            )

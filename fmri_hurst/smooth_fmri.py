import os
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

# Configure
COHORTS         = ["bacs"]   # Options: "bacs" (rs_fMRI data for the CONN re-run)
SESSIONS        = ["1"]      # rest_1 only
FWHM            = 8          # smoothing kernel FWHM in mm (lab smooth_MNI_rest.m used 4)
MATCH_THRESHOLD = 90         # days: matched PET<->fMRI window (matches pet_suvr pipeline)
TEST_SUBJECT    = None      # Set to a subject ID to smooth one test subject only, or None
MULTI           = True
N_WORKERS       = 6

BBHI_ROOT  = "/home/rachel/Desktop/"
OTHER_ROOT = "/home/jagust/rmorse/Desktop/"
ROOT = BBHI_ROOT if os.path.exists(BBHI_ROOT) else OTHER_ROOT

# New folder in this repo's data dir for the smoothed fMRI output
OUTPUT_DIR = Path(ROOT) / "hurst_exponent" / "data" / "fmri" / f"smoothed_{FWHM}mm"

# SPM12 install to put on the MATLAB path 
SPM_PATH = Path("/home/jagust/ziontzja/matlab/spm12")

# Normalized unsmoothed 4D preprocessed images in MNI space 4D_wcraf 
SOURCE_TEMPLATES = {
    "bacs": "/home/jagust/rs_fMRI/data/{subject}/rest_{ses}/4D_wcraf{subject}.nii",
}

# Import the matched-subject lookup from the PET pipeline 
sys.path.insert(0, str(Path(ROOT) / "hurst_exponent" / "pet_suvr"))
from find_paired_subjects import get_subjects_with_pet_sessions


def get_subjects(cohort: str, ses: str) -> list:
    """Return matched subject IDs that have the source fMRI data.

    Args:
        cohort (str): Cohort name (e.g., 'bacs').
        ses (str): Session number (e.g., '1').

    Returns:
        list: Subject IDs with both a matched PET session and fMRI image.
    """
    matched = [subj for subj, _ in get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)]

    if TEST_SUBJECT is not None:
        matched = [subj for subj in matched if subj == TEST_SUBJECT]

    subjects = []
    for subj in matched:
        src = Path(SOURCE_TEMPLATES[cohort].format(subject=subj, ses=ses))
        if src.exists():
            subjects.append(subj)
        else:
            print(f"  Missing source fMRI image for {subj}: {src}")
    return subjects


def process_subject(args):
    """Smooth one subject's 4D image to FWHM mm with SPM, saving to OUTPUT_DIR.

    Args:
        args (tuple): Contains:
            subject (str): Subject ID.
            ses (str): Session number (e.g., '1').
            cohort (str): Cohort name (e.g., 'bacs').
            output_dir (Path): Directory where the smoothed EPI is written.
    """
    subject, ses, cohort, output_dir = args

    src       = Path(SOURCE_TEMPLATES[cohort].format(subject=subject, ses=ses))
    work_file = output_dir / f"4D_wcraf{subject}.nii"         # writable copy SPM smooths in place
    out_file  = output_dir / f"s{FWHM}4D_wcraf{subject}.nii"  # SPM prepends the 's{FWHM}' prefix

    # Skip if already smoothed
    if out_file.exists() and out_file.stat().st_size > 0:
        print(f"  Skipping {subject} (already done)")
        return

    if not src.exists():
        print(f"  ERROR {subject}: source not found {src}")
        return

    print(f"  Processing {subject}...")

    # SPM writes the smoothed file beside its input, and the source dir is read-only, so
    # copy the 4D EPI into the writable output dir first and smooth there.
    shutil.copyfile(src, work_file)

    fwhm = str(FWHM)
    matlab_cmd = (
        "addpath('" + str(SPM_PATH) + "'); "
        "spm('defaults','fmri'); spm_jobman('initcfg'); "
        "frames = cellstr(spm_select('expand','" + str(work_file) + "')); "
        "matlabbatch{1}.spm.spatial.smooth.data = frames; "
        "matlabbatch{1}.spm.spatial.smooth.fwhm = [" + fwhm + " " + fwhm + " " + fwhm + "]; "
        "matlabbatch{1}.spm.spatial.smooth.dtype = 0; "
        "matlabbatch{1}.spm.spatial.smooth.im = 0; "
        "matlabbatch{1}.spm.spatial.smooth.prefix = 's" + fwhm + "'; "
        "spm_jobman('run',matlabbatch);"
    )

    result = subprocess.run(['matlab', '-nodisplay', '-nosplash', '-batch', matlab_cmd])

    if result.returncode != 0 or not out_file.exists():
        print(f"  ERROR for {subject} (see output above)")
    else:
        print(f"  Saved {out_file.name}")

    # Drop the unsmoothed copy to keep storage to one file per subject.
    if work_file.exists():
        work_file.unlink()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    for cohort in COHORTS:
        for ses in SESSIONS:
            print(f"\n=== Cohort: {cohort}, Session: {ses} ===")
            print(f"OUTPUT_DIR: {OUTPUT_DIR}")

            subjects = get_subjects(cohort, ses)
            total += len(subjects)
            print(f"Subjects to smooth: {len(subjects)}")

            args = [(subject, ses, cohort, OUTPUT_DIR) for subject in subjects]

            if MULTI:
                with Pool(N_WORKERS) as pool:
                    pool.map(process_subject, args)
            else:
                for arg in args:
                    process_subject(arg)

    # Count subjects with a non-empty smoothed output (done this run or previously).
    done = sum(
        1 for f in OUTPUT_DIR.glob(f"s{FWHM}4D_wcraf*.nii") if f.stat().st_size > 0
    )
    print(f"\nDone smoothing! {done} of {total} subjects smoothed.")


if __name__ == "__main__":
    main()

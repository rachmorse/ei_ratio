import subprocess
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

# Configure
COHORTS      = ["bacs", "adni"]
SESSIONS     = ["1"]      # rest_1 only
FWHM         = 8          # smoothing kernel FWHM in mm
TEST_SUBJECT = None       # Set to a subject ID to smooth one test subject only or None
MULTI        = True
N_WORKERS    = 6

ROOT = "/home/jagust/rmorse/Desktop/"

# SPM12 install to put on the MATLAB path
SPM_PATH = Path("/home/jagust/ziontzja/matlab/spm12")

# Native 4D preprocessed images from run_preproc.py (BACS craf / ADNI crf).
# Smoothed output ('s{FWHM}' prefix) is written beside each source in its rest_1 folder.
SOURCE_TEMPLATES = {
    "bacs": ROOT + "hurst_exponent/data/fmri/preproc/bacs/{subject}/rest_1/4D_craf{subject}.nii",
    "adni": ROOT + "hurst_exponent/data/fmri/preproc/adni/{subject}/rest_1/4D_crf{subject}.nii",
}


def get_subjects(cohort: str) -> list:
    """Return subjects with a preprocessed 4D file from the 
    run_preproc.py output.
    
    Args:
        cohort (str): Cohort name (e.g., 'bacs').

    Returns:
        list: Subject IDs with a source 4D in this cohort.
    """
    head, _, tail = SOURCE_TEMPLATES[cohort].partition("{subject}")
    prefix = tail.split("{subject}")[0]                 # e.g. '/rest_1/4D_craf'
    subjects = sorted(
        f.parents[1].name for f in Path(head).glob("*" + prefix + "*.nii")
    )
    if TEST_SUBJECT is not None:
        subjects = [s for s in subjects if s == TEST_SUBJECT]
    return subjects


def process_subject(args):
    """Smooth one subject's 4D to FWHM mm with SPM, writing 's{FWHM}...' beside
    the source in its rest_1 folder.

    Args:
        args (tuple): (subject, ses, cohort).
    """
    subject, ses, cohort = args

    src      = Path(SOURCE_TEMPLATES[cohort].format(subject=subject, ses=ses))
    out_file = src.parent / f"s{FWHM}{src.name}"   # SPM prepends 's{FWHM}', written beside src

    # Skip if already smoothed
    if out_file.exists() and out_file.stat().st_size > 0:
        print(f"  Skipping {subject} (already done)")
        return "skipped"

    if not src.exists():
        print(f"  ERROR {subject}: source not found {src}")
        return "error"

    print(f"  Processing {subject}...")

    # SPM writes the smoothed file beside its input; the source lives in rest_1,
    # so smooth it in place (the source 4D is untouched, a new s{FWHM} file is made)
    fwhm = str(FWHM)
    matlab_cmd = (
        "addpath('" + str(SPM_PATH) + "'); "
        "spm('defaults','fmri'); spm_jobman('initcfg'); "
        "frames = cellstr(spm_select('expand','" + str(src) + "')); "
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
        return "error"
    print(f"  Saved {out_file}")
    return "smoothed"


def main():
    results = Counter()
    for cohort in COHORTS:
        for ses in SESSIONS:
            print(f"\n=== Cohort: {cohort}, Session: {ses} ===")

            subjects = get_subjects(cohort)
            print(f"Subjects found: {len(subjects)}")

            args = [(subject, ses, cohort) for subject in subjects]

            if MULTI:
                with Pool(N_WORKERS) as pool:
                    results.update(pool.map(process_subject, args))
            else:
                results.update(process_subject(arg) for arg in args)

    # Per-run breakdown 
    print(
        f"\nDone! smoothed {results['smoothed']} this run, "
        f"skipped {results['skipped']} (already done), "
        f"errors {results['error']}."
    )


if __name__ == "__main__":
    main()

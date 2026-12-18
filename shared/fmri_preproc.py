"""Acquisition settings of each cohort's resting state fMRI and the paths of each subject's preprocessing files."""

from pathlib import Path

from config import COREG_PREFIX, PREPROC_DIR

# Repetition time (s), slices, volumes, and whether slice-time correction runs. ADNI skips it because of the low TR
ACQUISITION = {
    "bacs": {"tr": 1.067, "n_slices": 60, "n_vols": 300, "do_stc": True},
    "adni": {"tr": 0.607, "n_slices": 64, "n_vols": 976, "do_stc": False},
}


def preproc_path(template: str, cohort: str, subject: str, **fields: int) -> Path:
    """Fills in a template of a file inside PREPROC_DIR for one subject.

    Args:
        template: Template from config.py (e.g., PREPROC_BOLD).
        cohort: Cohort name ('bacs' or 'adni').
        subject: Subject ID.
        **fields: Other fields the template needs (e.g., tissue=1 for TISSUE_MAP).

    Returns:
        Path to the file.
    """
    return PREPROC_DIR / template.format(cohort=cohort, subject=subject, coreg=COREG_PREFIX[cohort], **fields)

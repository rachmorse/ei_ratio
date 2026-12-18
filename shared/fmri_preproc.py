"""SPM file prefix of each cohort and the paths of each subject's preprocessing files."""

from pathlib import Path

from config import ACQUISITION, PREPROC_DIR

# Prefix of the coregistered frames. SPM adds a letter at each step (f raw, a slice timing, r realign, c coreg)
COREG_PREFIX = {cohort: "cr" + ("a" if acq["do_stc"] else "") + "f" for cohort, acq in ACQUISITION.items()}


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

"""Build the subject manifest for the native-space CONN denoising run with the
inputs CONN needs for a denoising-only project.

Inputs recorded per subject:
    functional      s8 native 8 mm smoothed 4D BOLD (smooth_fmri.py output)
    unsmoothed      native 4D BOLD before smoothing (WM/CSF aCompCor source)
    structural      native T1 (struct_1/<subj>_rnu.nii)
    grey/white/csf  native tissue maps (struct_1/c1|c2|c3<subj>_rnu.nii)
    motion          SPM realignment params (rest_1/rp_4D_<coreg><subj>.txt)
    rt              repetition time (cohort constant)

Run with:
    python conn_setup/build_denoise_manifest.py
"""

import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ACQUISITION,
    COHORTS,
    CONN_MANIFEST,
    DENOISED_BOLD,
    MOTION_PARAMS,
    PREPROC_BOLD,
    PREPROC_DIR,
    SMOOTHED_BOLD,
    T1,
    TISSUE_MAP,
)
from shared.fmri_preproc import preproc_path
from shared.log_utils import run_log_path, setup_logging

# Configure
DEBUG = False  # Show debug messages

logger = logging.getLogger(__name__)


def subject_row(cohort: str, subject: str) -> dict[str, Any]:
    """Resolve the native CONN inputs for one subject into a manifest row.

    Args:
        cohort: Cohort name, 'bacs' or 'adni'.
        subject: Subject ID.

    Returns:
        One manifest row with input paths, RT, output path, and existence
            flags.
    """
    functional = preproc_path(SMOOTHED_BOLD, cohort, subject)
    unsmoothed = preproc_path(PREPROC_BOLD, cohort, subject)  # for WM/CSF aCompCor
    structural = preproc_path(T1, cohort, subject)
    grey = preproc_path(TISSUE_MAP, cohort, subject, tissue=1)
    white = preproc_path(TISSUE_MAP, cohort, subject, tissue=2)
    csf = preproc_path(TISSUE_MAP, cohort, subject, tissue=3)
    motion = preproc_path(MOTION_PARAMS, cohort, subject)
    out_ds8 = preproc_path(DENOISED_BOLD, cohort, subject)

    inputs = [functional, unsmoothed, structural, grey, white, csf, motion]
    return {
        "subject": subject,
        "cohort": cohort,
        "rt": ACQUISITION[cohort]["tr"],
        "functional": str(functional),
        "unsmoothed": str(unsmoothed),
        "structural": str(structural),
        "grey": str(grey),
        "white": str(white),
        "csf": str(csf),
        "motion": str(motion),
        "out_ds8": str(out_ds8),
        "functional_exists": functional.exists(),
        "all_inputs_exist": all(p.exists() for p in inputs),
    }


def main() -> None:
    """Write the manifest CSV and print a per-cohort readiness summary."""
    setup_logging(run_log_path(__file__, "build_denoise_manifest", None), DEBUG)

    rows = []
    for cohort in COHORTS:
        cohort_dir = PREPROC_DIR / cohort
        if not cohort_dir.exists():
            logger.warning(f"{cohort_dir} not found, skipping")
            continue
        for subj_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
            rows.append(subject_row(cohort, subj_dir.name))

    manifest = pd.DataFrame(rows)
    CONN_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(CONN_MANIFEST, index=False)

    n = len(manifest)
    n_func = int(manifest["functional_exists"].sum())
    n_ready = int(manifest["all_inputs_exist"].sum())
    by_cohort = manifest["cohort"].value_counts().to_dict()
    print(f"Subjects: {n}  ({by_cohort})")
    print(f"  s8 functional present: {n_func}/{n}")
    print(f"  all inputs present:    {n_ready}/{n} (runnable now)")
    print(f"Saved -> {CONN_MANIFEST}")


if __name__ == "__main__":
    main()

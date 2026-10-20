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

from pathlib import Path

import pandas as pd

REPO    = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
PREPROC = REPO / "data" / "fmri" / "preproc"
OUT_CSV = REPO / "conn_setup" / "conn_denoise_manifest.csv"

# Per-cohort acquisition and filename conventions
COHORTS = {
    "bacs": {"rt": 1.067, "coreg": "craf"},
    "adni": {"rt": 0.607, "coreg": "crf"},
}


def subject_row(cohort: str, subject: str) -> dict:
    """Resolve the native CONN inputs for one subject into a manifest row.

    Args:
        cohort (str): Cohort name, 'bacs' or 'adni'.
        subject (str): Subject ID.

    Returns:
        dict: One manifest row with input paths, RT, output path, and existence
            flags.
    """
    c        = COHORTS[cohort]
    coreg    = c["coreg"]
    subj_dir = PREPROC / cohort / subject
    rest     = subj_dir / "rest_1"
    struct   = subj_dir / "struct_1"

    functional = rest / f"s84D_{coreg}{subject}.nii.gz"   # 8 mm native smoothed
    unsmoothed = rest / f"4D_{coreg}{subject}.nii.gz"      # native, for WM/CSF aCompCor
    structural = struct / f"{subject}_rnu.nii"
    grey       = struct / f"c1{subject}_rnu.nii"
    white      = struct / f"c2{subject}_rnu.nii"
    csf        = struct / f"c3{subject}_rnu.nii"
    motion     = rest / f"rp_4D_{coreg}{subject}.txt"
    # Denoised output, written beside the source
    out_ds8    = rest / f"ds84D_{coreg}{subject}.nii.gz"

    inputs = [functional, unsmoothed, structural, grey, white, csf, motion]
    return {
        "subject":           subject,
        "cohort":            cohort,
        "rt":                c["rt"],
        "functional":        str(functional),
        "unsmoothed":        str(unsmoothed),
        "structural":        str(structural),
        "grey":              str(grey),
        "white":             str(white),
        "csf":               str(csf),
        "motion":            str(motion),
        "out_ds8":           str(out_ds8),
        "functional_exists": functional.exists(),
        "all_inputs_exist":  all(p.exists() for p in inputs),
    }


def main() -> None:
    """Write the manifest CSV and print a per-cohort readiness summary."""
    rows = []
    for cohort in COHORTS:
        cohort_dir = PREPROC / cohort
        if not cohort_dir.exists():
            print(f"WARNING: {cohort_dir} not found, skipping")
            continue
        for subj_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
            rows.append(subject_row(cohort, subj_dir.name))

    manifest = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUT_CSV, index=False)

    n         = len(manifest)
    n_func    = int(manifest["functional_exists"].sum())
    n_ready   = int(manifest["all_inputs_exist"].sum())
    by_cohort = manifest["cohort"].value_counts().to_dict()
    print(f"Subjects: {n}  ({by_cohort})")
    print(f"  s8 functional present: {n_func}/{n}")
    print(f"  all inputs present:    {n_ready}/{n} (runnable now)")
    print(f"Saved -> {OUT_CSV}")


if __name__ == "__main__":
    main()

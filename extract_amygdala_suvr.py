"""Extracts left and right amygdala tau SUVR and annual change, appended to compiled_dataset.csv.

Run compile_dataset.py first. The amygdala Hurst value already lives in the DK outputs, so only
its tau SUVR is extracted here. 
"""

import sys
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "pet_suvr"))
sys.path.insert(0, str(REPO_ROOT / "preproc_fmri"))

from meta_temporal_roi import (
    DATA_DIR, DATASET, COHORTS, MATCH_THRESHOLD, SUBJECT_FILTER,
    build_meta_mask, _temp_mask_path, _load_single_value, suvr_sessions, _run_stage,
)
from extract_suvr import extract_suvr, resolve_atlas_path, NATIVE_SUVR_NAME
from compute_suvr_change import _compute_annual_change
from find_subjects_to_process import get_subjects_with_pet_sessions

# region -> (aparc+aseg label, appended suvr_dk_ column index)
AMYGDALA_ROIS = {
    "L_amygdala": (18, 69),
    "R_amygdala": (54, 70),
}

RUN_SUVR   = True
RUN_CHANGE = True
RUN_MERGE  = True

SUVR_DIR        = DATA_DIR / "amygdala" / "native_space" / "suvr"
SUVR_CHANGE_DIR = SUVR_DIR / "change"


def process_suvr(subject: str, cohort: str, ses_num: int, pet_path: Path) -> Optional[str]:
    """Extracts the left and right amygdala mean SUVR for one PET session.

    Args:
        subject (str): Subject ID.
        cohort (str): Cohort name (e.g., 'adni', 'bacs').
        ses_num (int): Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_path (Path): Session PET path used to locate the native suvr_cereg.nii.

    Returns:
        Optional[str]: A warning or error line if anything was off, else None.
    """
    pet_file   = pet_path.with_name(NATIVE_SUVR_NAME)
    atlas_path = resolve_atlas_path("desikan_killiany", cohort, subject, ses_num, pet_file)

    out_dir = SUVR_DIR / f"ses-0{ses_num}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not atlas_path.exists():
        return f"[skip] {subject} ses-0{ses_num} ({cohort}): missing DK PET atlas {atlas_path}"

    warnings = []
    for region, (label, _idx) in AMYGDALA_ROIS.items():
        out_path = out_dir / f"{subject}_ses-0{ses_num}_{region}_suvr.csv"
        if out_path.exists():
            continue
        mask_path = _temp_mask_path()
        try:
            if build_meta_mask(atlas_path, mask_path, labels={label}) == 0:
                warnings.append(f"[warn] {subject} ses-0{ses_num} ({cohort}) {region}: 0 voxels")
                continue
            suvr = extract_suvr(str(mask_path), str(pet_file))
        except Exception as e:
            warnings.append(f"[error] {subject} ses-0{ses_num} ({cohort}) {region}: {e!s}")
            continue
        finally:
            mask_path.unlink(missing_ok=True)
        np.savetxt(out_path, np.atleast_1d(suvr).reshape(1, -1), delimiter=",")

    return "; ".join(warnings) if warnings else None


def compute_change():
    """Fits annual amygdala SUVR change per subject per hemisphere."""
    SUVR_CHANGE_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0
    for cohort in COHORTS:
        for subject, sessions in get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD):
            if SUBJECT_FILTER and subject != SUBJECT_FILTER:
                continue
            baseline_date = sessions[0][1]   
            for region in AMYGDALA_ROIS:
                out_path = SUVR_CHANGE_DIR / f"{subject}_{region}_suvr_change.csv"
                if out_path.exists():
                    continue
                suvr_rows, times_yr = [], []
                for ses_num, pet_date, _pet_path in sessions:
                    csv = SUVR_DIR / f"ses-0{ses_num}" / f"{subject}_ses-0{ses_num}_{region}_suvr.csv"
                    if not csv.exists():
                        continue
                    suvr_rows.append(np.loadtxt(csv, delimiter=",").flatten())
                    times_yr.append((pet_date - baseline_date).days / 365.25)
                if len(suvr_rows) < 2:
                    continue
                change = _compute_annual_change(np.array(times_yr), np.array(suvr_rows))
                np.savetxt(out_path, change.reshape(1, -1), delimiter=",")
                saved += 1
    print(f"  {saved} amygdala change files written.")


def merge_into_dataset():
    """Appends suvr_dk_<idx> and suvr_change_dk_<idx> amygdala columns to compiled_dataset.csv."""
    if not DATASET.exists():
        print(f"  Dataset not found: {DATASET}. Run compile_dataset.py first.")
        return
    df = pd.read_csv(DATASET)

    cols = {}
    for region, (_label, idx) in AMYGDALA_ROIS.items():
        def suvr_value(row, region=region):
            ses = int(row["timepoint"])
            return _load_single_value(SUVR_DIR / f"ses-0{ses}" / f"{row['id']}_ses-0{ses}_{region}_suvr.csv")

        def change_value(row, region=region):
            return _load_single_value(SUVR_CHANGE_DIR / f"{row['id']}_{region}_suvr_change.csv")

        cols[f"suvr_dk_{idx}"]        = df.apply(suvr_value, axis=1)
        cols[f"suvr_change_dk_{idx}"] = df.apply(change_value, axis=1)

    new = pd.DataFrame(cols)
    df = df.drop(columns=new.columns, errors="ignore")   # replace, not duplicate, on a re run
    df = pd.concat([df, new], axis=1)
    df.to_csv(DATASET, index=False)
    print("  Merged: " + ", ".join(f"{c}={df[c].notna().sum()}" for c in new.columns))


def main():
    """Runs the enabled amygdala SUVR stages in order."""
    if RUN_SUVR:
        _run_stage("Amygdala SUVR", process_suvr, suvr_sessions())
    if RUN_CHANGE:
        print("-------------------------\nAmygdala SUVR change\n-------------------------")
        compute_change()
    if RUN_MERGE:
        print("-------------------------\nMerge into dataset\n-------------------------")
        merge_into_dataset()
    print("\nDone.")


if __name__ == "__main__":
    main()

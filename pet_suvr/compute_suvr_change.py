import random
import sys
from pathlib import Path
from typing import Union
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "preproc_fmri"))
from find_subjects_to_process import get_subjects_with_pet_sessions


# Configure
COHORTS         = ["adni", "bacs"]
ATLAS           = "schaefer400"         # schaefer400 or desikan_killiany
MATCH_THRESHOLD = 180                   # days: must match extract_suvr.py
N_DETAIL_CHECKS = 2                     # subjects per cohort to print detailed verification for basically just to see everything is working ok

ROOT = "/home/jagust/rmorse/Desktop/"
SUVR_BASE_DIR = Path(ROOT + "hurst_exponent/data/{atlas}/native_space/suvr/change/")
DATASET = Path(ROOT + "hurst_exponent/data/compiled_dataset.csv")  # source of diagnosis labels

# Column index of a tau-spared (motor) and a tau-prone (temporal) ROI, in the
# per-ROI order produced by extract_suvr.py. Used only for the detailed check
CHECK_ROIS = {
    "schaefer400": {
        "motor (LH SomMot)":      31,
        "temporal (LH TempPole)": 118,
    },
    "desikan_killiany": {
        "motor (precentral)":         22,
        "temporal (inferiortemporal)": 7,
    },
}


_DIAGNOSIS = None


def _load_diagnosis() -> dict:
    """Returns {id: diagnosis} from the compiled dataset, cached after first load."""
    global _DIAGNOSIS
    if _DIAGNOSIS is None:
        if DATASET.exists():
            df = pd.read_csv(DATASET, usecols=["id", "diagnosis"])
            _DIAGNOSIS = dict(zip(df["id"].astype(str), df["diagnosis"]))
        else:
            print(f"  Diagnosis labels not found: {DATASET}")
            _DIAGNOSIS = {}
    return _DIAGNOSIS


def _print_ad_check(cohort: str, atlas: str, ad_records: list) -> None:
    """Prints the detailed per-subject check for every AD subject.

    Args:
        cohort (str): Cohort name.
        atlas (str): Atlas name, passed through to the per-subject check.
        ad_records (list): List of (subject, times, suvr_matrix, change, pet_dates, pet_paths).
    """
    if not ad_records:
        return

    print(f"  === AD check ({cohort}): {len(ad_records)} subjects ===")
    for subject, times, suvr, change, pet_dates, pet_paths in ad_records:
        _print_change_check(subject, times, suvr, change, atlas, pet_dates, pet_paths)


def _compute_annual_change(times: np.ndarray, suvr_matrix: np.ndarray) -> np.ndarray:
    """Fits a linear regression of SUVR ~ time per ROI and returns the slope.

    Args:
        times (np.ndarray): 1D array of shape (n_sessions,) with time in years from
                     the baseline (session 1) PET scan.
        suvr_matrix (np.ndarray): 2D array of shape (n_sessions, n_rois).

    Returns:
        np.ndarray: 1D array of shape (n_rois,) with annual SUVR change per ROI.
    """
    coeffs = np.polyfit(times, suvr_matrix, deg=1)
    return coeffs[0]  # slopes (n_rois,)


def _print_change_check(subject: str, times: np.ndarray, suvr_matrix: np.ndarray, change: np.ndarray,
                        atlas: str, pet_dates: list, pet_paths: list) -> None:
    """Prints a sanity check of the change computation for a random subject.

    Args:
        subject (str): Subject ID.
        times (np.ndarray): 1D array (n_sessions,) of years from baseline.
        suvr_matrix (np.ndarray): 2D array (n_sessions, n_rois) of per-session SUVR.
        change (np.ndarray): 1D array (n_rois,) of computed annual change (OLS slope).
        atlas (str): Atlas name, used to look up the reference ROI columns.
        pet_dates (list): Per-session PET scan dates, aligned to the rows of suvr_matrix.
        pet_paths (list): Per-session PET file paths, aligned to the rows of suvr_matrix.
    """
    print(f"  --- CHECK {subject} ---")
    print(f"    times (yr from baseline): {np.round(times, 2).tolist()}")
    print(f"    PET dates:                {[d.strftime('%Y-%m-%d') for d in pet_dates]}")
    print(f"    per-session mean SUVR:    {np.round(suvr_matrix.mean(axis=1), 3).tolist()}")
    for label, roi in CHECK_ROIS.get(atlas, {}).items():
        print(f"    {label} [col {roi}]: {np.round(suvr_matrix[:, roi], 3).tolist()} -> {change[roi]:+.4f}/yr")
    print(f"    ROIs negative: {100 * np.mean(change < 0):.0f}%  |  range [{change.min():+.4f}, {change.max():+.4f}]")
    print(f"    PET files:")
    for d, p in zip(pet_dates, pet_paths):
        print(f"      {d.strftime('%Y-%m-%d')}: {p}")


def compute_change_from_sessions(cohort: str, atlas: str, suvr_dir: Path) -> None:
    """Computes annual SUVR change per ROI from per-subject session CSVs.

    Requires ≥2 sessions with SUVR CSVs on per subject.
    Saves {subject}_{atlas}_suvr_change.csv to suvr_dir root.

    Args:
        cohort (str): Cohort name (e.g., 'adni', 'bacs').
        atlas (str): Atlas name (e.g., 'schaefer400', 'desikan_killiany').
        suvr_dir (Path): Root suvr directory containing ses-0* subdirectories.
    """
    all_sessions = get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)

    eligible = [subj for subj, sess in all_sessions if len(sess) >= 2]
    print(f"  {len(eligible)}/{len(all_sessions)} subjects have ≥2 sessions.")

    # Pick random subjects to verify each run
    check_subjects = set(random.sample(eligible, min(N_DETAIL_CHECKS, len(eligible))))

    # Raw per-session CSVs live one level up (suvr/ses-0*/) - change files go in suvr_dir (suvr/change/)
    raw_suvr_dir = suvr_dir.parent

    # AD sanity check: print the detailed check for each AD subject
    diagnosis = _load_diagnosis()
    ad_records = []

    saved = 0
    for subject, sessions in all_sessions:
        out_path = suvr_dir / f"{subject}_{atlas}_suvr_change.csv"
        do_check = subject in check_subjects

        suvr_rows = []
        times_yr  = []
        pet_dates = []
        pet_paths = []
        baseline_date = sessions[0][1]

        for ses_num, pet_date, pet_path in sessions:
            csv_path = raw_suvr_dir / f"ses-0{ses_num}" / f"{subject}_ses-0{ses_num}_{atlas}_suvr.csv"
            if not csv_path.exists():
                continue
            suvr_rows.append(np.loadtxt(csv_path, delimiter=",").flatten())
            times_yr.append((pet_date - baseline_date).days / 365.25)
            pet_dates.append(pet_date)
            pet_paths.append(pet_path)

        if len(suvr_rows) < 2:
            if not out_path.exists():
                print(f"  Skipping {subject}: fewer than 2 sessions with SUVR data on disk.")
            continue

        times_arr = np.array(times_yr)
        suvr_arr = np.array(suvr_rows)
        annual_change = _compute_annual_change(times_arr, suvr_arr)

        if diagnosis.get(subject) == "AD":
            ad_records.append((subject, times_arr, suvr_arr, annual_change, pet_dates, pet_paths))

        if do_check:
            _print_change_check(subject, times_arr, suvr_arr, annual_change, atlas, pet_dates, pet_paths)

        if out_path.exists():
            continue

        np.savetxt(out_path, annual_change.reshape(1, -1), delimiter=",")
        print(f"  {subject}: {len(suvr_rows)} sessions, span {times_yr[-1]:.1f} yr → saved.")
        saved += 1

    _print_ad_check(cohort, atlas, ad_records)
    print(f"  Done! {saved} change files written.")


def main(cohort: str, atlas: str, suvr_dir: Union[str, Path]) -> None:
    """Computes annual FTP SUVR change for all eligible subjects in a cohort.

    Args:
        cohort (str): Cohort name.
        atlas (str): Atlas name ('schaefer400' or 'desikan_killiany').
        suvr_dir (Union[str, Path]): Root output directory.
    """
    suvr_dir = Path(suvr_dir)
    suvr_dir.mkdir(parents=True, exist_ok=True)

    compute_change_from_sessions(cohort, atlas, suvr_dir)


if __name__ == "__main__":
    for cohort in COHORTS:
        print("-------------------------")
        print(f"Computing change: {cohort} | {ATLAS}")
        print("-------------------------")

        main(
            cohort=cohort,
            atlas=ATLAS,
            suvr_dir=Path(str(SUVR_BASE_DIR).format(atlas=ATLAS)),
        )

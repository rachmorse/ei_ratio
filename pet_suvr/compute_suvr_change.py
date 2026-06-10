import sys
from pathlib import Path
from typing import Union
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from find_paired_subjects import get_subjects_with_pet_sessions


# Configure
COHORTS         = ["adni", "bacs"]
ATLAS           = "schaefer400"    # schaefer400 or desikan_killiany
MATCH_THRESHOLD = 90                    # days: must match extract_suvr.py

ROOT = "/home/jagust/rmorse/Desktop/"
SUVR_BASE_DIR = Path(ROOT + "hurst_exponent/data/{atlas}/mni_space/suvr/change/")

# Petcore FTP/TAU CSV directories — used for desikan_killiany
# BACS uses the FTP folder; ADNI uses TAU (same tracer, different folder name)
PETCORE_FTP_DIRS = {
    "bacs": Path("/home/jagust/petcore/squid_data_aggregator/bacs/csv_tracer_formatted/FTP"),
    "adni": Path("/home/jagust/petcore/squid_data_aggregator/adni/csv_tracer_formatted/TAU"),
}

# Petcore subject ID column per cohort
PETCORE_SUBJECT_COL = {
    "bacs": "LBLID",   # format: B00-001
    "adni": "PTID",    # format: 000-S-0001
}


def _compute_annual_change(times: np.ndarray, suvr_matrix: np.ndarray) -> np.ndarray:
    """Fits a linear regression of SUVR ~ time per ROI and returns the slope.

    Annual change is the slope of a least-squares line fit to
    (time_in_years, SUVR) across all available sessions for a subject.

    Args:
        times:       1D array of shape (n_sessions,) with time in years from
                     the baseline (session 1) PET scan.
        suvr_matrix: 2D array of shape (n_sessions, n_rois).

    Returns:
        1D array of shape (n_rois,) with annual SUVR change per ROI.
    """
    coeffs = np.polyfit(times, suvr_matrix, deg=1)
    return coeffs[0]  # slopes (n_rois,)


def compute_change_schaefer(cohort: str, atlas: str, suvr_dir: Path) -> None:
    """Computes annual SUVR change per ROI from per-subject session CSVs.

    Requires ≥2 sessions with SUVR CSVs on disk per subject.
    Saves {subject}_{atlas}_suvr_change.csv to suvr_dir root.

    Args:
        cohort:   Cohort name (e.g., 'adni', 'bacs').
        atlas:    Atlas name (e.g., 'schaefer400').
        suvr_dir: Root suvr directory containing ses-0N subdirectories.
    """
    all_sessions = get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)

    n_eligible = sum(1 for _, sess in all_sessions if len(sess) >= 2)
    print(f"  {n_eligible}/{len(all_sessions)} subjects have ≥2 sessions.")

    # Raw per-session CSVs live one level up (suvr/ses-0N/); change files go in suvr_dir (suvr/change/)
    raw_suvr_dir = suvr_dir.parent

    saved = 0
    for subject, sessions in all_sessions:
        out_path = suvr_dir / f"{subject}_{atlas}_suvr_change.csv"
        if out_path.exists():
            continue

        suvr_rows = []
        times_yr  = []
        baseline_date = sessions[0][1]

        for ses_num, pet_date, _pet_path in sessions:
            csv_path = raw_suvr_dir / f"ses-0{ses_num}" / f"{subject}_ses-0{ses_num}_{atlas}_suvr.csv"
            if not csv_path.exists():
                continue
            suvr_rows.append(np.loadtxt(csv_path, delimiter=",").flatten())
            times_yr.append((pet_date - baseline_date).days / 365.25)

        if len(suvr_rows) < 2:
            print(f"  Skipping {subject}: fewer than 2 sessions with SUVR data on disk.")
            continue

        annual_change = _compute_annual_change(np.array(times_yr), np.array(suvr_rows))
        np.savetxt(out_path, annual_change.reshape(1, -1), delimiter=",")
        print(f"  {subject}: {len(suvr_rows)} sessions, span {times_yr[-1]:.1f} yr → saved.")
        saved += 1

    print(f"  Done. {saved} change files written.")


def compute_change_dk(cohort: str, suvr_dir: Path) -> None:
    """Computes annual FTP SUVR change per cortical DK ROI from petcore CSV.

    Baseline is the fMRI-matched PET scan (session 1 from find_paired_subjects),
    consistent with the Schaefer approach. Only scans at or after that baseline
    are included. Subjects without an fMRI-matched PET are skipped.

    Saves {subject}_desikan_killiany_suvr_change.csv to suvr_dir root.

    Args:
        cohort:   Cohort name (e.g., 'bacs').
        suvr_dir: Root suvr directory where change files are saved.
    """
    csv_dir = PETCORE_FTP_DIRS.get(cohort)
    if csv_dir is None or not csv_dir.exists():
        print(f"  No petcore FTP directory for cohort '{cohort}'. Skipping DK change.")
        return

    csvs = sorted(csv_dir.glob("*.csv"))
    if not csvs:
        print(f"  No CSV files found in {csv_dir}. Skipping.")
        return

    csv_path = csvs[-1]
    print(f"  Loading petcore CSV: {csv_path.name}")
    df = pd.read_csv(csv_path, parse_dates=["SCANDATE"])

    subject_col = PETCORE_SUBJECT_COL[cohort]

    # Build baseline date lookup from find_paired_subjects (session 1 = fMRI-matched PET)
    all_sessions = get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)
    baseline_dates = {subject: sessions[0][1] for subject, sessions in all_sessions}
    print(f"  {len(baseline_dates)} subjects with fMRI-matched baseline.")

    # Identify cortical SUVR columns and map to consistent ROI names
    # CTX_LH_{REGION}_SUVR → L_{region.lower()}, CTX_RH_… → R_{region.lower()}
    roi_col_map = {}
    for col in df.columns:
        if col.startswith("CTX_LH_") and col.endswith("_SUVR"):
            roi_col_map[f"L_{col[7:-5].lower()}"] = col
        elif col.startswith("CTX_RH_") and col.endswith("_SUVR"):
            roi_col_map[f"R_{col[7:-5].lower()}"] = col

    roi_cols = [roi_col_map[r] for r in roi_col_map]

    suvr_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for subject, grp in df.groupby(subject_col):
        out_path = suvr_dir / f"{subject}_desikan_killiany_suvr_change.csv"
        if out_path.exists():
            continue

        if subject not in baseline_dates:
            continue  # no fMRI-matched PET — skip for consistency with Schaefer

        baseline = pd.Timestamp(baseline_dates[subject])
        grp = grp.dropna(subset=["SCANDATE"]).sort_values("SCANDATE")
        grp = grp[grp["SCANDATE"] >= baseline]  # exclude pre-baseline scans

        if len(grp) < 2:
            continue

        times       = ((grp["SCANDATE"] - baseline).dt.days / 365.25).values
        suvr_matrix = grp[roi_cols].values.astype(float)

        annual_change = _compute_annual_change(times, suvr_matrix)
        np.savetxt(out_path, annual_change.reshape(1, -1), delimiter=",")
        saved += 1

    print(f"  Done. {saved} DK change files written.")


def main(cohort: str, atlas: str, suvr_dir: Union[str, Path]) -> None:
    """Computes annual FTP SUVR change for all eligible subjects in a cohort.

    Args:
        cohort:   Cohort name.
        atlas:    Atlas name ('schaefer400' or 'desikan_killiany').
        suvr_dir: Root output directory.
    """
    suvr_dir = Path(suvr_dir)
    suvr_dir.mkdir(parents=True, exist_ok=True)

    if atlas == "desikan_killiany":
        compute_change_dk(cohort, suvr_dir)
    else:
        compute_change_schaefer(cohort, atlas, suvr_dir)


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

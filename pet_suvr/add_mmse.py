import random
import re
import sys
from pathlib import Path
from typing import Literal, Union
import numpy as np
import pandas as pd

# Import functions from compile_dataset.py and compute_suvr_change.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pet_suvr"))
from compile_dataset import MULTISTUDY_CSV, OUTPUT, build_demo_lookup
from compute_suvr_change import _compute_annual_change


# Configure
COHORTS: list[Literal["adni", "bacs"]] = ["adni", "bacs"]
MMSE_MAX_DAYS   = 365                   # days: max allowed gap between fMRI and the MMSE used as baseline
MIN_VISITS      = 2                     # Minimum MMSE visits (baseline + follow-ups) needed to fit a slope
N_DETAIL_CHECKS = 2                     # subjects per cohort to print detailed verification for

DATASET = OUTPUT                        # compiled dataset, read and rewritten in place

# Per-subject MMSE fields. Follow-up visit columns are appended after these
MMSE_FIELDS = [
    "mmse_bl",
    "mmse_bl_date",
    "mmse_bl_days_from_fmri",
    "mmse_n_visits",
    "mmse_followup_yrs",
    "mmse_slope",
]


def find_mmse_columns(path: Path) -> list:
    """Finds the numbered MMSE visit columns in the MULTISTUDY CSV.

    Only slots with both a score and a date column are kept.

    Args:
        path (Path): Path to the MULTISTUDY FORMAT-1 CSV.

    Returns:
        list: [(date_col, score_col)] sorted by visit number.
    """
    header = pd.read_csv(path, nrows=0).columns
    visits = []
    for col in header:
        match = re.fullmatch(r"MMSE_(\d+)", col)
        if match and f"COG_DATE_{match.group(1)}" in header:
            visits.append((int(match.group(1)), f"COG_DATE_{match.group(1)}", col))
    return [(date_col, score_col) for _, date_col, score_col in sorted(visits)]


def load_mmse(path: Path, visit_cols: list) -> pd.DataFrame:
    """Loads the MULTISTUDY CSV, retaining only the ID and longitudinal MMSE columns.

    Args:
        path (Path): Path to the MULTISTUDY FORMAT-1 CSV.
        visit_cols (list): Output of find_mmse_columns.

    Returns:
        pd.DataFrame: Subset of the CSV with parsed visit date columns.
    """
    cols = ["TAU_LBLID_1", "TAU_PTID_1"] + [c for pair in visit_cols for c in pair]
    df = pd.read_csv(path, low_memory=False, usecols=cols)
    for date_col, _score_col in visit_cols:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    return df


def visit_series(demo_row: pd.Series, visit_cols: list) -> list:
    """Collects a subject's dated MMSE visits from the numbered MULTISTUDY slots.

    Args:
        demo_row (pd.Series): Row from the MULTISTUDY CSV for this subject.
        visit_cols (list): Output of find_mmse_columns.

    Returns:
        list: [(pd.Timestamp, float)] of (visit date, MMSE score), sorted by date.
            Empty if the subject has no dated MMSE.
    """
    visits = []
    for date_col, score_col in visit_cols:
        date  = demo_row.get(date_col)
        score = pd.to_numeric(demo_row.get(score_col), errors="coerce")
        if pd.isna(date) or pd.isna(score):
            continue
        visits.append((pd.Timestamp(date), float(score)))
    return sorted(visits, key=lambda visit: visit[0])


def mmse_at_fmri(demo_row: pd.Series, fmri_date, visit_cols: list) -> dict:
    """Finds the baseline MMSE, keeps every subsequent MMSEvisit, and fits a slope.

    Baseline is the MMSE closest to the fMRI date, within MMSE_MAX_DAYS. 
    Visits more than MMSE_MAX_DAYS before baseline are dropped. The slope 
    is the OLS fit of MMSE on time in years from baseline, using the same
    fit as the SUVR change.

    Args:
        demo_row (pd.Series): Row from the MULTISTUDY CSV for this subject.
        fmri_date: fMRI scan date (datetime or date).
        visit_cols (list): Output of find_mmse_columns.

    Returns:
        dict: MMSE_FIELDS plus mmse_fu_{i} / mmse_fu_time_{i} for each follow-up
            visit — all NaN if no MMSE falls within MMSE_MAX_DAYS of the fMRI.
    """
    empty  = dict.fromkeys(MMSE_FIELDS, np.nan)
    visits = visit_series(demo_row, visit_cols)
    if not visits or pd.isna(fmri_date):
        return empty

    fmri_ts = pd.Timestamp(fmri_date)
    bl_idx, bl_days = None, np.inf
    for i, (date, _score) in enumerate(visits):
        days = abs((date - fmri_ts).days)
        if days < bl_days:
            bl_idx, bl_days = i, days
    if bl_days > MMSE_MAX_DAYS:
        return empty

    bl_date, bl_score = visits[bl_idx]
    followups = visits[bl_idx + 1:]
    times  = np.array([0.0]      + [(date - bl_date).days / 365.25 for date, _ in followups])
    scores = np.array([bl_score] + [score for _, score in followups])

    # Filter slope to only be calculated on subs with >2 visits with one later than baseline 
    can_fit = len(scores) >= MIN_VISITS and np.ptp(times) > 0

    result = {
        "mmse_bl":                bl_score,
        "mmse_bl_date":           bl_date.date(),
        "mmse_bl_days_from_fmri": bl_days,
        "mmse_n_visits":          len(scores),
        "mmse_followup_yrs":      round(times[-1], 4),
        "mmse_slope":             (round(float(_compute_annual_change(times, scores.reshape(-1, 1))[0]), 4)
                                   if can_fit else np.nan),
    }
    for i, (date, score) in enumerate(followups, 1):
        result[f"mmse_fu_{i}"]      = score
        result[f"mmse_fu_time_{i}"] = round((date - bl_date).days / 365.25, 4)
    return result


def _print_mmse_check(subject: str, fmri_date, result: dict) -> None:
    """Prints a sanity check of the MMSE slope computation for a random subject.

    Args:
        subject (str): Subject ID.
        fmri_date: fMRI scan date, shown to check how the baseline visit was anchored.
        result (dict): Output of mmse_at_fmri for this subject.
    """
    print(f"  --- CHECK {subject} ---")
    print(f"    fMRI date:                {fmri_date}")
    if pd.isna(result["mmse_bl"]):
        print(f"    no MMSE within {MMSE_MAX_DAYS} days of the fMRI.")
        return

    n_fu   = int(result["mmse_n_visits"]) - 1
    times  = [0.0]               + [result[f"mmse_fu_time_{i}"] for i in range(1, n_fu + 1)]
    scores = [result["mmse_bl"]] + [result[f"mmse_fu_{i}"]      for i in range(1, n_fu + 1)]
    print(f"    baseline MMSE:            {result['mmse_bl']:.0f} on {result['mmse_bl_date']} "
          f"({result['mmse_bl_days_from_fmri']:.0f} days from fMRI)")
    print(f"    times (yr from baseline): {np.round(times, 2).tolist()}")
    print(f"    MMSE scores:              {scores}")
    if pd.isna(result["mmse_slope"]):
        print(f"    {result['mmse_n_visits']:.0f} visits: fewer than {MIN_VISITS} timepoints, no slope fit.")
        return
    print(f"    {result['mmse_n_visits']:.0f} visits over {result['mmse_followup_yrs']:.1f} yr "
          f"-> {result['mmse_slope']:+.4f}/yr")


def _print_cohort_summary(cohort: str, records: list) -> None:
    """Prints baseline coverage and slope summary for one cohort.

    Args:
        cohort (str): Cohort name.
        records (list): Output of mmse_at_fmri for every subject in the cohort.
    """
    with_bl    = [r for r in records if pd.notna(r["mmse_bl"])]
    with_slope = [r for r in records if pd.notna(r["mmse_slope"])]
    print(f"  {len(with_bl)}/{len(records)} subjects have a baseline MMSE "
          f"within {MMSE_MAX_DAYS} days of the fMRI.")
    if not with_slope:
        print(f"  No {cohort} subjects have ≥{MIN_VISITS} visits, so no slopes were fit.")
        return
    visits = np.array([r["mmse_n_visits"]     for r in with_slope])
    span   = np.array([r["mmse_followup_yrs"] for r in with_slope])
    slopes = np.array([r["mmse_slope"]        for r in with_slope])
    print(f"  {len(with_slope)} subjects have ≥{MIN_VISITS} visits: "
          f"median {np.median(visits):.0f} visits over {np.median(span):.1f} yr.")
    print(f"  Slope: {slopes.mean():+.3f} ± {slopes.std():.3f}/yr  |  "
          f"range [{slopes.min():+.3f}, {slopes.max():+.3f}]  |  {100 * np.mean(slopes < 0):.0f}% declining.")


def add_mmse(dataset_path: Path) -> pd.DataFrame:
    """Merges baseline MMSE, follow-up visits, and annual MMSE slope into the compiled dataset.

    Args:
        dataset_path (Path): Path to the compiled dataset CSV, rewritten with the MMSE columns.

    Returns:
        pd.DataFrame: Compiled dataset with MMSE columns added, also saved to dataset_path.
    """
    print("Loading reference tables...")
    df         = pd.read_csv(dataset_path)
    df         = df.drop(columns=[c for c in df.columns if c.startswith("mmse_")])
    visit_cols = find_mmse_columns(MULTISTUDY_CSV)
    demo       = load_mmse(MULTISTUDY_CSV, visit_cols)
    lookup     = build_demo_lookup(demo)
    print(f"Found {len(visit_cols)} MMSE visit slots in the MULTISTUDY CSV.")

    subjects = df[["id", "cohort", "fmri_date"]].drop_duplicates("id")

    records = []
    unmatched_demo = []  # subjects with no MULTISTUDY MMSE row
    no_baseline    = []  # subjects with no MMSE inside the baseline window

    for cohort in COHORTS:
        print(f"\nProcessing {cohort}...")
        cohort_subjects = subjects[subjects["cohort"] == cohort]
        cohort_records  = []

        # Pick random subjects to verify each run
        check_subjects = set(random.sample(
            list(cohort_subjects["id"]), min(N_DETAIL_CHECKS, len(cohort_subjects))
        ))

        for _, subject_row in cohort_subjects.iterrows():
            subject  = subject_row["id"]
            demo_row = lookup.get(subject)
            if demo_row is None:
                unmatched_demo.append(subject)
                demo_row = pd.Series(dtype=object)

            result = mmse_at_fmri(demo_row, subject_row["fmri_date"], visit_cols)
            if pd.isna(result["mmse_bl"]):
                no_baseline.append(subject)

            if subject in check_subjects:
                _print_mmse_check(subject, subject_row["fmri_date"], result)

            cohort_records.append(result)
            records.append({"id": subject, **result})

        _print_cohort_summary(cohort, cohort_records)

    # Order the follow-up columns numerically rather than by first appearance
    n_fu = max((int(r["mmse_n_visits"]) - 1 for r in records if pd.notna(r["mmse_n_visits"])), default=0)
    cols = ["id"] + MMSE_FIELDS
    for i in range(1, n_fu + 1):
        cols += [f"mmse_fu_{i}", f"mmse_fu_time_{i}"]

    mmse = pd.DataFrame(records).reindex(columns=cols)
    df   = df.merge(mmse, on="id", how="left")

    print(f"\nTotal rows: {len(df)}  |  Columns: {len(df.columns)}  |  MMSE columns added: {len(cols) - 1}")
    if unmatched_demo:
        print(f"WARNING: {len(unmatched_demo)} subjects had no MULTISTUDY MMSE row: {unmatched_demo}")
    if no_baseline:
        print(f"WARNING: {len(no_baseline)} subjects had no MMSE within {MMSE_MAX_DAYS} days "
              f"of the fMRI: {no_baseline}")
    df.to_csv(dataset_path, index=False)
    print(f"Saved to {dataset_path}")
    return df


def main(dataset_path: Union[str, Path]) -> None:
    """Adds baseline MMSE, follow-up visits, and MMSE slope to the compiled dataset.

    Args:
        dataset_path (Union[str, Path]): Path to the compiled dataset CSV.
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        print(f"Compiled dataset not found: {dataset_path}. Run compile_dataset.py first.")
        return

    add_mmse(dataset_path)


if __name__ == "__main__":
    print("-------------------------")
    print(f"Adding MMSE: {', '.join(COHORTS)}")
    print("-------------------------")

    main(DATASET)

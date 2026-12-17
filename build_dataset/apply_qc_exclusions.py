"""Applies the tau PET QC exclusions then refits SUVR change and its follow-up covariates.

Run pet_qc_flags.py first to build the exclusion table. The compiled dataset is
rewritten in place. This is the last step that writes it and must be rerun whenever
compile_dataset.py regenerates the CSV.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import COMPILED_DATASET, MIN_TIMEPOINTS, PET_QC_FLAGS, REPO_ROOT
from shared.dk_atlas import DK_CORTICAL_LABELS, META_REGIONS
from shared.log_utils import run_log_path, setup_logging

# Import functions from compute_suvr_change.py and pet_qc_flags.py
sys.path.insert(0, str(REPO_ROOT / "pet_suvr"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_suvr_change import compute_annual_change
from pet_qc_flags import underscore_ids

# Configure
DEBUG = False  # Show debug messages

# Each SUVR family maps to its change columns and the flag that governs it
FAMILIES = {
    "desikan": ("suvr_dk_", "suvr_change_dk_", "drop_atlas"),
    "meta temporal": ("suvr_meta_temporal", "suvr_change_meta_temporal", "drop_all"),
    "pfc": ("suvr_pfc", "suvr_change_pfc", "drop_atlas"),
}

# A partial pass approves the meta temporal regions. Their DK columns are kept and the rest of the atlas is dropped
# Column numbers start at 1 like the suvr_dk_ columns
META_LABELS = {label for labels in META_REGIONS.values() for label in labels}
PARTIAL_KEEP_DK = [i for i, label in enumerate(DK_CORTICAL_LABELS, 1) if label in META_LABELS]

# Covariate column stems (e.g., suvr_change_dk_14 -> pet_followup_yrs_dk_14)
# This is needed because a sub can partially pass QC meaning only certain regions in the meta temp area pass
CHANGE_STEM = "suvr_change"
FOLLOWUP_STEM = "pet_followup_yrs"
VISITS_STEM = "pet_n_visits"


def match(df: pd.DataFrame, prefix: str) -> list[str]:
    """Finds the dataset columns belonging to one SUVR family.

    Args:
        df: Compiled dataset.
        prefix: Column name or the prefix shared by the family.

    Returns:
        Matching column names in dataset order.
    """
    return [c for c in df.columns if c.startswith(prefix)]


def slope_covariate(change_col: str, stem: str) -> str:
    """Names the follow-up or visits column of one change column.

    Args:
        change_col: A SUVR change column.
        stem: FOLLOWUP_STEM or VISITS_STEM.

    Returns:
        The covariate column name.
    """
    return stem + change_col.removeprefix(CHANGE_STEM)


def key(df: pd.DataFrame) -> pd.Series:
    """Builds the subject and scan key used to line the two tables up.

    Args:
        df: Table holding an id and a pet_date column.

    Returns:
        One key per row. IDs are normalised to underscores.
    """
    return underscore_ids(df["id"]) + "|" + df["pet_date"].astype(str)


def years(sub: pd.DataFrame) -> np.ndarray:
    """Measures each scan in years from the subject's first PET scan.

    Args:
        sub: Every scan belonging to one subject.

    Returns:
        Years from baseline for each scan.
    """
    # The time column is rounded which shifts the refitted slopes
    dates = pd.to_datetime(sub["pet_date"])
    return ((dates - dates.min()).dt.days / 365.25).to_numpy()


def drop_unreviewed(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Removes scans with no QC record. This freezes the data at the QC export date.

    Args:
        df: Compiled dataset with one row per scan.
        flags: Exclusion table from pet_qc_flags.py.

    Returns:
        The dataset without the unrated scans.

    Raises:
        ValueError: If an unrated scan is a baseline scan.
    """
    unrated = key(df).isin(set(key(flags[flags["qc_flag"].isna()])))
    baseline = unrated & (df["timepoint"] == 1)
    if baseline.any():
        raise ValueError(f"Baseline scans have no QC record: {df.loc[baseline, 'id'].tolist()}")
    print(f"  removed {unrated.sum()} scans with no QC record")
    return df[~unrated].reset_index(drop=True)


def apply_drops(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """NAs the per scan SUVR that QC or treatment excluded.

    Args:
        df: Compiled dataset with one row per scan.
        flags: Exclusion table from pet_qc_flags.py.

    Returns:
        The dataset with the excluded SUVR set to NaN.
    """
    df = df.copy()
    scan = key(df)
    failed = scan.isin(set(key(flags[flags["drop_all"]])))

    for name, (suvr_prefix, _, rule) in FAMILIES.items():
        rows = scan.isin(set(key(flags[flags[rule]])))
        cols = match(df, suvr_prefix)

        # A partial pass keeps the DK ROIs. Everything else in the atlas is dropped
        if suvr_prefix == "suvr_dk_":
            partial = rows & ~failed
            keep = {f"{suvr_prefix}{i}" for i in PARTIAL_KEEP_DK}
            df.loc[partial, [c for c in cols if c not in keep]] = np.nan
            print(
                f"  {name}: dropped {partial.sum()} partial pass scans across "
                f"{len(cols) - len(keep)} ROIs, kept {len(keep)}"
            )
            rows &= failed

        df.loc[rows, cols] = np.nan
        print(f"  {name}: dropped {rows.sum()} scans across {len(cols)} ROIs")
    return df


def refit_change(df: pd.DataFrame) -> pd.DataFrame:
    """Refits annual SUVR change, follow-up, and visits per subject from the surviving scans.

    Args:
        df: Compiled dataset with the excluded SUVR already blanked.

    Returns:
        The dataset with the change, follow-up, and visits columns refitted.
    """
    change_all = [c for _, prefix, _ in FAMILIES.values() for c in match(df, prefix)]
    covariates = {slope_covariate(c, stem): np.nan for c in change_all for stem in (FOLLOWUP_STEM, VISITS_STEM)}
    df = pd.concat(
        [df.drop(columns=[c for c in covariates if c in df.columns]), pd.DataFrame(covariates, index=df.index)], axis=1
    )

    for name, (suvr_prefix, change_prefix, _) in FAMILIES.items():
        suvr_cols = match(df, suvr_prefix)
        change_cols = match(df, change_prefix)
        dropped = 0

        for _, sub in df.groupby("id", sort=False):
            times = years(sub)
            suvr = sub[suvr_cols].to_numpy(dtype=float)
            present = np.isfinite(suvr)
            lost = False

            # A partial pass keeps DK ROIs so ROIs within a subject can be averaged over a
            # different number of scans. Each set of ROIs is fitted on the correct scans
            for kept in np.unique(present, axis=1).T:
                idx = [i for i, roi in enumerate(present.T) if np.array_equal(roi, kept)]
                cols = [change_cols[i] for i in idx]
                followup = [slope_covariate(c, FOLLOWUP_STEM) for c in cols]
                visits = [slope_covariate(c, VISITS_STEM) for c in cols]
                if kept.sum() < MIN_TIMEPOINTS:
                    df.loc[sub.index, cols + followup + visits] = np.nan
                    lost = True
                    continue
                df.loc[sub.index, cols] = compute_annual_change(times[kept], suvr[np.ix_(kept, idx)])
                df.loc[sub.index, followup] = times[kept].max() - times[kept].min()
                df.loc[sub.index, visits] = kept.sum()
            dropped += lost

        print(f"  {name}: refitted, {dropped} subjects have too few scans for a slope")
    return df


def report(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Prints the subjects whose SUVR change moved.

    Args:
        before: Compiled dataset as it was on disk.
        after: Compiled dataset after the drops and the refit.
    """
    for name, (_, change_prefix, _) in FAMILIES.items():
        cols = match(before, change_prefix)
        old = before.groupby("id", sort=False)[cols].first()
        new = after.groupby("id", sort=False)[cols].first()

        lost = old.notna().any(axis=1) & new.isna().all(axis=1)
        same = pd.Series(np.isclose(old, new, equal_nan=True).all(axis=1), index=old.index)
        moved = ~same & ~lost

        print(f"\n{name}: {lost.sum()} subjects lost change, {moved.sum()} refitted to a new value")
        for subject in old.index[lost]:
            print(f"  {subject}: lost, under {MIN_TIMEPOINTS} scans left")
        for subject in old.index[moved]:
            o = np.nanmean(old.loc[subject])
            n = np.nanmean(new.loc[subject])
            print(f"  {subject}: mean {o:+.5f} -> {n:+.5f} per year")


def main() -> None:
    """Applies the exclusions to the compiled dataset and saves the clean copy."""
    setup_logging(run_log_path(__file__, "apply_qc_exclusions", None), DEBUG)

    df = pd.read_csv(COMPILED_DATASET, low_memory=False)
    flags = pd.read_csv(PET_QC_FLAGS, low_memory=False)

    print(f"Loaded {len(df)} scans and {len(flags)} flagged scans")
    print("\nRemoving scans with no QC record")
    clean = drop_unreviewed(df, flags)
    print("\nDropping excluded SUVR")
    clean = apply_drops(clean, flags)
    print("\nRefitting change")
    clean = refit_change(clean)
    report(df, clean)

    clean.to_csv(COMPILED_DATASET, index=False)
    print(f"\nSaved: {COMPILED_DATASET}  ({len(clean)} rows)")


if __name__ == "__main__":
    main()

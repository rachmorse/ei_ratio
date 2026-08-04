#!/usr/bin/env python3
"""Drops the SUVR values that QC or anti amyloid treatment exclude, then refits SUVR change.

Run pet_qc_flags.py first to build the exclusion table. The compiled dataset is
rewritten in place, so this is the last step of the compile pipeline and must be
rerun whenever compile_dataset.py regenerates the CSV.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compute_suvr_change import _compute_annual_change

# Configure
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data/compiled_dataset.csv"   # read and written in place
FLAG_FILE = REPO_ROOT / "tables/pet_qc_flags.csv"

# Each SUVR family maps to its change columns and the flag that governs it
FAMILIES = {
    "schaefer400":   ("suvr_s400_",           "suvr_change_s400_",           "drop_atlas"),
    "desikan":       ("suvr_dk_",             "suvr_change_dk_",             "drop_atlas"),
    "meta temporal": ("suvr_meta_temporal",   "suvr_change_meta_temporal",   "drop_all"),
}

# Change needs at least two surviving scans
MIN_SESSIONS = 2


def match(df: pd.DataFrame, prefix: str) -> list[str]:
    """Finds the dataset columns belonging to one SUVR family.

    Args:
        df (pd.DataFrame): Compiled dataset.
        prefix (str): Column name or the prefix shared by the family.

    Returns:
        list[str]: Matching column names, in dataset order.
    """
    return [c for c in df.columns if c.startswith(prefix)]


def key(df: pd.DataFrame) -> pd.Series:
    """Builds the subject and scan key used to line the two tables up.

    Args:
        df (pd.DataFrame): Table holding an id and a pet_date column.

    Returns:
        pd.Series: One key per row, with IDs normalised to underscores.
    """
    return df["id"].str.replace("-", "_", regex=False) + "|" + df["pet_date"].astype(str)


def years(sub: pd.DataFrame) -> np.ndarray:
    """Measures each scan in years from the subject's first PET scan.

    Args:
        sub (pd.DataFrame): Every scan belonging to one subject.

    Returns:
        np.ndarray: Years from baseline, one per scan.
    """
    # The time column is rounded which shifts the refitted slopes
    dates = pd.to_datetime(sub["pet_date"])
    return ((dates - dates.min()).dt.days / 365.25).to_numpy()


def apply_drops(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """NAs the per scan SUVR that QC or treatment excluded.

    Args:
        df (pd.DataFrame): Compiled dataset, one row per scan.
        flags (pd.DataFrame): Exclusion table from pet_qc_flags.py.

    Returns:
        pd.DataFrame: The dataset with the excluded SUVR set to NaN.
    """
    df = df.copy()
    scan = key(df)

    for name, (suvr_prefix, _, rule) in FAMILIES.items():
        excluded = set(key(flags[flags[rule]]))
        rows = scan.isin(excluded)
        cols = match(df, suvr_prefix)
        df.loc[rows, cols] = np.nan
        print(f"  {name}: dropped {rows.sum()} scans across {len(cols)} ROIs")
    return df


def refit_change(df: pd.DataFrame) -> pd.DataFrame:
    """Refits annual SUVR change per subject from the scans that survived.

    Args:
        df (pd.DataFrame): Compiled dataset with the excluded SUVR already blanked.

    Returns:
        pd.DataFrame: The dataset with every SUVR change column refitted.
    """
    df = df.copy()

    for name, (suvr_prefix, change_prefix, _) in FAMILIES.items():
        suvr_cols   = match(df, suvr_prefix)
        change_cols = match(df, change_prefix)
        dropped = 0

        for _, sub in df.groupby("id", sort=False):
            kept = sub[suvr_cols].notna().any(axis=1)
            if kept.sum() < MIN_SESSIONS:
                df.loc[sub.index, change_cols] = np.nan
                dropped += 1
                continue
            times = years(sub)[kept.to_numpy()]
            suvr  = sub.loc[kept, suvr_cols].to_numpy(dtype=float)
            df.loc[sub.index, change_cols] = _compute_annual_change(times, suvr)

        print(f"  {name}: refitted, {dropped} subjects have too few scans for a slope")
    return df


def report(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Prints the subjects whose SUVR change moved.

    Args:
        before (pd.DataFrame): Compiled dataset as it was on disk.
        after (pd.DataFrame): Compiled dataset after the drops and the refit.
    """
    for name, (_, change_prefix, _) in FAMILIES.items():
        cols = match(before, change_prefix)
        old  = before.groupby("id", sort=False)[cols].first()
        new  = after.groupby("id", sort=False)[cols].first()

        lost  = old.notna().any(axis=1) & new.isna().all(axis=1)
        same  = pd.Series(np.isclose(old, new, equal_nan=True).all(axis=1), index=old.index)
        moved = ~same & ~lost

        print(f"\n{name}: {lost.sum()} subjects lost change, {moved.sum()} refitted to a new value")
        for subject in old.index[lost]:
            print(f"  {subject}: lost, under {MIN_SESSIONS} scans left")
        for subject in old.index[moved]:
            o = np.nanmean(old.loc[subject])
            n = np.nanmean(new.loc[subject])
            print(f"  {subject}: mean {o:+.5f} -> {n:+.5f} per year")


def main() -> None:
    """Applies the exclusions to the compiled dataset and saves the clean copy."""
    df = pd.read_csv(DATA_PATH, low_memory=False)
    flags = pd.read_csv(FLAG_FILE, low_memory=False)

    print(f"Loaded {len(df)} scans and {len(flags)} flagged scans")
    print("\nDropping excluded SUVR")
    clean = apply_drops(df, flags)
    print("\nRefitting change")
    clean = refit_change(clean)
    report(df, clean)

    clean.to_csv(DATA_PATH, index=False)
    print(f"\nSaved: {DATA_PATH}  ({len(clean)} rows)")


if __name__ == "__main__":
    main()

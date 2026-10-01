#!/usr/bin/env python3
"""Harmonizes the Hurst exponent across cohorts with ComBat.

ComBat (Fortin et al., 2017) removes the ADNI and BACS scanner effect per feature while
preserving the covariates for fMRI data. 
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neuroCombat import neuroCombat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_qc_exclusions import match

# Configure
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data/compiled_dataset.csv"          # read only
OUT_PATH  = REPO_ROOT / "data/compiled_dataset_combat.csv"   # written

BATCH = "cohort"

# Covariates ComBat preserves
PROTECT_CATEGORICAL = ["sex", "diagnosis"]
PROTECT_CONTINUOUS  = ["edu", "amyloid_centiloids", "age_at_fmri", "mean_fd",
                       "suvr_meta_temporal"]

# ComBat settings
MEAN_ONLY  = False   # True adjusts the cohort means only
PARAMETRIC = True
EB         = True

# ComBat cant take missing values so drop rows with missing covars
BLANK_UNHARMONIZED = True

# Meta ROIs each harmonized on its own 
META_ROIS = ["meta_temporal", "meta_temporal_no_inferior_temporal",
             "meta_temporal_no_middle_temporal",
             "meta_temporal_hemi", "meta_temporal_no_middle_temporal_hemi"]

# Harmonizes prefixes on their own so a QC dropped atlas (e.g. dropped DK regions) does not blank the meta ROI
PREFIXES = ("hurst_dk_", *(f"hurst_{roi}" for roi in META_ROIS))

# Feature summarised before and after
SUMMARY_FEATURE = "hurst_meta_temporal_hemi"


def feature_cols(df: pd.DataFrame, prefix: str) -> list[str]:
    """Collects the columns of one feature block.

    Args:
        df (pd.DataFrame): Compiled dataset.
        prefix (str): Column name or prefix making up the block.

    Returns:
        list[str]: Matching column names, in dataset order.
    """
    # An exact column name takes only that column so a variant ROI is not brought in
    return [prefix] if prefix in df.columns else match(df, prefix)


def build_covars(df: pd.DataFrame) -> pd.DataFrame:
    """Assembles the batch column and the protected covariates.

    Args:
        df (pd.DataFrame): Baseline rows.

    Returns:
        pd.DataFrame: One row per sample, with BATCH and every protected covariate.
    """
    covars = pd.DataFrame(index=df.index)
    covars[BATCH] = df[BATCH]
    for col in PROTECT_CATEGORICAL + PROTECT_CONTINUOUS:
        covars[col] = df[col]
    return covars


def harmonize_block(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Runs ComBat on one feature block.

    Args:
        df (pd.DataFrame): Compiled dataset.
        cols (list): Feature columns harmonized together.

    Returns:
        pd.DataFrame: The dataset with this block harmonized.
    """
    df = df.copy()
    scope  = df["timepoint"] == 1
    covars = build_covars(df)
    usable = scope & df[cols].notna().all(axis=1) & covars.notna().all(axis=1)

    print(f"\n{cols[0]}: {len(cols)} features, {usable.sum()} of {scope.sum()} rows usable")
    for cohort, n in df.loc[usable, BATCH].value_counts().items():
        print(f"  {cohort}: {n} rows")

    dropped = scope & ~usable
    if dropped.any():
        missing_feature = dropped & ~df[cols].notna().all(axis=1)
        missing_covar   = dropped & ~covars.notna().all(axis=1)
        print(f"  dropped {dropped.sum()} rows "
              f"({missing_feature.sum()} missing a feature, "
              f"{missing_covar.sum()} missing a covariate)")

    result = neuroCombat(dat=df.loc[usable, cols].T,
                         covars=covars[usable],
                         batch_col=BATCH,
                         categorical_cols=PROTECT_CATEGORICAL,
                         continuous_cols=PROTECT_CONTINUOUS,
                         # EB pools the correction across regions so a one region block skips it
                         eb=EB and len(cols) > 1,
                         parametric=PARAMETRIC,
                         mean_only=MEAN_ONLY)

    df.loc[usable, cols] = np.asarray(result["data"]).T
    if BLANK_UNHARMONIZED:
        df.loc[dropped, cols] = np.nan
    return df


def report(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Prints the cohort gap in the summary feature before and after ComBat.

    Args:
        before (pd.DataFrame): Compiled dataset as it sits on disk.
        after (pd.DataFrame): The harmonized dataset.
    """
    print(f"\nCohort means: before -> after ({SUMMARY_FEATURE})")
    cohorts = sorted(before[BATCH].dropna().unique())
    for cohort in cohorts:
        old = before.loc[before[BATCH] == cohort, SUMMARY_FEATURE]
        new = after.loc[after[BATCH] == cohort, SUMMARY_FEATURE]
        print(f"  {cohort}: {old.mean():.4f} (SD {old.std():.4f})"
              f"  ->  {new.mean():.4f} (SD {new.std():.4f})")

    # Cohort gap in pooled SD units
    for name, d in (("before", before), ("after", after)):
        groups = [d.loc[d[BATCH] == c, SUMMARY_FEATURE].dropna() for c in cohorts]
        gap = (groups[0].mean() - groups[1].mean()) / np.sqrt(np.mean([g.var() for g in groups]))
        print(f"  cohort gap {name}: {gap:+.3f} SD")


def main() -> None:
    """Harmonizes every Hurst block and saves the copy."""
    raw = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"Loaded {len(raw)} scans from {raw['id'].nunique()} subjects")

    df = raw
    for prefix in PREFIXES:
        df = harmonize_block(df, feature_cols(df, prefix))

    report(raw, df)

    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved: {OUT_PATH}  ({len(df)} rows)")


if __name__ == "__main__":
    main()

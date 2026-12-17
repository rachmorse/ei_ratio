"""Harmonizes the Hurst exponent across cohorts with ComBat.

ComBat (Fortin et al., 2017) removes the ADNI and BACS scanner effect per feature while
preserving the covariates for fMRI data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neuroCombat import neuroCombat

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import COMBAT_DATASET, COMPILED_DATASET
from shared.log_utils import run_log_path, setup_logging

# Import functions from apply_qc_exclusions.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_qc_exclusions import match

# Configure
DEBUG = False  # Show debug messages

BATCH = "cohort"

# Covariates ComBat preserves
PROTECT_CATEGORICAL = ["sex", "diagnosis"]
PROTECT_CONTINUOUS = ["edu", "amyloid_centiloids", "age_at_fmri", "mean_fd", "suvr_meta_temporal"]

# ComBat settings
MEAN_ONLY = False  # True adjusts the cohort means only
PARAMETRIC = True
EB = True

# ComBat can't take missing values. True blanks the block in baseline rows left out for a missing feature or covariate
BLANK_UNHARMONIZED = True

# Meta ROIs each harmonized on its own
META_ROIS = ["meta_temporal", "meta_temporal_hemi"]

# Harmonizes each prefix on its own to keep a QC dropped atlas (e.g., dropped DK regions) from blanking the meta ROI
PREFIXES = ("hurst_dk_", *(f"hurst_{roi}" for roi in META_ROIS))

# Feature summarised before and after
SUMMARY_FEATURE = "hurst_meta_temporal_hemi"


def feature_cols(df: pd.DataFrame, prefix: str) -> list[str]:
    """Collects the columns of one feature block.

    Args:
        df: Compiled dataset.
        prefix: Column name or prefix making up the block.

    Returns:
        Matching column names in dataset order.
    """
    # An exact column name takes only that column. This keeps a variant ROI out
    return [prefix] if prefix in df.columns else match(df, prefix)


def build_covars(df: pd.DataFrame) -> pd.DataFrame:
    """Assembles the batch column and the protected covariates.

    Args:
        df: Baseline rows.

    Returns:
        One row per sample holding BATCH and every protected covariate.
    """
    covars = pd.DataFrame(index=df.index)
    covars[BATCH] = df[BATCH]
    for col in PROTECT_CATEGORICAL + PROTECT_CONTINUOUS:
        covars[col] = df[col]
    return covars


def harmonize_block(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Runs ComBat on one feature block.

    Args:
        df: Compiled dataset.
        cols: Feature columns harmonized together.

    Returns:
        The dataset with this block harmonized.
    """
    df = df.copy()
    scope = df["timepoint"] == 1
    covars = build_covars(df)
    usable = scope & df[cols].notna().all(axis=1) & covars.notna().all(axis=1)

    print(f"\n{cols[0]}: {len(cols)} features, {usable.sum()} of {scope.sum()} rows usable")
    for cohort, n in df.loc[usable, BATCH].value_counts().items():
        print(f"  {cohort}: {n} rows")

    dropped = scope & ~usable
    if dropped.any():
        missing_feature = dropped & ~df[cols].notna().all(axis=1)
        missing_covar = dropped & ~covars.notna().all(axis=1)
        print(
            f"  dropped {dropped.sum()} rows "
            f"({missing_feature.sum()} missing a feature, "
            f"{missing_covar.sum()} missing a covariate)"
        )

    result = neuroCombat(
        dat=df.loc[usable, cols].T,
        covars=covars[usable],
        batch_col=BATCH,
        categorical_cols=PROTECT_CATEGORICAL,
        continuous_cols=PROTECT_CONTINUOUS,
        # EB pools the correction across regions. A one region block skips it
        eb=EB and len(cols) > 1,
        parametric=PARAMETRIC,
        mean_only=MEAN_ONLY,
    )

    df.loc[usable, cols] = np.asarray(result["data"]).T
    if BLANK_UNHARMONIZED:
        df.loc[dropped, cols] = np.nan
    return df


def report(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Prints the cohort gap in the summary feature before and after ComBat.

    Args:
        before: Compiled dataset as it sits on disk.
        after: The harmonized dataset.
    """
    print(f"\nCohort means: before -> after ({SUMMARY_FEATURE})")
    cohorts = sorted(before[BATCH].dropna().unique())
    for cohort in cohorts:
        old = before.loc[before[BATCH] == cohort, SUMMARY_FEATURE]
        new = after.loc[after[BATCH] == cohort, SUMMARY_FEATURE]
        print(f"  {cohort}: {old.mean():.4f} (SD {old.std():.4f})  ->  {new.mean():.4f} (SD {new.std():.4f})")

    # Cohort gap in pooled SD units
    for name, d in (("before", before), ("after", after)):
        groups = [d.loc[d[BATCH] == c, SUMMARY_FEATURE].dropna() for c in cohorts]
        gap = (groups[0].mean() - groups[1].mean()) / np.sqrt(np.mean([g.var() for g in groups]))
        print(f"  cohort gap {name}: {gap:+.3f} SD")


def main() -> None:
    """Harmonizes every Hurst block and saves the copy."""
    setup_logging(run_log_path(__file__, "harmonize_combat", None), DEBUG)

    raw = pd.read_csv(COMPILED_DATASET, low_memory=False)
    print(f"Loaded {len(raw)} scans from {raw['id'].nunique()} subjects")

    df = raw
    for prefix in PREFIXES:
        df = harmonize_block(df, feature_cols(df, prefix))

    report(raw, df)

    df.to_csv(COMBAT_DATASET, index=False)
    print(f"\nSaved: {COMBAT_DATASET}  ({len(df)} rows)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Builds the Table 1 demographics table for the analysis cohort."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Configure
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data/compiled_dataset_combat.csv"
OUT_FILE  = REPO_ROOT / "tables/demographics.csv"

# Meta temporal H - the average of the left and right hemisphere H
META_HURST = "hurst_meta_temporal_hemi"

# Subs need these variables to be in the analysis cohort
SAMPLE_VARS = [META_HURST, "suvr_meta_temporal", "amyloid_centiloids"]
APOE_CARRIERS = ["E3E4", "E4E4"]


def load_sample() -> tuple:
    """Loads the baseline analysis sample and its full longitudinal rows.

    Returns:
        tuple: The baseline analysis frame (one row per subject) and the
            longitudinal frame holding every timepoint of those same subjects.
    """
    df = pd.read_csv(DATA_PATH)
    base = df[df["timepoint"] == 1].dropna(subset=SAMPLE_VARS)
    longitudinal = df[df["id"].isin(base["id"])]
    return base, longitudinal


def mean_sd(series: pd.Series, digits: int = 1) -> str:
    """Formats a numeric series as 'mean (SD)'.

    Args:
        series (pd.Series): Numeric values to summarize.
        digits (int): Decimal places to show, raised for small-scale measures.

    Returns:
        str: The formatted 'mean (SD)' string.
    """
    return f"{series.mean():.{digits}f} ({series.std():.{digits}f})"


def n_pct(mask: pd.Series, valid: pd.Series = None) -> str:
    """Formats a boolean mask as 'count (percent%)'.

    Args:
        mask (pd.Series): Boolean values flagging the subjects of interest.
        valid (pd.Series): Subjects with data, used as the percent denominator since
            a mask built from a missing value reads as False. Defaults to all.

    Returns:
        str: The formatted 'count (percent%)' string.
    """
    if valid is not None:
        mask = mask[valid]
    return f"{mask.sum()} ({100 * mask.mean():.0f}%)"


def cont_p(base: pd.DataFrame, col: str) -> float:
    """Welch t-test of a continuous variable between the two cohorts.

    Args:
        base (pd.DataFrame): Baseline analysis frame.
        col (str): Continuous column to test.

    Returns:
        float: The two-sided p-value.
    """
    adni = base.loc[base["cohort"] == "adni", col].dropna()
    bacs = base.loc[base["cohort"] == "bacs", col].dropna()
    return stats.ttest_ind(adni, bacs, equal_var=False).pvalue


def cat_p(base: pd.DataFrame, mask: pd.Series, valid: pd.Series = None) -> float:
    """Chi-square test of a binary feature against cohort.

    Args:
        base (pd.DataFrame): Baseline analysis frame.
        mask (pd.Series): Boolean feature to cross-tabulate with cohort.
        valid (pd.Series): Subjects with data to keep. Defaults to all.

    Returns:
        float: The chi-square p-value.
    """
    if valid is not None:
        base, mask = base[valid], mask[valid]
    table = pd.crosstab(base["cohort"], mask)
    return stats.chi2_contingency(table)[1]


def fmt_p(p: float) -> str:
    """Formats a p-value with three decimals, or '<0.001' when tiny.

    Args:
        p (float): The p-value to format.

    Returns:
        str: The formatted p-value string.
    """
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def build_row(label: str, fn, base: pd.DataFrame, p: str = "",
              missing: int = 0, missing_of: str = "") -> dict:
    """Assembles one display row across Total, ADNI, and BACS.

    Args:
        label (str): The variable label shown in the first column.
        fn: A summary function mapping a sub-frame to its display string.
        base (pd.DataFrame): Baseline analysis frame.
        p (str): The p-value cell (blank for header or spacer rows).
        missing (int): Subjects with no data for this variable.
        missing_of (str): Name of the missing measure. Rows sharing a name share one
            lettered footnote in the report.

    Returns:
        dict: The label, the three cohort cells, the p cell, and the missing data.
    """
    return {"Variable": label,
            "Total": fn(base),
            "ADNI": fn(base[base["cohort"] == "adni"]),
            "BACS": fn(base[base["cohort"] == "bacs"]),
            "p": p,
            "Missing": missing,
            "MissingOf": missing_of}


def build_heading(label: str) -> dict:
    """Assembles a section heading row with empty data cells.

    Args:
        label (str): The section name shown in the first column.

    Returns:
        dict: The label and blank cohort and p cells.
    """
    return {"Variable": label, "Total": "", "ADNI": "", "BACS": "", "p": "",
            "Missing": 0, "MissingOf": ""}


def build_table(base: pd.DataFrame, longitudinal: pd.DataFrame) -> pd.DataFrame:
    """Builds the full demographics table.

    Args:
        base (pd.DataFrame): Baseline analysis frame (one row per subject).
        longitudinal (pd.DataFrame): All timepoints of the analysis subjects.

    Returns:
        pd.DataFrame: The demographics table as a display-ready frame.
    """
    carrier = base["apoe_e4"].isin(APOE_CARRIERS)

    # Follow-up is a per subject property, so map each subject's PET count and last visit
    # back onto the baseline frame. The scan count covers everyone, while the follow-up
    # duration and tau change rows only apply to subjects with repeat tau PET
    scans = longitudinal.dropna(subset=["suvr_meta_temporal"])
    n_pet = scans.groupby("id").size()
    max_time = scans.groupby("id")["time"].max()
    # Concat the derived columns in one shot rather than inserting them one by one,
    # which keeps the frame from fragmenting
    derived = pd.DataFrame({"n_pet": base["id"].map(n_pet),
                            "followup": base["id"].map(max_time),
                            "longitudinal": base["suvr_change_meta_temporal"].notna(),
                            "mmse_longitudinal": base["mmse_slope"].notna()},
                           index=base.index)
    base = pd.concat([base, derived], axis=1)
    fu = base[base["longitudinal"]]
    mmse_base = base[base["mmse_bl"].notna()]
    mmse_fu = base[base["mmse_longitudinal"]]

    # Subjects with no data for a variable. The longitudinal rows are left uncounted
    # because the table already reports those subsample sizes
    def miss(col: str) -> int:
        return int(base[col].isna().sum())

    rows = [
        build_row("n", lambda g: str(len(g)), base),

        build_heading("Demographics"),
        build_row("Baseline age, years", lambda g: mean_sd(g["age_at_fmri"]), base,
                  fmt_p(cont_p(base, "age_at_fmri"))),
        build_row("Sex, female", lambda g: n_pct(g["sex"] == "F"), base,
                  fmt_p(cat_p(base, base["sex"] == "F"))),
        build_row("Education, years", lambda g: mean_sd(g["edu"]), base,
                  fmt_p(cont_p(base, "edu"))),
        build_row("APOE e4 carrier",
                  lambda g: n_pct(g["apoe_e4"].isin(APOE_CARRIERS), g["apoe_e4"].notna()), base,
                  fmt_p(cat_p(base, carrier, base["apoe_e4"].notna())),
                  miss("apoe_e4"), "APOE genotype"),
        build_row("Cognitively normal", lambda g: n_pct(g["diagnosis"] == "CN"), base,
                  fmt_p(cat_p(base, base["diagnosis"] == "CN"))),
        build_row("MCI", lambda g: n_pct(g["diagnosis"] == "MCI"), base),
        build_row("Dementia", lambda g: n_pct(g["diagnosis"] == "AD"), base),

        build_heading("Cognition"),
        build_row("Baseline MMSE", lambda g: mean_sd(g["mmse_bl"]), base,
                  fmt_p(cont_p(base, "mmse_bl")), miss("mmse_bl"), "MMSE"),
        build_row("MMSE visits, n",
                  lambda g: (f"{g['mmse_n_visits'].mean():.1f} "
                             f"({int(g['mmse_n_visits'].min())}-{int(g['mmse_n_visits'].max())})"),
                  mmse_base, fmt_p(cont_p(mmse_base, "mmse_n_visits")),
                  miss("mmse_n_visits"), "MMSE"),
        build_row("With longitudinal MMSE", lambda g: n_pct(g["mmse_longitudinal"]), base,
                  fmt_p(cat_p(base, base["mmse_longitudinal"]))),
        build_row("MMSE follow-up, years", lambda g: mean_sd(g["mmse_followup_yrs"]), mmse_fu,
                  fmt_p(cont_p(mmse_fu, "mmse_followup_yrs"))),
        build_row("MMSE change, points/year",
                  lambda g: mean_sd(g["mmse_slope"], 2), mmse_fu,
                  fmt_p(cont_p(mmse_fu, "mmse_slope"))),

        build_heading("Amyloid PET"),
        build_row("Baseline amyloid positive",
                  lambda g: n_pct(g["amyloid_status"] == 1, g["amyloid_status"].notna()), base,
                  fmt_p(cat_p(base, base["amyloid_status"] == 1,
                              base["amyloid_status"].notna())),
                  miss("amyloid_status"), "baseline amyloid"),
        build_row("Baseline amyloid burden, centiloids",
                  lambda g: mean_sd(g["amyloid_centiloids"]), base,
                  fmt_p(cont_p(base, "amyloid_centiloids")),
                  miss("amyloid_centiloids"), "baseline amyloid"),

        build_heading("Tau PET"),
        build_row("Tau PET scans, n",
                  lambda g: f"{g['n_pet'].mean():.1f} ({int(g['n_pet'].min())}-{int(g['n_pet'].max())})",
                  base, fmt_p(cont_p(base, "n_pet"))),
        build_row("With longitudinal tau PET", lambda g: n_pct(g["longitudinal"]), base,
                  fmt_p(cat_p(base, base["longitudinal"]))),
        build_row("Tau PET follow-up, years", lambda g: mean_sd(g["followup"]), fu,
                  fmt_p(cont_p(fu, "followup"))),
        build_row("Baseline meta temporal region tau, SUVR",
                  lambda g: mean_sd(g["suvr_meta_temporal"], 2), base,
                  fmt_p(cont_p(base, "suvr_meta_temporal"))),
        build_row("Meta temporal region tau change, SUVR/year",
                  lambda g: mean_sd(g["suvr_change_meta_temporal"], 3), fu,
                  fmt_p(cont_p(fu, "suvr_change_meta_temporal"))),

        build_heading("fMRI"),
        build_row("Meta temporal region Hurst exponent",
                  lambda g: mean_sd(g[META_HURST], 2), base,
                  fmt_p(cont_p(base, META_HURST))),
        build_row("Mean framewise displacement, mm",
                  lambda g: mean_sd(g["mean_fd"], 2), base,
                  fmt_p(cont_p(base, "mean_fd"))),
    ]
    return pd.DataFrame(rows)


def main() -> None:
    """Builds and saves the demographics table."""
    base, longitudinal = load_sample()
    table = build_table(base, longitudinal)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_FILE, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved table: {OUT_FILE}  ({len(table)} rows)")


if __name__ == "__main__":
    main()

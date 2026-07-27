#!/usr/bin/env python3
"""Fits the H x baseline-tau interaction on annual tau (SUVR) change, per ROI, adjusting for
amyloid_centiloids + age_at_fmri + edu + C(diagnosis) + C(sex) + C(cohort). It also fits
single-predictor reference models (tau change ~ H, tau change ~ baseline_tau, baseline_tau ~ H).

All continuous terms are z-scored. Every model is run in the Desikan-Killiany atlas, across the
whole cohort and several subgroups (per cohort, amyloid+, MCI/AD, tau accumulators, and
baseline-tau median splits). Results are printed and written as CSV tables. Brain-surface figures
are written only when MAKE_BRAIN_PLOTS is True.
"""
import os
os.environ["VTK_DEFAULT_RENDER_WINDOW_BACKEND"] = "egl"

import re
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.image import imread
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
from plot_hurst_brain import (
    ATLAS_YABPLOT, DK_ATLAS_FILE, dk_roi_names, _trim_whitespace, _crop_colorbar,
    DK_LABEL_NAMES, DK_SUBCORTICAL_NAMES,
)
from meta_temporal_roi import META_LABELS
from extract_amygdala_suvr import AMYGDALA_ROIS
import yabplot as yab


# Configure
DATA_PATH    = str(REPO_ROOT / "data/compiled_dataset.csv")
ATLASES      = ["dk"]    # atlases to map, top to bottom in fig
YAB_ATLAS    = {"dk": "desikan_killiany"}
ATLAS_TITLE  = {"dk": "Desikan-Killiany"}
OUTPUT_DIR   = REPO_ROOT / "figures"
TABLE_DIR    = REPO_ROOT / "tables"     # CSV result tables for the R Markdown write-up
TABLE_TOP_N  = 8                  # cap each atlas's table at the top N significants (by raw p)
TABLE_COLS   = ["atlas", "roi", "beta", "ci_lo", "ci_hi", "p_raw", "p_fdr", "r2", "n"]
META_TABLE_COLS = ["model", "beta", "ci_lo", "ci_hi", "p_raw", "r2", "n"]
META_SENS_COLS  = ["sample", "beta", "ci_lo", "ci_hi", "p_raw", "r2", "n"]

# Percentiles of H at which the baseline-tau slope is reported in raw units
META_SLOPE_PERCENTILES = [10, 50, 90]
META_SLOPE_COLS = ["percentile", "h", "slope_per_suvr", "slope_per_sd", "n"]

# Meta temporal ROI columns, renamed to short model names
META_RENAME = {
    "hurst_meta_temporal":       "H",
    "suvr_meta_temporal":        "baseline_tau",
    "suvr_change_meta_temporal": "tau_change",
}

# Meta ROI models: (outcome, terms, reported term, label)
META_SPECS = [
    ("baseline_tau", "H",                      "H",                    "Baseline tau ~ H"),
    ("tau_change",   "H",                      "H",                    "Tau change ~ H"),
    ("tau_change",   "baseline_tau",           "baseline_tau",         "Tau change ~ baseline tau"),
    ("tau_change",   "baseline_tau",           "amyloid_centiloids",   "Tau change ~ amyloid"),
    ("tau_change",   "H * baseline_tau",       "H:baseline_tau",       "Tau change ~ baseline tau × H"),
    ("tau_change",   "H * amyloid_centiloids", "H:amyloid_centiloids", "Tau change ~ amyloid × H"),
]
META_DROP_AMYLOID = {"Tau change ~ amyloid × H"}

# MMSE change models: (outcome, terms, reported term, label)
MMSE_SPECS = [
    ("mmse_slope", "H",                "H",                  "MMSE change ~ H"),
    ("mmse_slope", "baseline_tau",     "baseline_tau",       "MMSE change ~ baseline tau"),
    ("mmse_slope", "baseline_tau",     "amyloid_centiloids", "MMSE change ~ baseline tau [amyloid β]"),
    ("mmse_slope", "tau_change",       "tau_change",         "MMSE change ~ tau change"),
    ("mmse_slope", "H * baseline_tau", "H:baseline_tau",     "MMSE change ~ baseline tau × H"),
]

MAKE_BRAIN_PLOTS   = False   # True makes the plot

# Restricted sample (optional): amyloid-positive, MCI/AD subjects
RESTRICT_AMYLOID_STATUS = 1
RESTRICT_DIAGNOSIS      = ["MCI", "AD"]

APOE_CARRIERS = ["E3E4", "E4E4"]

CONTINUOUS  = ["amyloid_centiloids", "age_at_fmri", "edu"]
CATEGORICAL = ["diagnosis", "sex", "cohort"]

PVAL_CMAP  = "autumn"     
BETA_CMAP  = "RdBu_r"     
FDR_METHOD = "fdr_bh"
FDR_ALPHA  = 0.05         


def zscore(series: pd.Series) -> pd.Series:
    """Standardizes a given variable.

    Args:
        series (pd.Series): Numeric values to standardize.

    Returns:
        pd.Series: The standardized series.
    """
    return (series - series.mean()) / series.std(ddof=0)


def model_formula(terms: str, outcome: str, categorical: list = None) -> str:
    """Builds the full model formula: outcome ~ terms + all covariates.

    Used both to fit (with outcome="y" on the renamed frame) and to display the
    exact model above each printed table.

    Args:
        terms (str): The predictor term(s) of interest, e.g. "H * baseline_tau" or "H".
        outcome (str): The dependent-variable column name.
        categorical (list): Categorical covariates to adjust for (defaults to CATEGORICAL).

    Returns:
        str: The patsy formula string, with continuous and categorical covariates appended.
    """
    categorical = CATEGORICAL if categorical is None else categorical
    covariates = CONTINUOUS + [f"C({c})" for c in categorical]
    return f"{outcome} ~ {terms} + " + " + ".join(covariates)


def _result_row(roi_name: str, fit, term: str) -> dict:
    """Extracts the standardized stats for one model term into a result row.

    Args:
        roi_name (str): The ROI's anatomical name.
        fit: A fitted statsmodels OLS result.
        term (str): The design-matrix term to report (e.g. "H:baseline_tau" or "H").

    Returns:
        dict: The ROI name, beta, 95% CI, raw p-value, model R^2 and n.
    """
    ci_lo, ci_hi = fit.conf_int().loc[term]
    return {
        "roi":   roi_name,
        "beta":  fit.params[term],
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": fit.pvalues[term],
        "r2":    fit.rsquared,
        "n":     int(fit.nobs),
    }


def _fdr_frame(rows: list) -> pd.DataFrame:
    """Assembles per-ROI result rows into an FDR-corrected, p-sorted frame.

    Args:
        rows (list): Result dicts from _result_row, one per ROI.

    Returns:
        pd.DataFrame: A results data frame with an added p_fdr column, sorted by raw p-value.
    """
    res = pd.DataFrame(rows)
    res["p_fdr"] = multipletests(res["p_raw"], method=FDR_METHOD)[1]
    return res.sort_values("p_raw").reset_index(drop=True)


def print_result(res: pd.DataFrame, title: str, formula: str,
                 show_all: bool = False) -> None:
    """Prints a results table with its full model formula and FDR summary.

    Args:
        res (pd.DataFrame): A results frame from run_analysis / run_single (sorted by raw p).
        title (str): A short label for the block (e.g. atlas or subgroup name).
        formula (str): The full model formula fit for every ROI in the block.
        show_all (bool): If True, print every region instead of only the top 10.
    """
    n_sig = int((res["p_fdr"] < FDR_ALPHA).sum())
    caption = "all regions" if show_all else "top 10 by raw p"
    print(f"\n{title} — n={res['n'].iloc[0]}, {n_sig} / {len(res)} regions "
          f"FDR-sig (q < {FDR_ALPHA})  [{caption}]")
    print(f"  model: {formula}")
    to_show = res if show_all else res.head(10)
    with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
        print(to_show.to_string(index=False))


def load_base() -> pd.DataFrame:
    """Loads the baseline-row from DATA_PATH.

    Returns:
        pd.DataFrame: The baseline-timepoint rows of the compiled dataset.
    """
    base = pd.read_csv(DATA_PATH)
    return base[base["timepoint"] == 1]


def resolve_rois(atlas: str) -> list:
    """Matches SUVR outcome and Hurst predictor ROIs by anatomical name.

    Args:
        atlas (str): Atlas identifier ("dk").

    Returns:
        list: Dicts with keys name, outcome_index and predictor_index (1-based
            column indices) for every ROI present in both maps.
    """
    outcome_names   = dk_roi_names(DK_ATLAS_FILE, include_subcortical=False)  # 68 cortical
    predictor_names = dk_roi_names(DK_ATLAS_FILE, include_subcortical=True)   # 82 incl. subcortical
    pred_idx = {name: i for i, name in enumerate(predictor_names, start=1)}
    return [{"name": name, "outcome_index": i, "predictor_index": pred_idx[name]}
            for i, name in enumerate(outcome_names, start=1) if name in pred_idx]


def fit_interaction(base: pd.DataFrame, roi: dict, atlas: str,
                    categorical: list = None) -> dict:
    """Fits H:baseline-tau interaction in a linear reg for one ROI.

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).
        roi (dict): A ROI entry from resolve_rois.
        atlas (str): Atlas identifier ("dk").
        categorical (list): Categorical covariates to adjust for.

    Returns:
        dict: The ROI name, the standardized H:baseline_tau interaction beta,
            its raw p-value and the number of subjects fit.
    """
    categorical = CATEGORICAL if categorical is None else categorical
    p = atlas
    src = {
        "y":            f"suvr_change_{p}_{roi['outcome_index']}",
        "H":            f"hurst_{p}_{roi['predictor_index']}",
        "baseline_tau": f"suvr_{p}_{roi['outcome_index']}",
    }
    work = base[list(src.values()) + CONTINUOUS + categorical].dropna().copy()
    work = work.rename(columns={v: k for k, v in src.items()})
    for col in ["y", "H", "baseline_tau"] + CONTINUOUS:
        work[col] = zscore(work[col])

    fit = smf.ols(model_formula("H * baseline_tau", "y", categorical), data=work).fit()
    return _result_row(roi["name"], fit, "H:baseline_tau")


def run_analysis(atlas: str) -> pd.DataFrame:
    """Fits the interaction model for every ROI and adds FDR-corrected p-values.

    Args:
        atlas (str): Atlas identifier ("dk").

    Returns:
        pd.DataFrame: A results data frame (ROI, beta, p_raw, n, p_fdr) sorted by raw p-value.
    """
    base = load_base()
    return _fdr_frame([fit_interaction(base, pc, atlas) for pc in resolve_rois(atlas)])


def fit_single(base: pd.DataFrame, roi: dict, atlas: str, predictor: str,
               outcome: str = "suvr_change") -> dict:
    """Fits a single-predictor linear reg (outcome ~ predictor + covariates) for one ROI.

    Companion to fit_interaction: the same covariate adjustment and z-scoring, but with
    just one main predictor and no interaction. 

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).
        roi (dict): A ROI entry from resolve_rois.
        atlas (str): Atlas identifier ("dk").
        predictor (str): "baseline_tau" or "H". 
        outcome (str): "suvr_change" or "baseline_tau".

    Returns:
        dict: The ROI name, beta, 95% CI, raw p-value, R^2 and n.
    """
    p = atlas
    col = {
        "suvr_change":  f"suvr_change_{p}_{roi['outcome_index']}",
        "baseline_tau": f"suvr_{p}_{roi['outcome_index']}",
        "H":            f"hurst_{p}_{roi['predictor_index']}",
    }
    src = {"y": col[outcome], predictor: col[predictor]}
    work = base[list(src.values()) + CONTINUOUS + CATEGORICAL].dropna().copy()
    work = work.rename(columns={v: k for k, v in src.items()})
    for c in ["y", predictor] + CONTINUOUS:
        work[c] = zscore(work[c])

    fit = smf.ols(model_formula(predictor, "y", CATEGORICAL), data=work).fit()
    return _result_row(roi["name"], fit, predictor)


def run_single(atlas: str, predictor: str, outcome: str = "suvr_change") -> pd.DataFrame:
    """Fits a single-predictor reference model for every ROI and FDR-corrects.

    Args:
        atlas (str): Atlas identifier ("dk").
        predictor (str): "baseline_tau" or "H".
        outcome (str): "suvr_change" or "baseline_tau".

    Returns:
        pd.DataFrame: A results df (ROI, beta, p_raw, n, p_fdr) sorted by raw p-value.
    """
    base = load_base()
    return _fdr_frame([fit_single(base, pc, atlas, predictor, outcome)
                       for pc in resolve_rois(atlas)])


def meta_constituent_rois(atlas: str) -> list:
    """Finds the ROIs in the meta temporal ROI.

    Args:
        atlas (str): Atlas identifier ("dk").

    Returns:
        list: ROI entries (name, outcome_index, predictor_index).
    """
    cortical = set()
    for lab in META_LABELS:
        if 1001 <= lab <= 1035:
            cortical.add(f"L_{DK_LABEL_NAMES[lab - 1000]}")
        elif 2001 <= lab <= 2035:
            cortical.add(f"R_{DK_LABEL_NAMES[lab - 2000]}")

    hurst_names = dk_roi_names(DK_ATLAS_FILE, include_subcortical=True)
    amygdala = [{"name": region, "outcome_index": idx,
                 "predictor_index": hurst_names.index(DK_SUBCORTICAL_NAMES[label]) + 1}
                for region, (label, idx) in AMYGDALA_ROIS.items()]

    return [roi for roi in resolve_rois(atlas) if roi["name"] in cortical] + amygdala


def run_meta_constituents(atlas: str) -> pd.DataFrame:
    """Fits the H x baseline_tau interaction for each meta ROI constituent region.

    Args:
        atlas (str): Atlas identifier ("dk").

    Returns:
        pd.DataFrame: A results data frame (ROI, beta, p_raw, n, p_fdr) sorted by raw p-value.
    """
    base = load_base()
    return _fdr_frame([fit_interaction(base, roi, atlas) for roi in meta_constituent_rois(atlas)])


def fit_meta(base: pd.DataFrame, outcome: str, terms: str, term: str, label: str,
             drop_amyloid: bool = False) -> dict:
    """Fits one meta temporal ROI model and returns the stats for the term of interest.

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).
        outcome (str): Outcome column ("baseline_tau" or "tau_change").
        terms (str): Predictor term(s), e.g. "H" or "H * baseline_tau".
        term (str): The design-matrix term to report (e.g. "H:baseline_tau").
        label (str): Readable model name for the table.
        drop_amyloid (bool): Drops amyloid from the covariates when it is the predictor.

    Returns:
        dict: The model label, beta, 95% CI, raw p-value, R^2 and n.
    """
    continuous = [c for c in CONTINUOUS if not (drop_amyloid and c == "amyloid_centiloids")]
    work = base.rename(columns=META_RENAME)

    term_vars = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", terms)
    cols = list({outcome, *term_vars} | set(continuous) | set(CATEGORICAL))
    work = work[cols].dropna().copy()
    for col in {outcome, *term_vars} | set(continuous):
        work[col] = zscore(work[col])

    formula = f"{outcome} ~ " + " + ".join([terms] + continuous +
                                           [f"C({c})" for c in CATEGORICAL])
    fit = smf.ols(formula, data=work).fit()
    ci_lo, ci_hi = fit.conf_int().loc[term]
    return {"model": label, "beta": fit.params[term], "ci_lo": ci_lo, "ci_hi": ci_hi,
            "p_raw": fit.pvalues[term], "r2": fit.rsquared, "n": int(fit.nobs)}


def run_meta(base: pd.DataFrame = None) -> pd.DataFrame:
    """Fits the six meta temporal ROI models (no FDR, single ROI).

    Args:
        base (pd.DataFrame): Baseline-row data frame, defaults to the whole baseline sample.

    Returns:
        pd.DataFrame: A results frame with one row per model, in table display order.
    """
    base = load_base() if base is None else base
    rows = [fit_meta(base, o, t, term, lab, drop_amyloid=lab in META_DROP_AMYLOID)
            for o, t, term, lab in META_SPECS]
    return pd.DataFrame(rows)[META_TABLE_COLS]


def run_meta_split() -> None:
    """Prints the meta ROI models within the high and low halves of the meta
    ROI baseline tau (median split). Exploratory print only.
    """
    base = load_base()
    tau = base["suvr_meta_temporal"]
    median = tau.median()
    groups = [("High meta baseline tau", base[tau > median]),
              ("Low meta baseline tau",  base[tau < median])]
    for label, subset in groups:
        res = run_meta(subset)
        print(f"\n{label} (median split, n={len(subset)}):")
        with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
            print(res.to_string(index=False))


def run_meta_simple_slopes(base: pd.DataFrame = None) -> pd.DataFrame:
    """Evaluates the baseline-tau slope at percentiles of H, in raw units.

    The interaction is refit without z-scoring, so the slope reads as SUVR/year
    of tau change per SUVR of baseline tau. 

    Args:
        base (pd.DataFrame): Baseline-row data frame, defaults to the whole baseline sample.

    Returns:
        pd.DataFrame: One row per percentile in META_SLOPE_PERCENTILES, with the
            H value there and the slope expressed per SUVR and per SD of baseline tau.
    """
    base = load_base() if base is None else base
    work = base.rename(columns=META_RENAME)
    work = work[["tau_change", "H", "baseline_tau"] + CONTINUOUS + CATEGORICAL].dropna()

    formula = ("tau_change ~ H * baseline_tau + "
               + " + ".join(CONTINUOUS + [f"C({c})" for c in CATEGORICAL]))
    fit = smf.ols(formula, data=work).fit()
    b_tau, b_int = fit.params["baseline_tau"], fit.params["H:baseline_tau"]
    tau_sd = work["baseline_tau"].std(ddof=0)

    rows = []
    for pct in META_SLOPE_PERCENTILES:
        h = work["H"].quantile(pct / 100)
        # Slope of tau change on baseline tau at this level of H
        slope = b_tau + b_int * h
        rows.append({"percentile": pct, "h": h, "slope_per_suvr": slope,
                     "slope_per_sd": slope * tau_sd, "n": int(fit.nobs)})
    return pd.DataFrame(rows)[META_SLOPE_COLS]


def drop_meta_influential(base: pd.DataFrame, n_drop: int) -> pd.DataFrame:
    """Drops the n_drop subjects with the largest Cook's distance in the meta ROI interaction fit.

    Influence is ranked from the H x baseline-tau interaction model on the meta
    temporal ROI, so the same subjects are removed for every meta model.

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).
        n_drop (int): Number of highest-influence subjects to drop.

    Returns:
        pd.DataFrame: The baseline-row frame with the n_drop most influential subjects removed.
    """
    work = base.rename(columns=META_RENAME)
    fit_cols = ["tau_change", "H", "baseline_tau"] + CONTINUOUS
    work = work[fit_cols + CATEGORICAL].dropna().copy()
    for col in fit_cols:
        work[col] = zscore(work[col])
    formula = ("tau_change ~ H * baseline_tau + "
               + " + ".join(CONTINUOUS + [f"C({c})" for c in CATEGORICAL]))
    cooks = smf.ols(formula, data=work).fit().get_influence().cooks_distance[0]
    return base.drop(work.index[np.argsort(cooks)[-n_drop:]])


def print_meta(res: pd.DataFrame, label: str, out: Path) -> None:
    """Prints a meta ROI results frame and writes it to CSV.

    Args:
        res (pd.DataFrame): A meta results frame from run_meta.
        label (str): A short label for the block header.
        out (Path): Destination CSV path.
    """
    print(f"\n{label} (n={int(res['n'].iloc[0])}):")
    with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
        print(res.to_string(index=False))
    res.to_csv(out, index=False)
    print(f"Saved table: {out}  ({len(res)} rows)")


def run_meta_sensitivity(base: pd.DataFrame = None) -> pd.DataFrame:
    """Refits the H x baseline-tau meta interaction across robustness subsamples.

    Args:
        base (pd.DataFrame): Baseline-row data frame, defaults to the whole baseline sample.

    Returns:
        pd.DataFrame: A frame with one row per subsample for the H:baseline_tau interaction term.
    """
    base = load_base() if base is None else base
    tau = base["suvr_meta_temporal"]
    median = tau.median()
    carrier = base["apoe_e4"].isin(APOE_CARRIERS)
    genotyped = base["apoe_e4"].notna()
    samples = [
        ("Whole cohort",         base),
        ("ADNI",                 base[base["cohort"] == "adni"]),
        ("BACS",                 base[base["cohort"] == "bacs"]),
        ("Cognitively normal",   base[base["diagnosis"] == "CN"]),
        ("Amyloid-positive",     base[base["amyloid_status"] == RESTRICT_AMYLOID_STATUS]),
        ("APOE e4 carrier",      base[carrier]),
        ("APOE e4 non-carrier",  base[genotyped & ~carrier]),
        ("High baseline tau",    base[tau > median]),
        ("Low baseline tau",     base[tau < median]),
    ]
    rows = []
    for name, subset in samples:
        r = fit_meta(subset, "tau_change", "H * baseline_tau", "H:baseline_tau", name)
        r["sample"] = r.pop("model")
        rows.append(r)
    return pd.DataFrame(rows)[META_SENS_COLS]


def run_replication(atlas: str) -> None:
    """Fits the H x baseline_tau interaction split by cohort.
    
    Args:
        atlas (str): Atlas identifier ("dk").
    """
    base = load_base()
    rois = resolve_rois(atlas)
    cats = [c for c in CATEGORICAL if c != "cohort"]   # Exclude cohort from covariates
    formula = model_formula("H * baseline_tau", "suvr_change", categorical=cats)

    for cohort in sorted(base["cohort"].dropna().unique()):
        sub = base[base["cohort"] == cohort]
        res = _fdr_frame([fit_interaction(sub, pc, atlas, categorical=cats) for pc in rois])
        print_result(res, f"[{cohort}]", formula)


def run_restricted(base: pd.DataFrame, atlas: str) -> pd.DataFrame:
    """Fits the H x baseline_tau interaction on a restricted sample (e.g. amyloid-positive,
    or MCI/AD).

    Args:
        base (pd.DataFrame): A (subset) baseline-row data frame.
        atlas (str): Atlas identifier ("dk").

    Returns:
        pd.DataFrame: A results data frame (ROI, beta, p_raw, n, p_fdr) sorted by raw p-value.
    """
    res = _fdr_frame([fit_interaction(base, pc, atlas) for pc in resolve_rois(atlas)])
    print_result(res, f"--- {ATLAS_TITLE[atlas]} ---",
                 model_formula("H * baseline_tau", "suvr_change"))
    return res


def _mean_over(base: pd.DataFrame, prefix: str) -> pd.Series:
    """Per-subject mean of every column whose name starts with prefix.

    Args:
        base (pd.DataFrame): Baseline-row data frame.
        prefix (str): Column-name prefix (e.g. "suvr_dk_" or "suvr_change_dk_").

    Returns:
        pd.Series: A per-subject Series of the row means over the matching columns.
    """
    # Exclude the appended amygdala columns so the mean stays over the 68 cortical ROIs
    amygdala = {f"suvr_dk_{i}" for _, i in AMYGDALA_ROIS.values()} | \
               {f"suvr_change_dk_{i}" for _, i in AMYGDALA_ROIS.values()}
    cols = [c for c in base.columns if c.startswith(prefix) and c not in amygdala]
    return base[cols].mean(axis=1)


def run_subgroup(subset: pd.DataFrame, description: str) -> dict:
    """Prints a section header and fits the interaction per atlas on a subgroup.

    Args:
        subset (pd.DataFrame): The subgroup's baseline-row data frame.
        description (str): Text describing the subgroup, printed as the section header.

    Returns:
        dict: Atlas identifier to its results frame.
    """
    print("\n" + "=" * 70)
    print(description)
    return {atlas: run_restricted(subset, atlas) for atlas in ATLASES}


def export_table(res_by_parc: dict, out_file: Path, top_n: int = None,
                 sig_only: bool = False) -> Path:
    """Writes a tidy CSV of per-atlas results for the R Markdown write-up.

    Row selection per atlas (applied in this order):
      - sig_only: keep only FDR-surviving ROIs (p_fdr < FDR_ALPHA).
      - top_n: keep the top_n smallest-raw-p ROIs.
      - neither: keep every ROI.

    Args:
        res_by_parc (dict): Mapping of atlas identifier to its results frame.
        out_file (Path): Destination CSV path.
        top_n (int): Optional cap on the number of smallest-raw-p ROIs per atlas.
        sig_only (bool): If True, keep only FDR-significant ROIs before applying top_n.

    Returns:
        Path: The path to the saved CSV.
    """
    frames = []
    for atlas, res in res_by_parc.items():
        rows = res[res["p_fdr"] < FDR_ALPHA] if sig_only else res
        rows = rows.sort_values("p_raw")
        if top_n is not None:
            rows = rows.head(top_n)
        rows = rows.copy()
        rows.insert(0, "atlas", ATLAS_TITLE[atlas])
        frames.append(rows[TABLE_COLS])
    table = pd.concat(frames, ignore_index=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_file, index=False)
    print(f"Saved table: {out_file}  ({len(table)} rows)")
    return out_file


def render_views(roi_values: dict, cortical_atlas: str, colormap, vminmax: list,
                 temp_path: Path, style: str = "matte") -> list:
    """Paints one roi->value map onto the brain and returns the view images. Once per panel.

    Renders the cortical views for one analysis type.

    Args:
        roi_values (dict): Mapping of ROI name to the value to colour.
        cortical_atlas (str): yabplot cortical mesh identifier.
        colormap: Matplotlib colormap object.
        vminmax (list): [vmin, vmax] colour range.
        temp_path (Path): Scratch directory for the per-view PNGs.
        style (str): yabplot rendering style.

    Returns:
        list: Five trimmed image arrays (left lateral, left medial, inferior,
            right medial, right lateral).
    """
    yab_cortical = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))
    cortical_data = {r: roi_values[r] for r in yab_cortical if r in roi_values}
    print(f"  Cortical ROIs mapped: {len(cortical_data)} / {len(yab_cortical)}")

    shared = dict(data=cortical_data, atlas=cortical_atlas, vminmax=vminmax,
                  cmap=colormap, bmesh="midthickness", figsize=(6, 6),
                  style=style, display_type="object")
    views = ["left_lateral", "left_medial", "inferior","right_medial", "right_lateral"]
    arrs = []
    for view in views:
        png = temp_path / f"{view}.png"
        plotter = yab.plot_cortical(views=[view], **shared)
        plotter.screenshot(str(png), transparent_background=True, scale=5)
        plotter.close()
        arrs.append(_trim_whitespace(_crop_colorbar(imread(str(png)))))
    return arrs


def build_panel(res: pd.DataFrame, atlas: str, kind: str, temp_root: Path) -> dict:
    """Picks the colours/scale for one atlas (pval vs beta), then calls render_views. Once per panel.

    Renders one panel (a p-value or a beta map) for one atlas.

    Args:
        res (pd.DataFrame): Results frame from run_analysis.
        atlas (str): Atlas identifier ("dk").
        kind (str): "pval" for -log10(p) or "beta" for the signed interaction beta.
        temp_root (Path): Scratch directory root for the rendered views.

    Returns:
        dict: The rendered image arrays, colormap, vmin, vmax and colorbar label.
    """
    sigs = res[res["p_fdr"] < FDR_ALPHA]
    if sigs.empty:
        raise ValueError(f"No regions survive FDR (q < {FDR_ALPHA}) for {atlas}; nothing to map.")

    if kind == "pval":
        roi_values = {r.roi: -np.log10(r.p_raw) for r in sigs.itertuples()}
        colormap = plt.colormaps[PVAL_CMAP]
        vals = np.array(list(roi_values.values()), float)
        vmin, vmax = float(vals.min()), float(vals.max())
        label = "-log10(raw p)"
    else:
        roi_values = {r.roi: r.beta for r in sigs.itertuples()}
        colormap = plt.colormaps[BETA_CMAP]
        vabs = float(np.max(np.abs(list(roi_values.values()))))
        vmin, vmax = -vabs, vabs   # symmetric so white = 0
        label = "interaction β"

    temp_path = temp_root / f"{atlas}_{kind}"
    temp_path.mkdir(parents=True, exist_ok=True)
    cortical_atlas = ATLAS_YABPLOT[YAB_ATLAS[atlas]]
    arrs = render_views(roi_values, cortical_atlas, colormap, [vmin, vmax], temp_path)
    return {"arrs": arrs, "cmap": colormap, "vmin": vmin, "vmax": vmax, "label": label}


def assemble_panels(panels: list, out_file: Path) -> Path:
    """Lays out the rendered panels into one labelled figure and saves it. Once per figure.

    Args:
        panels (list): Panel dicts from build_panel, each with an added "letter" and "title".
        out_file (Path): Destination PNG path.

    Returns:
        Path: The path to the saved figure.
    """
    ROW_H, GAP, ROW_GAP, LABEL_W, CBAR_W = 3.0, 0.25, 0.4, 0.55, 0.55

    for p in panels:
        scale = ROW_H / max(a.shape[0] for a in p["arrs"])
        p["widths"]  = [a.shape[1] * scale for a in p["arrs"]]
        p["heights"] = [a.shape[0] * scale for a in p["arrs"]]
        p["row_h"]   = max(p["heights"])
        p["content_w"] = LABEL_W + sum(p["widths"]) + GAP * len(p["arrs"]) + CBAR_W

    fig_w = max(p["content_w"] for p in panels)
    fig_h = sum(p["row_h"] for p in panels) + ROW_GAP * (len(panels) - 1)

    fig = plt.figure(figsize=(fig_w, fig_h))
    y_top = fig_h
    for p in panels:
        row_h = p["row_h"]
        row_bottom = y_top - row_h

        fig.text(0.008, (row_bottom + row_h * 0.55) / fig_h, p["letter"],
                 fontsize=17, fontweight="bold", va="center", ha="left")
        fig.text(0.008, (row_bottom + row_h * 0.42) / fig_h, p["title"],
                 fontsize=8, va="center", ha="left", rotation=0)

        x = LABEL_W
        for a, w, h in zip(p["arrs"], p["widths"], p["heights"]):
            ax = fig.add_axes([x / fig_w, (row_bottom + (row_h - h) / 2) / fig_h,
                               w / fig_w, h / fig_h])
            ax.imshow(a)
            ax.axis("off")
            x += w + GAP

        cbar_ax = fig.add_axes([(x + 0.05) / fig_w, (row_bottom + row_h * 0.15) / fig_h,
                                (CBAR_W * 0.22) / fig_w, (row_h * 0.7) / fig_h])
        sm = cm.ScalarMappable(cmap=p["cmap"], norm=Normalize(vmin=p["vmin"], vmax=p["vmax"]))
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax).set_label(p["label"], fontsize=9)

        y_top = row_bottom - ROW_GAP

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved combined panel figure: {out_file}")
    return out_file


def render_panel_figure(res_by_parc: dict, out_file: Path, temp_root: Path) -> None:
    """Orchestrator: loops atlases x kinds -> build_panel, then assemble_panels. Once per figure.

    Builds the pval and beta panels for every atlas and assembles one figure.

    Args:
        res_by_parc (dict): Mapping of atlas identifier to its interaction results frame.
        out_file (Path): Destination PNG path for the assembled figure.
        temp_root (Path): Scratch directory root for the rendered views.
    """
    temp_root.mkdir(parents=True, exist_ok=True)
    letters = iter("abcd")
    panels = []
    for atlas in ATLASES:
        for kind in ("pval", "beta"):
            panel = build_panel(res_by_parc[atlas], atlas, kind, temp_root)
            panel["letter"] = next(letters)
            panel["title"]  = ATLAS_TITLE[atlas]
            panels.append(panel)
    assemble_panels(panels, out_file)
    shutil.rmtree(temp_root)


def main() -> None:
    """Runs and prints the models per atlas, and creates the surface plot."""
    full_res = {}
    h_res = {}
    bt_res = {}
    
    # Run the main interaction analysis and the single-predictor reference models
    for atlas in ATLASES:
        res = run_analysis(atlas)
        full_res[atlas] = res
        print_result(res, f"H x baseline_tau on annual SUVR change ({atlas})",
                     model_formula("H * baseline_tau", "suvr_change"))
        for predictor in ["baseline_tau", "H"]:
            simple = run_single(atlas, predictor)
            (h_res if predictor == "H" else bt_res)[atlas] = simple
            print_result(simple, f"suvr_change ~ {predictor} ({atlas})",
                         model_formula(predictor, "suvr_change"))

    export_table(full_res, TABLE_DIR / "interaction_wholecohort.csv",
                 top_n=10, sig_only=True)
    export_table(h_res, TABLE_DIR / "hurst_tauchange_top.csv", top_n=5)
    export_table(bt_res, TABLE_DIR / "baselinetau_tauchange.csv")   # all regions, for FDR counts

    # Run the single-predictor reference model for baseline tau ~ H
    h_baseline_res = {}
    for atlas in ATLASES:
        simple = run_single(atlas, "H", outcome="baseline_tau")
        h_baseline_res[atlas] = simple
        print_result(simple, f"baseline_tau ~ H ({atlas})",
                     model_formula("H", "baseline_tau"))
    export_table(h_baseline_res, TABLE_DIR / "hurst_baselinetau_top.csv", top_n=5)

    # Meta temporal ROI models 
    meta_res = run_meta()
    print("\nMeta temporal ROI models:")
    with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
        print(meta_res.to_string(index=False))
    meta_out = TABLE_DIR / "meta_temporal_models.csv"
    meta_res.to_csv(meta_out, index=False)
    print(f"Saved table: {meta_out}  ({len(meta_res)} rows)")

    # H x baseline_tau per region composing the meta temporal ROI
    for atlas in ATLASES:
        constituents = run_meta_constituents(atlas)
        print_result(constituents, f"Meta ROI constituent regions ({atlas})",
                     model_formula("H * baseline_tau", "suvr_change"),
                     show_all=True)
        export_table({atlas: constituents}, TABLE_DIR / "meta_constituents_interaction.csv")

    # Interaction robustness across subsamples
    sens = run_meta_sensitivity()
    sens_out = TABLE_DIR / "meta_temporal_sensitivity.csv"
    sens.to_csv(sens_out, index=False)
    print(f"Saved table: {sens_out}  ({len(sens)} rows)")

    # Baseline-tau slope at percentiles of H, in raw SUVR units
    slopes = run_meta_simple_slopes()
    print("\nMeta temporal ROI baseline-tau slope across H:")
    with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
        print(slopes.to_string(index=False))
    slopes_out = TABLE_DIR / "meta_simple_slopes.csv"
    slopes.to_csv(slopes_out, index=False)
    print(f"Saved table: {slopes_out}  ({len(slopes)} rows)")

    # Meta ROI models within high vs low meta baseline tau
    print("\nMeta temporal ROI: high vs low baseline tau (median split)")
    run_meta_split()

    # Meta ROI models in cognitively normal subjects only
    meta_base = load_base()
    print_meta(run_meta(meta_base[meta_base["diagnosis"] == "CN"]),
               "Meta temporal ROI models: cognitively normal only",
               TABLE_DIR / "meta_temporal_models_cognitively_normal.csv")

    # Meta ROI models dropping the most influential subjects
    print_meta(run_meta(drop_meta_influential(meta_base, 2)),
               "Meta temporal ROI models: most influential subjects dropped",
               TABLE_DIR / "meta_temporal_models_drop_top.csv")

    # Render surface plots
    if MAKE_BRAIN_PLOTS:
        render_panel_figure(full_res, OUTPUT_DIR / "hurst_baseline_tau_interaction_panels.png",
                            OUTPUT_DIR / "temp_interaction")

    # H x baseline_tau interaction fit separately within each cohort
    print("\n" + "=" * 70)
    print("H x baseline_tau split by cohort (fit within each cohort)")
    for atlas in ATLASES:
        print(f"\n--- {ATLAS_TITLE[atlas]} ---")
        run_replication(atlas)

    # H x baseline_tau interaction within various subgroups of the baseline sample
    base = load_base()
    run_subgroup(base[base["amyloid_status"] == RESTRICT_AMYLOID_STATUS],
                 f"Amyloid-positive only (amyloid_status == {RESTRICT_AMYLOID_STATUS})")
    run_subgroup(base[base["diagnosis"].isin(RESTRICT_DIAGNOSIS)],
                 f"MCI/dementia only (diagnosis in {'/'.join(RESTRICT_DIAGNOSIS)})")

    tau_slope = _mean_over(base, "suvr_change_dk_")
    run_subgroup(base[tau_slope > 0], "Tau accumulators only (mean cortical tau slope > 0)")
    run_subgroup(base[tau_slope < 0], "Non-accumulators only (mean cortical tau slope < 0)")

    baseline_tau = _mean_over(base, "suvr_dk_")
    high_res = run_subgroup(base[baseline_tau > baseline_tau.median()],
                            "Top half of average baseline tau (median split)")
    export_table(high_res, TABLE_DIR / "interaction_high_baseline_tau.csv",
                 top_n=TABLE_TOP_N, sig_only=True)
    if MAKE_BRAIN_PLOTS:
        render_panel_figure(high_res, OUTPUT_DIR / "hurst_baseline_tau_interaction_high_tau_panels.png",
                            OUTPUT_DIR / "temp_interaction_high_tau")

    low_res = run_subgroup(base[baseline_tau < baseline_tau.median()],
                           "Bottom half of average baseline tau (median split)")
    export_table(low_res, TABLE_DIR / "interaction_low_baseline_tau.csv")


if __name__ == "__main__":
    main()

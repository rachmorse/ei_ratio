"""Fits all analysis models and writes the results tables to CSV for the R Markdown write-up."""

import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.regression.mixed_linear_model import MixedLMResultsWrapper
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
from plot_hurst_brain import DK_ATLAS_FILE, dk_roi_names

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = str(REPO_ROOT / "data/compiled_dataset_combat.csv")
ATLASES = ["dk"]

# Meta temporal H - currently the average of the left and right hemisphere H
META_HURST = "hurst_meta_temporal_hemi"

# Subs need these variables to be in the analysis cohort
SAMPLE_VARS = [META_HURST, "suvr_meta_temporal", "amyloid_centiloids"]

ATLAS_TITLE = {"dk": "Desikan-Killiany"}
TABLE_DIR = REPO_ROOT / "tables"  # CSV result tables for the R Markdown write-up

# Output tables
AGE_TABLE = TABLE_DIR / "age_models.csv"
META_TABLE = TABLE_DIR / "meta_temporal_models.csv"
PFC_TABLE = TABLE_DIR / "pfc_models.csv"
MMSE_TABLE = TABLE_DIR / "mmse_change_models.csv"
COHORT_Z_TABLE = TABLE_DIR / "within_cohort_z_models.csv"
COOKS_TABLE = TABLE_DIR / "cooks_exclusion.csv"
META_SENS_TABLE = TABLE_DIR / "meta_temporal_sensitivity.csv"
PFC_SENS_TABLE = TABLE_DIR / "pfc_sensitivity.csv"
META_AMY_SENS_TABLE = TABLE_DIR / "meta_temporal_amyloid_sensitivity.csv"
PFC_AMY_SENS_TABLE = TABLE_DIR / "pfc_amyloid_sensitivity.csv"
META_COHORT_TABLE = TABLE_DIR / "cohort_moderation.csv"
PFC_COHORT_TABLE = TABLE_DIR / "pfc_cohort_moderation.csv"
META_AMY_COHORT_TABLE = TABLE_DIR / "amyloid_cohort_moderation.csv"
PFC_AMY_COHORT_TABLE = TABLE_DIR / "pfc_amyloid_cohort_moderation.csv"
SLOPES_TABLE = TABLE_DIR / "meta_simple_slopes.csv"

TABLE_COLS = ["atlas", "roi", "beta", "ci_lo", "ci_hi", "p_raw", "p_fdr", "r2", "n", "mean_outcome"]
META_TABLE_COLS = ["model", "beta", "ci_lo", "ci_hi", "p_raw", "p_fdr", "r2", "n"]
META_SENS_COLS = ["sample", "beta", "ci_lo", "ci_hi", "p_raw", "r2", "n"]

# Percentiles of H at which the baseline-tau slope is reported in raw units
META_SLOPE_PERCENTILES = [10, 50, 90]
META_SLOPE_COLS = ["model", "percentile", "h", "slope_per_unit", "se", "ci_lo", "ci_hi", "p_raw", "slope_per_sd", "n"]

# Meta temporal ROI columns and the short names the models use
META_RENAME = {META_HURST: "H", "suvr_meta_temporal": "baseline_tau", "suvr_change_meta_temporal": "suvr_change"}

# PFC tau change, the outcome of the PFC models
PFC_CHANGE = "suvr_change_pfc"


# ---------------------------------------------------------------------------
# Model definitions
# Every model the script fits is stated here. The comments give the table each
# one becomes in results/results.Rmd
# ---------------------------------------------------------------------------

# Per-ROI models fit in all 68 Desikan-Killiany regions:
ROI_SPECS = [
    ("suvr_change", "H * baseline_tau", "H:baseline_tau", "interaction_wholecohort.csv", True),  # Table 5
    ("suvr_change", "baseline_tau", "baseline_tau", "baselinetau_tauchange.csv", False),  # p_fdr range, text
    ("suvr_change", "H", "H", "hurst_tauchange_top.csv", False),  # min p_fdr, text
    ("baseline_tau", "H", "H", "hurst_baselinetau_top.csv", False),  # min p_fdr, text
]

# Meta ROI models:
META_SPECS = [
    ("amyloid_centiloids", "H", "H", "Baseline amyloid ~ H"),
    ("baseline_tau", "H", "H", "Baseline tau ~ H"),
    ("suvr_change", "H + baseline_tau", "H", "Tau change ~ H"),
    ("suvr_change", "baseline_tau", "baseline_tau", "Tau change ~ baseline tau"),
    ("suvr_change", "baseline_tau", "amyloid_centiloids", "Tau change ~ baseline amyloid"),
    ("suvr_change", "H * baseline_tau", "H:baseline_tau", "Tau change ~ baseline tau × H"),
    (
        "suvr_change",
        "H * amyloid_centiloids + baseline_tau",
        "H:amyloid_centiloids",
        "Tau change ~ baseline amyloid × H",
    ),
]  # Tables 3 and 4
# Models where amyloid should be dropped from covariates list
META_DROP_AMYLOID = {
    "Baseline amyloid ~ H",
    "Tau change ~ baseline amyloid × H",
    "PFC tau change ~ baseline amyloid × H",
    "MMSE change ~ baseline amyloid (alone)",
    "MMSE change ~ baseline amyloid × H",
    "MMSE change ~ baseline tau (alone)",
    "MMSE change ~ tau change (alone)",
    "MMSE change ~ tau change × H",
    "MMSE change ~ baseline tau × H",
}

# MMSE change models:
# Each predictor on its own first then all three together
MMSE_SPECS = [
    ("mmse_slope", "baseline_tau", "baseline_tau", "MMSE change ~ baseline tau (alone)"),
    ("mmse_slope", "suvr_change", "suvr_change", "MMSE change ~ tau change (alone)"),
    ("mmse_slope", "amyloid_centiloids", "amyloid_centiloids", "MMSE change ~ baseline amyloid (alone)"),
    ("mmse_slope", "baseline_tau + suvr_change", "baseline_tau", "MMSE change ~ baseline tau"),
    ("mmse_slope", "baseline_tau + suvr_change", "suvr_change", "MMSE change ~ tau change"),
    ("mmse_slope", "baseline_tau + suvr_change", "amyloid_centiloids", "MMSE change ~ baseline amyloid"),
    ("mmse_slope", "H + suvr_change + baseline_tau", "H", "MMSE change ~ H"),
    ("mmse_slope", "H * suvr_change", "H:suvr_change", "MMSE change ~ tau change × H"),
    ("mmse_slope", "H * baseline_tau", "H:baseline_tau", "MMSE change ~ baseline tau × H"),
    ("mmse_slope", "H * amyloid_centiloids", "H:amyloid_centiloids", "MMSE change ~ baseline amyloid × H"),
]  # Table 5

# PFC models:
# The predictors are meta temporal tau and H, and the outcome is PFC tau change
PFC_SPECS = [
    ("suvr_change", "baseline_tau", "baseline_tau", "PFC tau change ~ baseline tau"),  # Table 3
    ("suvr_change", "baseline_tau", "amyloid_centiloids", "PFC tau change ~ baseline amyloid"),  # Table 3
    ("suvr_change", "H + baseline_tau", "H", "PFC tau change ~ H"),  # Table 4
    ("suvr_change", "H * baseline_tau", "H:baseline_tau", "PFC tau change ~ baseline tau × H"),  # Table 4
    (
        "suvr_change",
        "H * amyloid_centiloids + baseline_tau",
        "H:amyloid_centiloids",
        "PFC tau change ~ baseline amyloid × H",
    ),  # Table 4
]
PFC_MODELS = [spec[3] for spec in PFC_SPECS]

# Age models:
# Tau models run an LME because age_at_pet is a repeated measure
AGE_SPECS = [
    (META_HURST, "age_at_fmri", False, "Hurst exponent ~ age"),
    ("suvr_meta_temporal", "age_at_pet", True, "Tau ~ age"),
    ("suvr_pfc", "age_at_pet", True, "PFC tau ~ age"),
]
# Every age model is fit on the subjects these models share. PFC tau ~ age keeps those with PFC tau
AGE_SAMPLE_MODELS = ["Hurst exponent ~ age", "Tau ~ age"]

# FDR grouping. Anything not listed is reported uncorrected
FAMILIES = {
    "Age": ["Hurst exponent ~ age", "Tau ~ age", "PFC tau ~ age"],
    "Pathology and tau change": [
        "Tau change ~ baseline tau",
        "Tau change ~ baseline amyloid",
        "PFC tau change ~ baseline tau",
        "PFC tau change ~ baseline amyloid",
    ],
    "Hurst exponent and pathology": [
        "Baseline amyloid ~ H",
        "Baseline tau ~ H",
        "Tau change ~ H",
        "PFC tau change ~ H",
    ],
    "Hurst exponent moderation": [
        "Tau change ~ baseline tau × H",
        "Tau change ~ baseline amyloid × H",
        "PFC tau change ~ baseline tau × H",
        "PFC tau change ~ baseline amyloid × H",
    ],
    "Pathology and cognition": [
        "MMSE change ~ baseline tau (alone)",
        "MMSE change ~ tau change (alone)",
        "MMSE change ~ baseline amyloid (alone)",
        "MMSE change ~ H",
    ],
    "Cognition moderation": [
        "MMSE change ~ tau change × H",
        "MMSE change ~ baseline tau × H",
        "MMSE change ~ baseline amyloid × H",
    ],
}

# Cook's distance exclusion:
# The baseline tau models are refit without each model's participants above the cutoff
COOKS_CUT = 0.5
COOKS_MODELS = ["Tau change ~ baseline tau", "PFC tau change ~ baseline tau"]
COOKS_FAMILY = {"Cook's distance exclusion": COOKS_MODELS}

# ---------------------------------------------------------------------------
# Covariates and FDR settings
# ---------------------------------------------------------------------------
CONTINUOUS = ["amyloid_centiloids", "age_at_fmri", "edu", "mean_fd"]
CATEGORICAL = ["diagnosis", "sex", "cohort"]

# Continuous covariates for the age models. Only the fMRI outcome adjusts for motion
AGE_CONTINUOUS = {META_HURST: ["edu", "mean_fd"], "suvr_meta_temporal": ["edu"], "suvr_pfc": ["edu"]}

# Extra covariates added when the outcome is a slope
PET_FOLLOWUP = "pet_followup_yrs"
PET_N_VISITS = "pet_n_visits"
OUTCOME_COVARS = {
    "suvr_change": [PET_FOLLOWUP, PET_N_VISITS],
    "mmse_slope": ["mmse_followup_yrs", "mmse_bl", "mmse_n_visits"],
}

FDR_METHOD = "fdr_bh"
FDR_ALPHA = 0.05


# ---------------------------------------------------------------------------
# Shared helpers: standardizing, formulas, result rows, and FDR correction
# ---------------------------------------------------------------------------


def zscore(series: pd.Series) -> pd.Series:
    """Standardizes a given variable.

    Args:
        series: Numeric values to standardize.

    Returns:
        The standardized series.

    Raises:
        ValueError: If the series is constant or entirely missing. It would otherwise
            propagate silently as all-NaN.
    """
    sd = series.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        raise ValueError(f"Cannot standardize {series.name!r}: SD is {sd}")
    return (series - series.mean()) / sd


def term_variables(terms: str) -> list[str]:
    """Lists the variable names in a model's predictor terms.

    Args:
        terms: Predictor term(s), e.g. "H * baseline_tau" or "H".

    Returns:
        The variable names in the order they appear.
    """
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", terms)


def model_formula(terms: str, outcome: str, categorical: list | None = None, extra_cont: list | None = None) -> str:
    """Builds the full model formula: outcome ~ terms + all covariates.

    Args:
        terms: The predictor term(s) of interest, e.g. "H * baseline_tau" or "H".
        outcome: The dependent-variable column name.
        categorical: Categorical covariates to adjust for (defaults to CATEGORICAL).
        extra_cont: Extra continuous covariates, e.g. from OUTCOME_COVARS.

    Returns:
        The patsy formula string with continuous and categorical covariates appended.
    """
    categorical = CATEGORICAL if categorical is None else categorical
    covariates = CONTINUOUS + (extra_cont or []) + [f"C({c})" for c in categorical]
    return f"{outcome} ~ {terms} + " + " + ".join(covariates)


def _result_row(roi_name: str, fit: RegressionResultsWrapper, term: str, mean_outcome: float) -> dict:
    """Extracts the standardized stats for one model term into a result row.

    Args:
        roi_name: The ROI's anatomical name.
        fit: A fitted statsmodels OLS result.
        term: The design-matrix term to report (e.g. "H:baseline_tau" or "H").
        mean_outcome: Mean of the outcome in raw units over the ROI's complete cases.

    Returns:
        The ROI name, beta, 95% CI, raw p-value, model R^2, n, and mean outcome.
    """
    ci_lo, ci_hi = fit.conf_int().loc[term]
    return {
        "roi": roi_name,
        "beta": fit.params[term],
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": fit.pvalues[term],
        "r2": fit.rsquared,
        "n": int(fit.nobs),
        "mean_outcome": mean_outcome,  # To consider the raw data for SUVR change on odd result
    }


def _fdr_frame(rows: list) -> pd.DataFrame:
    """Assembles per-ROI result rows into an FDR-corrected, p-sorted frame.

    For models with multiple ROIs in the same atlas.

    Args:
        rows: Result dicts from _result_row, one per ROI.

    Returns:
        A results data frame with an added p_fdr column. Rows are sorted by raw p-value.

    Raises:
        ValueError: If there are no ROI fits to correct.
    """
    if not rows:
        raise ValueError("No ROI fits to correct: every ROI failed or none were resolved.")
    res = pd.DataFrame(rows)
    res["p_fdr"] = multipletests(res["p_raw"], method=FDR_METHOD)[1]
    return res.sort_values("p_raw").reset_index(drop=True)


def _fdr_family(res: pd.DataFrame, families: dict | None = None) -> pd.DataFrame:
    """Corrects p-values within each family in FAMILIES in table order.

    For models investigating similar questions.

    Args:
        res: A meta ROI results frame with model and p_raw columns.
        families: Family name to its model labels (defaults to FAMILIES).

    Returns:
        The same frame with a p_fdr column. p_fdr is NaN where uncorrected.

    Raises:
        ValueError: If a family is only partly present in the frame.
    """
    res = res.copy()
    res["p_fdr"] = np.nan
    for family, models in (FAMILIES if families is None else families).items():
        in_family = res["model"].isin(models)
        if in_family.any():
            if in_family.sum() != len(models):
                raise ValueError(f"FDR family '{family}' is missing models from this table")
            res.loc[in_family, "p_fdr"] = multipletests(res.loc[in_family, "p_raw"], method=FDR_METHOD)[1]
    return res


def print_section(heading: str) -> None:
    """Prints a banner naming the write-up table or text a block of results feeds.

    Args:
        heading: The section heading, e.g. "Table 5. Interaction across the cortex".
    """
    print(f"\n{'=' * 88}\n{heading}\n{'=' * 88}")


def print_result(res: pd.DataFrame, title: str, formula: str) -> None:
    """Prints a results table with its full model formula and FDR summary.

    Args:
        res: A results frame from run_roi (sorted by raw p).
        title: A short label for the block (e.g. atlas or subgroup name).
        formula: The full model formula fit for every ROI in the block.
    """
    if res.empty:
        print(f"\n{title} — no regions fit")
        return
    n_sig = int((res["p_fdr"] < FDR_ALPHA).sum())
    lo, hi = res["n"].min(), res["n"].max()
    n_txt = f"{lo}" if lo == hi else f"{lo}-{hi}"
    print(f"\n{title} — n={n_txt}, {n_sig} / {len(res)} regions FDR-sig (q < {FDR_ALPHA})  [top 10 by raw p]")
    print(f"  model: {formula}")
    with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
        print(res.head(10).to_string(index=False))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def read_dataset() -> pd.DataFrame:
    """Reads DATA_PATH and keeps every timepoint of the analysis cohort.

    Returns:
        The rows of the subjects whose baseline row has all SAMPLE_VARS.

    Raises:
        FileNotFoundError: If the compiled dataset has not been built yet.
    """
    if not Path(DATA_PATH).exists():
        raise FileNotFoundError(
            f"Compiled dataset not found: {DATA_PATH}\n"
            "Build it with build_dataset/run_dataset_pipeline.py (see README.md)."
        )
    df = pd.read_csv(DATA_PATH, low_memory=False)
    cohort = df[df["timepoint"] == 1].dropna(subset=SAMPLE_VARS)["id"]
    return df[df["id"].isin(cohort)].reset_index(drop=True)


@lru_cache(maxsize=1)
def _read_base() -> pd.DataFrame:
    """Reads DATA_PATH once and builds the baseline frame. The result is cached across calls.

    Returns:
        The baseline rows with the meta temporal follow-up and visits covariates.
    """
    df = read_dataset()
    base = df[df["timepoint"] == 1].copy()
    return slope_covariates(base, ["suvr_change_meta_temporal"])


def slope_covariates(base: pd.DataFrame, change_cols: list) -> pd.DataFrame:
    """Sets the follow-up and visits covariates to those of the scans behind a change outcome.

    Takes into consideration partial QC pass. With a partial pass the number of scans for one
    ROI may be different than the number of scans for another ROI.

    Args:
        base: Baseline-row data frame.
        change_cols: The change column(s) the outcome is built from.

    Returns:
        A copy of base with PET_FOLLOWUP and PET_N_VISITS replaced.

    Raises:
        ValueError: If the change columns were fit on different scans.
    """
    base = base.copy()
    for stem in (PET_FOLLOWUP, PET_N_VISITS):
        values = base[[stem + c.removeprefix("suvr_change") for c in change_cols]].to_numpy()
        if not np.allclose(values, values[:, [0]], equal_nan=True):
            raise ValueError(f"{change_cols} were fit on different scans")
        base[stem] = values[:, 0]
    return base


def load_base() -> pd.DataFrame:
    """Loads the baseline rows.

    Returns:
        The baseline-timepoint rows of the compiled dataset.
    """
    return _read_base().copy()


def pfc_base(base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Swaps the outcome for PFC tau change and keeps the meta temporal predictors.

    The follow-up and visits covariates become those of the PFC scans.

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.

    Returns:
        The baseline rows with the outcome and its follow-up covariates replaced.
    """
    base = slope_covariates(load_base() if base is None else base, [PFC_CHANGE])
    base["suvr_change_meta_temporal"] = base[PFC_CHANGE]
    return base


# ---------------------------------------------------------------------------
# Per-ROI models (ROI_SPECS), fit in every Desikan-Killiany region
# ---------------------------------------------------------------------------


def resolve_rois(atlas: str) -> list:
    """Matches SUVR outcome and Hurst predictor ROIs by anatomical name.

    Args:
        atlas: Atlas identifier ("dk").

    Returns:
        Dicts with keys name, outcome_index, and predictor_index (1-based column indices)
        for every ROI present in both maps.
    """
    outcome_names = dk_roi_names(DK_ATLAS_FILE, include_subcortical=False)  # 68 cortical
    predictor_names = dk_roi_names(DK_ATLAS_FILE, include_subcortical=True)  # 82 incl. subcortical
    pred_idx = {name: i for i, name in enumerate(predictor_names, start=1)}
    return [
        {"name": name, "outcome_index": i, "predictor_index": pred_idx[name]}
        for i, name in enumerate(outcome_names, start=1)
        if name in pred_idx
    ]


def fit_roi(base: pd.DataFrame, roi: dict, atlas: str, outcome: str, terms: str, term: str) -> dict:
    """Fits one per-ROI model (outcome ~ terms + covariates) and reports on one term.

    All continuous terms are z-scored across the complete cases for this ROI.

    Args:
        base: Baseline-row data frame (one row per subject).
        roi: A ROI entry from resolve_rois.
        atlas: Atlas identifier ("dk").
        outcome: "suvr_change" or "baseline_tau".
        terms: Predictor term(s), e.g. "H" or "H * baseline_tau".
        term: The design-matrix term to report (e.g. "H:baseline_tau").

    Returns:
        The ROI name, beta, 95% CI, raw p-value, R^2, n, and mean outcome.
    """
    col = {
        "suvr_change": f"suvr_change_{atlas}_{roi['outcome_index']}",
        "baseline_tau": f"suvr_{atlas}_{roi['outcome_index']}",
        "H": f"hurst_{atlas}_{roi['predictor_index']}",
    }
    if outcome == "suvr_change":
        base = slope_covariates(base, [col["suvr_change"]])
    term_vars = term_variables(terms)
    src = {"y": col[outcome], **{v: col[v] for v in term_vars}}
    extra = OUTCOME_COVARS.get(outcome, [])
    work = base[list(src.values()) + CONTINUOUS + extra + CATEGORICAL].dropna().copy()

    # Rename the columns to the short names used in the formula
    work = work.rename(columns={v: k for k, v in src.items()})
    mean_outcome = work["y"].mean()

    # Z-score every continuous term across the complete cases for this ROI
    for c in ["y"] + term_vars + CONTINUOUS + extra:
        work[c] = zscore(work[c])

    # Fit the model and return the stats for the term of interest
    fit = smf.ols(model_formula(terms, "y", CATEGORICAL, extra), data=work).fit()
    return _result_row(roi["name"], fit, term, mean_outcome)


def run_roi(atlas: str, outcome: str, terms: str, term: str) -> pd.DataFrame:
    """Fits one ROI_SPECS model in every ROI of the atlas and FDR-corrects across them.

    Args:
        atlas: Atlas identifier ("dk").
        outcome: "suvr_change" or "baseline_tau".
        terms: Predictor term(s), e.g. "H" or "H * baseline_tau".
        term: The design-matrix term to report.

    Returns:
        A results frame (roi, beta, ci_lo, ci_hi, p_raw, r2, n, mean_outcome, p_fdr)
        sorted by raw p-value.
    """
    base = load_base()
    return _fdr_frame([fit_roi(base, roi, atlas, outcome, terms, term) for roi in resolve_rois(atlas)])


# ---------------------------------------------------------------------------
# Age models (AGE_SPECS)
# ---------------------------------------------------------------------------


def age_frame(outcome: str, age_col: str, longitudinal: bool) -> pd.DataFrame:
    """Loads the complete cases for one age model.

    Args:
        outcome: The dependent-variable column name.
        age_col: The age column paired with the outcome.
        longitudinal: Keeps every visit when True and only the baseline row otherwise.

    Returns:
        The outcome, age, covariates, and subject id.
    """
    df = read_dataset()
    if not longitudinal:
        df = df[df["timepoint"] == 1]
    cols = ["id", outcome, age_col] + AGE_CONTINUOUS[outcome] + CATEGORICAL
    return df[cols].dropna().reset_index(drop=True)


def fit_age(
    df: pd.DataFrame, outcome: str, age_col: str, longitudinal: bool, standardized: bool = True
) -> RegressionResultsWrapper | MixedLMResultsWrapper:
    """Fits one age model, an LME when longitudinal and OLS otherwise.

    Args:
        df: The complete cases from age_frame.
        outcome: The dependent-variable column name.
        age_col: The age column.
        longitudinal: Adds a random intercept per subject.
        standardized: Z-scores the continuous terms so age is in SD units.

    Returns:
        The fitted statsmodels result.
    """
    work = df.copy()
    continuous = AGE_CONTINUOUS[outcome]
    if standardized:
        for col in [outcome, age_col] + continuous:
            work[col] = zscore(work[col])

    formula = f"{outcome} ~ " + " + ".join([age_col] + continuous + [f"C({c})" for c in CATEGORICAL])
    if longitudinal:
        return smf.mixedlm(formula, data=work, groups=work["id"]).fit()
    return smf.ols(formula, data=work).fit()


def _lme_r2(fit: MixedLMResultsWrapper) -> float:
    """Marginal R^2 for an LME, the fixed effect (non-ID) share of the total variance.

    Args:
        fit: A fitted statsmodels MixedLM result.

    Returns:
        The Nakagawa and Schielzeth marginal R^2.
    """
    var_fixed = float(np.var(np.asarray(fit.model.exog) @ np.asarray(fit.fe_params)))
    var_random = float(fit.cov_re.iloc[0, 0])
    return var_fixed / (var_fixed + var_random + float(fit.scale))


def _age_row(
    fit: RegressionResultsWrapper | MixedLMResultsWrapper, age_col: str, longitudinal: bool, label: str, n: int
) -> dict:
    """Extracts the standardized stats for the age term into a result row.

    Args:
        fit: A fitted statsmodels result from fit_age.
        age_col: The age column.
        longitudinal: True for an LME, whose fixed effects are held separately.
        label: Readable model name for the table.
        n: Subjects in the model.

    Returns:
        The model label, beta, 95% CI, raw p-value, R^2, n, and the fitted formula.
    """
    params = fit.fe_params if longitudinal else fit.params
    ci_lo, ci_hi = fit.conf_int().loc[age_col]
    return {
        "model": label,
        "beta": params[age_col],
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": fit.pvalues[age_col],
        "r2": _lme_r2(fit) if longitudinal else fit.rsquared,
        "n": n,
        "formula": fit.model.formula,
    }


def age_frames() -> dict:
    """Loads every age model frame, restricted to the subjects of AGE_SAMPLE_MODELS.

    Returns:
        Model label to its complete cases.
    """
    frames = {label: age_frame(o, a, longitudinal) for o, a, longitudinal, label in AGE_SPECS}
    shared = set.intersection(*(set(frames[label]["id"]) for label in AGE_SAMPLE_MODELS))
    return {label: f[f["id"].isin(shared)].reset_index(drop=True) for label, f in frames.items()}


def run_age() -> pd.DataFrame:
    """Fits the age models in AGE_SPECS.

    Returns:
        A results frame with one row per model in table display order.
    """
    frames = age_frames()
    rows = []
    for outcome, age_col, longitudinal, label in AGE_SPECS:
        fit = fit_age(frames[label], outcome, age_col, longitudinal)
        rows.append(_age_row(fit, age_col, longitudinal, label, frames[label]["id"].nunique()))
    return _fdr_family(pd.DataFrame(rows))[META_TABLE_COLS + ["formula"]]


# ---------------------------------------------------------------------------
# Meta temporal ROI models (META_SPECS, PFC_SPECS, MMSE_SPECS)
# ---------------------------------------------------------------------------


def _single_roi_fit(
    base: pd.DataFrame,
    outcome: str,
    terms: str,
    drop_amyloid: bool = False,
    zscore_by: str | None = None,
    continuous: list | None = None,
) -> tuple[RegressionResultsWrapper, str, pd.DataFrame]:
    """Fits one meta temporal ROI model on its z-scored complete cases.

    Args:
        base: Baseline-row data frame (one row per subject).
        outcome: Outcome column ("amyloid_centiloids", "baseline_tau", or "suvr_change").
        terms: Predictor term(s), e.g. "H" or "H * baseline_tau".
        drop_amyloid: Drops amyloid from the covariates when it is the outcome,
            the predictor of interest, or the model is meant to hold one predictor alone.
        zscore_by: Optional grouping column to standardize within (e.g. "cohort"),
            so every term is in its own group's SD units. Defaults to pooling the sample.
        continuous: Continuous covariates to adjust for (defaults to CONTINUOUS).
            OUTCOME_COVARS for the outcome are appended either way, and mean_fd is kept
            only when H is one of the terms.

    Returns:
        The fitted OLS result, its formula, and the complete cases with their subject ids.
    """
    term_vars = term_variables(terms)
    continuous = CONTINUOUS if continuous is None else continuous
    continuous = [c for c in continuous if not (drop_amyloid and c == "amyloid_centiloids")]
    # Only include FD in models with H
    continuous = [c for c in continuous if not (c == "mean_fd" and "H" not in term_vars)]
    continuous = continuous + OUTCOME_COVARS.get(outcome, [])
    work = base.rename(columns=META_RENAME)
    cols = list({"id", outcome, *term_vars} | set(continuous) | set(CATEGORICAL))
    work = work[cols].dropna().copy()

    for col in {outcome, *term_vars} | set(continuous):
        work[col] = work.groupby(zscore_by)[col].transform(zscore) if zscore_by else zscore(work[col])

    formula = f"{outcome} ~ " + " + ".join([terms] + continuous + [f"C({c})" for c in CATEGORICAL])
    return smf.ols(formula, data=work).fit(), formula, work


def fit_single_roi(
    base: pd.DataFrame,
    outcome: str,
    terms: str,
    term: str,
    label: str,
    drop_amyloid: bool = False,
    zscore_by: str | None = None,
    continuous: list | None = None,
) -> dict:
    """Fits one meta temporal ROI model and returns the stats for the term of interest.

    Args:
        base: Baseline-row data frame (one row per subject).
        outcome: Outcome column ("amyloid_centiloids", "baseline_tau", or "suvr_change").
        terms: Predictor term(s), e.g. "H" or "H * baseline_tau".
        term: The design-matrix term to report (e.g. "H:baseline_tau").
        label: Readable model name for the table.
        drop_amyloid: Drops amyloid from the covariates (see _single_roi_fit).
        zscore_by: Optional grouping column to standardize within (e.g. "cohort").
        continuous: Continuous covariates to adjust for (see _single_roi_fit).

    Returns:
        The model label, beta, 95% CI, raw p-value, R^2, n, and the fitted formula.
    """
    fit, formula, _ = _single_roi_fit(base, outcome, terms, drop_amyloid, zscore_by, continuous)
    ci_lo, ci_hi = fit.conf_int().loc[term]
    return {
        "model": label,
        "beta": fit.params[term],
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": fit.pvalues[term],
        "r2": fit.rsquared,
        "n": int(fit.nobs),
        "formula": formula,
    }


def fit_pfc(base: pd.DataFrame | None = None, zscore_by: str | None = None) -> list:
    """Fits the PFC_SPECS models without FDR correction.

    The caller FDR-corrects them with the meta temporal models.

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.
        zscore_by: Optional grouping column to standardize within (e.g. "cohort").

    Returns:
        One result dict per model in PFC_SPECS order.
    """
    work = pfc_base(base)
    return [
        fit_single_roi(work, o, t, term, lab, drop_amyloid=lab in META_DROP_AMYLOID, zscore_by=zscore_by)
        for o, t, term, lab in PFC_SPECS
    ]


def run_meta(base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fits the META_SPECS and PFC_SPECS models and FDR-corrects them together.

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.

    Returns:
        A results frame with one row per model in META_SPECS then PFC_SPECS order.
    """
    base = load_base() if base is None else base
    rows = [
        fit_single_roi(base, o, t, term, lab, drop_amyloid=lab in META_DROP_AMYLOID) for o, t, term, lab in META_SPECS
    ] + fit_pfc(base)
    return _fdr_family(pd.DataFrame(rows))[META_TABLE_COLS + ["formula"]]


def run_mmse(base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fits the MMSE change models on the meta temporal ROI and FDR-corrects them by family.

    MMSE change is the annual slope from the MMSE closest to the fMRI.
    build_dataset/add_mmse.py adds it, so subjects with fewer than two MMSE visits drop out.

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.

    Returns:
        A results frame with one row per model in table display order.
    """
    base = load_base() if base is None else base
    rows = [
        fit_single_roi(base, o, t, term, lab, drop_amyloid=lab in META_DROP_AMYLOID) for o, t, term, lab in MMSE_SPECS
    ]
    return _fdr_family(pd.DataFrame(rows))[META_TABLE_COLS + ["formula"]]


# ---------------------------------------------------------------------------
# Sensitivity analyses
# ---------------------------------------------------------------------------


def run_within_cohort_z(base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Refits every meta ROI, PFC, and MMSE model with each term standardized within cohort.

    Same models, covariates, and FDR families as the main analysis, but each continuous
    term is z-scored inside its own cohort rather than across the pooled sample.

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.

    Returns:
        A results frame with one row per model in the order of the main results tables.
    """
    base = load_base() if base is None else base
    # Match the order from the main results
    order = [
        model
        for family in ("Pathology and tau change", "Hurst exponent and pathology", "Hurst exponent moderation")
        for model in FAMILIES[family]
    ] + [spec[3] for spec in MMSE_SPECS]
    rows = [
        fit_single_roi(base, o, t, term, lab, drop_amyloid=lab in META_DROP_AMYLOID, zscore_by="cohort")
        for o, t, term, lab in META_SPECS + MMSE_SPECS
    ] + fit_pfc(base, zscore_by="cohort")
    rows.sort(key=lambda row: order.index(row["model"]))
    return _fdr_family(pd.DataFrame(rows))[META_TABLE_COLS + ["formula"]]


def run_cooks_exclusion(base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Refits COOKS_MODELS without each model's participants above COOKS_CUT Cook's distance.

    The baseline tau terms are FDR corrected together within COOKS_FAMILY.

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.

    Returns:
        A results frame with one row per model and the number of participants excluded.
    """
    base = load_base() if base is None else base
    specs = {spec[3]: spec for spec in META_SPECS + PFC_SPECS}
    rows = []
    for label in COOKS_MODELS:
        outcome, terms, term, _ = specs[label]
        model_base = pfc_base(base) if label in PFC_MODELS else base
        drop_amyloid = label in META_DROP_AMYLOID
        fit, _, work = _single_roi_fit(model_base, outcome, terms, drop_amyloid)
        cooks = pd.Series(fit.get_influence().cooks_distance[0], index=work["id"])
        excluded = cooks.index[cooks > COOKS_CUT]
        row = fit_single_roi(
            model_base[~model_base["id"].isin(excluded)], outcome, terms, term, label, drop_amyloid=drop_amyloid
        )
        rows.append({**row, "n_excluded": len(excluded)})
    return _fdr_family(pd.DataFrame(rows), COOKS_FAMILY)[META_TABLE_COLS + ["n_excluded", "formula"]]


def run_meta_simple_slopes(
    base: pd.DataFrame | None = None,
    predictor: str = "baseline_tau",
    label: str = "Tau change ~ baseline tau × H",
    drop_amyloid: bool = False,
) -> pd.DataFrame:
    """Evaluates one predictor's slope at percentiles of H in raw units.

    The interaction is refit without z-scoring, so the slope reads as SUVR/year of tau
    change per unit of the predictor: per SUVR for tau and per centiloid for amyloid.

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.
            Pass pfc_base() to evaluate the PFC interaction.
        predictor: The predictor whose slope is evaluated ("baseline_tau" or
            "amyloid_centiloids").
        label: Readable model name for the table.
        drop_amyloid: Drops amyloid from the covariates when it is the predictor.

    Returns:
        One row per percentile in META_SLOPE_PERCENTILES. Each row has the H value there,
        the slope per unit with its SE, CI, and p, and the slope per SD.
    """
    base = load_base() if base is None else base
    continuous = [c for c in CONTINUOUS if not (drop_amyloid and c == "amyloid_centiloids")]
    continuous = continuous + OUTCOME_COVARS["suvr_change"]
    work = base.rename(columns=META_RENAME)
    cols = list(dict.fromkeys(["suvr_change", "H", predictor] + continuous + CATEGORICAL))
    work = work[cols].dropna()

    formula = f"suvr_change ~ H * {predictor} + " + " + ".join(continuous + [f"C({c})" for c in CATEGORICAL])
    fit = smf.ols(formula, data=work).fit()
    predictor_sd = work[predictor].std(ddof=0)

    rows = []
    for pct in META_SLOPE_PERCENTILES:
        h = work["H"].quantile(pct / 100)
        # Slope of tau change on the predictor at this level of H
        contrast = pd.Series(0.0, index=fit.params.index)
        contrast[predictor] = 1.0
        contrast[f"H:{predictor}"] = h
        test = fit.t_test(contrast.to_numpy())
        slope = float(np.squeeze(test.effect))
        ci_lo, ci_hi = np.squeeze(test.conf_int())
        rows.append(
            {
                "model": label,
                "percentile": pct,
                "h": h,
                "slope_per_unit": slope,
                "se": float(np.squeeze(test.sd)),
                "ci_lo": float(ci_lo),
                "ci_hi": float(ci_hi),
                "p_raw": float(np.squeeze(test.pvalue)),
                "slope_per_sd": slope * predictor_sd,
                "n": int(fit.nobs),
                "formula": formula,
            }
        )
    return pd.DataFrame(rows)[META_SLOPE_COLS + ["formula"]]


def run_meta_sensitivity(
    base: pd.DataFrame | None = None,
    terms: str = "H * baseline_tau",
    term: str = "H:baseline_tau",
    drop_amyloid: bool = False,
) -> pd.DataFrame:
    """Refits one interaction across robustness subsamples (e.g. amyloid-positive only).

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.
            Pass pfc_base() to refit with the PFC as the outcome region.
        terms: Predictor term(s) of the interaction, e.g. "H * baseline_tau".
        term: The design-matrix term to report (e.g. "H:baseline_tau").
        drop_amyloid: Drops amyloid from the covariates when it is the predictor of
            interest.

    Returns:
        A frame with one row per subsample for the interaction term.
    """
    base = load_base() if base is None else base
    # The median split is on meta temporal tau, the predictor region for both outcomes
    tau = base["suvr_meta_temporal"]
    median = tau.median()
    genotyped = base["apoe_e4"].notna()
    carrier = base["apoe_e4"].str.contains("E4", na=False)
    samples = [
        ("Whole cohort", base),
        ("ADNI", base[base["cohort"] == "adni"]),
        ("BACS", base[base["cohort"] == "bacs"]),
        ("ADNI cognitively normal", base[(base["cohort"] == "adni") & (base["diagnosis"] == "CN")]),
        ("Amyloid-positive", base[base["amyloid_status"] == 1]),
        ("Amyloid-negative", base[base["amyloid_status"] == 0]),
        ("APOE e4 carrier", base[carrier]),
        ("APOE e4 non-carrier", base[genotyped & ~carrier]),
        ("High baseline tau", base[tau > median]),
        ("Low baseline tau", base[tau < median]),
    ]
    rows = []
    for name, subset in samples:
        r = fit_single_roi(subset, "suvr_change", terms, term, name, drop_amyloid=drop_amyloid)
        r["sample"] = r.pop("model")
        rows.append(r)
    return pd.DataFrame(rows)[META_SENS_COLS + ["formula"]]


def run_cohort_moderation(base: pd.DataFrame | None = None, predictor: str = "baseline_tau") -> pd.DataFrame:
    """Tests whether one H x pathology interaction differs between cohorts in CN participants.

    Args:
        base: Baseline-row data frame. Defaults to the whole baseline sample.
        predictor: The pathology interacting with H ("baseline_tau" or
            "amyloid_centiloids"). The other pathology measure is adjusted for.

    Returns:
        One row per cohort after the first. Each row gives how far its interaction sits
        from the first cohort's.
    """
    base = load_base() if base is None else base
    base = base[base["diagnosis"] == "CN"]
    other = "amyloid_centiloids" if predictor == "baseline_tau" else "baseline_tau"
    continuous = [other if c == "amyloid_centiloids" else c for c in CONTINUOUS] + OUTCOME_COVARS["suvr_change"]
    work = base.rename(columns=META_RENAME)
    work = work[["suvr_change", "H", predictor] + continuous + CATEGORICAL].dropna()
    for col in ["suvr_change", "H", predictor] + continuous:
        work[col] = zscore(work[col])

    # Cohort is carried by the three way term and diagnosis is constant within CN
    covariates = [c for c in CATEGORICAL if c not in ("cohort", "diagnosis")]
    formula = f"suvr_change ~ H * {predictor} * C(cohort) + " + " + ".join(continuous + [f"C({c})" for c in covariates])
    fit = smf.ols(formula, data=work).fit()

    reference, *others = sorted(work["cohort"].unique())
    rows = []
    for cohort in others:
        term = f"H:{predictor}:C(cohort)[T.{cohort}]"
        ci_lo, ci_hi = fit.conf_int().loc[term]
        rows.append(
            {
                "sample": f"{cohort.upper()} vs {reference.upper()}",
                "beta": fit.params[term],
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "p_raw": fit.pvalues[term],
                "r2": fit.rsquared,
                "n": int(fit.nobs),
                "formula": formula,
            }
        )
    return pd.DataFrame(rows)[META_SENS_COLS + ["formula"]]


# ---------------------------------------------------------------------------
# Printing and CSV export
# ---------------------------------------------------------------------------


def print_formulas(res: pd.DataFrame, key: str = "model") -> None:
    """Prints the formula fit for each row. Rows are grouped so a shared formula prints once.

    Args:
        res: Any results frame carrying a formula column.
        key: Column naming the rows (e.g. "model", "sample").
    """
    groups = list(res.groupby("formula", sort=False))
    if len(groups) == 1:
        print(f"  model: {groups[0][0]}")
        return
    for formula, rows in groups:
        print(f"  {', '.join(rows[key].astype(str))}:")
        print(f"    model: {formula}")


def print_frame(res: pd.DataFrame, key: str = "model") -> None:
    """Prints the formulas and below them the results frame without its formula column.

    Args:
        res: Any results frame carrying a formula column.
        key: Column naming the rows (e.g. "model", "sample").
    """
    print_formulas(res, key)
    with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
        print(res.drop(columns="formula").to_string(index=False))


def print_meta(res: pd.DataFrame, label: str, out: Path, key: str = "model") -> None:
    """Prints a results frame with its formulas and writes it to CSV.

    Args:
        res: A results frame carrying a formula column.
        label: A short label for the block header.
        out: Destination CSV path.
        key: Column naming the rows (e.g. "model", "sample").
    """
    print(f"\n{label}:")
    if res.empty:
        print("  no models fit")
        return
    print_frame(res, key)
    res.drop(columns="formula").to_csv(out, index=False)
    print(f"Saved table: {out}  ({len(res)} rows)")


def export_table(res_by_parc: dict, out_file: Path, sig_only: bool = False) -> Path:
    """Writes a tidy CSV of results for the R Markdown write-up.

    Rows are sorted by raw p-value. With sig_only only the FDR-surviving ROIs
    (p_fdr < FDR_ALPHA) are kept. Otherwise every ROI is kept.

    Args:
        res_by_parc: Mapping of atlas identifier to its results frame.
        out_file: Destination CSV path.
        sig_only: If True, keep only FDR-significant ROIs.

    Returns:
        The path to the saved CSV.
    """
    frames = []
    for atlas, res in res_by_parc.items():
        rows = res[res["p_fdr"] < FDR_ALPHA] if sig_only else res
        rows = rows.sort_values("p_raw").copy()
        rows.insert(0, "atlas", ATLAS_TITLE[atlas])
        frames.append(rows[TABLE_COLS])
    table = pd.concat(frames, ignore_index=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_file, index=False)
    print(f"Saved table: {out_file}  ({len(table)} rows)")
    return out_file


# ---------------------------------------------------------------------------
# Runs every model and writes the tables
# ---------------------------------------------------------------------------


def main() -> None:
    """Fits every model and sensitivity analysis and writes the results tables."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # Per-ROI models across the Desikan-Killiany atlas
    print_section("Per-ROI models (ROI_SPECS), fit in every Desikan-Killiany region")
    for outcome, terms, term, out_file, sig_only in ROI_SPECS:
        res_by_atlas = {}
        for atlas in ATLASES:
            res = run_roi(atlas, outcome, terms, term)
            res_by_atlas[atlas] = res
            print_result(
                res,
                f"{outcome} ~ {terms} ({atlas})",
                model_formula(terms, outcome, extra_cont=OUTCOME_COVARS.get(outcome, [])),
            )
        export_table(res_by_atlas, TABLE_DIR / out_file, sig_only=sig_only)

    # Age models on the meta temporal ROI and PFC (Table 2)
    print_section("Age models (AGE_SPECS)")
    print_meta(run_age(), "Age models (meta temporal ROI and PFC)", AGE_TABLE)

    # Meta temporal ROI and PFC models, corrected together then saved separately (Tables 3 and 4)
    print_section("Meta temporal ROI models (META_SPECS, PFC_SPECS, MMSE_SPECS)")
    meta = run_meta()
    is_pfc = meta["model"].isin(PFC_MODELS)
    print_meta(meta[~is_pfc], "Meta temporal ROI models", META_TABLE)

    # Models refit with the PFC as the outcome region (Tables 3 and 4)
    print_meta(meta[is_pfc], "PFC models", PFC_TABLE)

    # MMSE change models on the meta temporal ROI (Table 5)
    print_meta(run_mmse(), "MMSE change models (meta temporal ROI)", MMSE_TABLE)

    # Every meta ROI and MMSE model refit with terms standardized within cohort (Table 7)
    print_section("Sensitivity analyses")
    print_meta(run_within_cohort_z(), "Meta temporal ROI and MMSE models: standardized within cohort", COHORT_Z_TABLE)

    # Baseline tau models refit without their most influential participants
    print_meta(run_cooks_exclusion(), "Cook's distance exclusion", COOKS_TABLE)

    # Interaction robustness across subsamples (Supplementary Tables 1 and 2)
    print_meta(run_meta_sensitivity(), "Interaction robustness across subsamples", META_SENS_TABLE, key="sample")
    print_meta(
        run_meta_sensitivity(pfc_base()), "PFC interaction robustness across subsamples", PFC_SENS_TABLE, key="sample"
    )
    # Amyloid interaction across the same subsamples (Supplementary Tables 3 and 4)
    print_meta(
        run_meta_sensitivity(
            terms="H * amyloid_centiloids + baseline_tau", term="H:amyloid_centiloids", drop_amyloid=True
        ),
        "Amyloid interaction robustness across subsamples",
        META_AMY_SENS_TABLE,
        key="sample",
    )
    print_meta(
        run_meta_sensitivity(
            pfc_base(), terms="H * amyloid_centiloids + baseline_tau", term="H:amyloid_centiloids", drop_amyloid=True
        ),
        "PFC amyloid interaction robustness across subsamples",
        PFC_AMY_SENS_TABLE,
        key="sample",
    )

    # Whether each interaction differs between cohorts (Supplementary Tables 1 to 4 text)
    print_meta(run_cohort_moderation(), "Cohort moderation of the interaction", META_COHORT_TABLE, key="sample")
    print_meta(
        run_cohort_moderation(pfc_base()), "Cohort moderation of the PFC interaction", PFC_COHORT_TABLE, key="sample"
    )
    print_meta(
        run_cohort_moderation(predictor="amyloid_centiloids"),
        "Cohort moderation of the amyloid interaction",
        META_AMY_COHORT_TABLE,
        key="sample",
    )
    print_meta(
        run_cohort_moderation(pfc_base(), predictor="amyloid_centiloids"),
        "Cohort moderation of the PFC amyloid interaction",
        PFC_AMY_COHORT_TABLE,
        key="sample",
    )

    # Each predictor's slope at percentiles of H, in raw units (Table 4 text)
    slopes = pd.concat(
        [run_meta_simple_slopes(), run_meta_simple_slopes(pfc_base(), label="PFC tau change ~ baseline tau × H")],
        ignore_index=True,
    )
    print_meta(slopes, "Pathology slope across H", SLOPES_TABLE, key="model")


if __name__ == "__main__":
    main()

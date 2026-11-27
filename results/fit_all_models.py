"""Fits all analysis models and writes the results tables to CSV for the R Markdown write-up.

Every model is one line in the model lists below with its formula written in full. Each model
is fit on its own complete cases with every continuous variable z-scored. The Johnson-Neyman
bounds are the exception and are found in raw units.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.regression.mixed_linear_model import MixedLMResultsWrapper
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = REPO_ROOT / "data/compiled_dataset_combat.csv"
TABLE_DIR = REPO_ROOT / "tables"  # CSV result tables for the R Markdown write-up

# Output tables
AGE_TABLE = TABLE_DIR / "age_models.csv"
META_TABLE = TABLE_DIR / "meta_temporal_models.csv"
PFC_TABLE = TABLE_DIR / "pfc_models.csv"
MMSE_TABLE = TABLE_DIR / "mmse_change_models.csv"
COOKS_TABLE = TABLE_DIR / "cooks_exclusion.csv"
JN_TABLE = TABLE_DIR / "johnson_neyman.csv"
META_SENS_TABLE = TABLE_DIR / "meta_temporal_sensitivity.csv"
PFC_SENS_TABLE = TABLE_DIR / "pfc_sensitivity.csv"
META_AMY_SENS_TABLE = TABLE_DIR / "meta_temporal_amyloid_sensitivity.csv"
PFC_AMY_SENS_TABLE = TABLE_DIR / "pfc_amyloid_sensitivity.csv"
META_COHORT_TABLE = TABLE_DIR / "cohort_moderation.csv"
PFC_COHORT_TABLE = TABLE_DIR / "pfc_cohort_moderation.csv"
META_AMY_COHORT_TABLE = TABLE_DIR / "amyloid_cohort_moderation.csv"
PFC_AMY_COHORT_TABLE = TABLE_DIR / "pfc_amyloid_cohort_moderation.csv"

TABLE_COLS = ["model", "beta", "ci_lo", "ci_hi", "p_raw", "p_fdr", "r2", "n"]
SENS_COLS = ["sample", "beta", "ci_lo", "ci_hi", "p_raw", "r2", "n"]
JN_COLS = ["model", "jn_cut", "n", "n_above_cut"]

# Short names the formulas use for the dataset columns
SHORT_NAMES = {
    "hurst_meta_temporal_hemi": "H",
    "suvr_meta_temporal": "tau_meta",
    "suvr_pfc": "tau_pfc",
    "suvr_change_meta_temporal": "tau_change_meta",
    "suvr_change_pfc": "tau_change_pfc",
    "amyloid_centiloids": "amyloid",
    "pet_followup_yrs_meta_temporal": "followup_meta",
    "pet_n_visits_meta_temporal": "visits_meta",
    "pet_followup_yrs_pfc": "followup_pfc",
    "pet_n_visits_pfc": "visits_pfc",
}

# Subs need these variables to be in the analysis cohort
SAMPLE_VARS = ["H", "tau_meta", "amyloid"]

FDR_METHOD = "fdr_bh"
JN_ALPHA = 0.05  # significance level the Johnson-Neyman bounds mark
COOKS_CUT = 0.5

# ---------------------------------------------------------------------------
# Covariates
# ---------------------------------------------------------------------------
CATS = "C(diagnosis) + C(sex) + C(cohort)"
COVARS = f"age_at_fmri + edu + {CATS}"

# Follow-up of the PET scans behind each tau change outcome
META_FU = "followup_meta + visits_meta"
PFC_FU = "followup_pfc + visits_pfc"

# MMSE follow-up and baseline score
MMSE_COVARS = "mmse_followup_yrs + mmse_bl + mmse_n_visits"

# The cohort moderation models leave out cohort and diagnosis. Cohort is in the three-way term
# and diagnosis is constant in CN
CN = "diagnosis == 'CN'"
CN_COVARS = "age_at_fmri + edu + C(sex)"

# ---------------------------------------------------------------------------
# Model definitions
# Every model the script fits is stated here. The comments give where each
# one appears in results/results.Rmd
# ---------------------------------------------------------------------------


class Model(NamedTuple):
    """One model and the table row it becomes.

    Attributes:
        label: Readable model name used in the tables and FAMILIES.
        formula: The full model formula.
        report: The design-matrix term to report (e.g., "H:tau_meta").
        family: The FDR family. Models without one are reported uncorrected.
        lme: Fits an LME with a random intercept per subject on every visit. Otherwise OLS on the baseline row.
        subset: A pandas query that picks the rows before the complete cases are taken.
    """

    label: str
    formula: str
    report: str
    family: str | None = None
    lme: bool = False
    subset: str | None = None


# fmt: off
# Age models (Figure 2 text)
AGE_MODELS = [
    Model("Hurst exponent ~ age", f"H ~ age_at_fmri + edu + mean_fd + {CATS}", "age_at_fmri", "Age"),
    Model("Tau ~ age",            f"tau_meta ~ age_at_pet + edu + {CATS}",     "age_at_pet",  "Age", lme=True),
    Model("PFC tau ~ age",        f"tau_pfc ~ age_at_pet + edu + {CATS}",      "age_at_pet",  "Age", lme=True),
]

# Meta temporal ROI models (Figure 3 text and Table 2)
META_MODELS = [
    Model("Baseline amyloid ~ H",              f"amyloid ~ H + mean_fd + {COVARS}",                                          "H",          "Hurst exponent and pathology"),
    Model("Baseline tau ~ H",                  f"tau_meta ~ H + amyloid + mean_fd + {COVARS}",                               "H",          "Hurst exponent and pathology"),
    Model("Tau change ~ H",                    f"tau_change_meta ~ H + tau_meta + amyloid + mean_fd + {META_FU} + {COVARS}", "H",          "Hurst exponent and pathology"),
    Model("Tau change ~ baseline tau",         f"tau_change_meta ~ tau_meta + amyloid + {META_FU} + {COVARS}",               "tau_meta",   "Pathology and tau change"),
    Model("Tau change ~ baseline amyloid",     f"tau_change_meta ~ tau_meta + amyloid + {META_FU} + {COVARS}",               "amyloid",    "Pathology and tau change"),
    Model("Tau change ~ baseline tau × H",     f"tau_change_meta ~ H * tau_meta + amyloid + mean_fd + {META_FU} + {COVARS}", "H:tau_meta", "Hurst exponent moderation"),
    Model("Tau change ~ baseline amyloid × H", f"tau_change_meta ~ H * amyloid + tau_meta + mean_fd + {META_FU} + {COVARS}", "H:amyloid",  "Hurst exponent moderation"),
]

# PFC models (Figure 3 text and Table 2)
# The outcome is PFC tau change. H and baseline tau stay meta temporal
PFC_MODELS = [
    Model("PFC tau change ~ baseline tau",         f"tau_change_pfc ~ tau_meta + amyloid + {PFC_FU} + {COVARS}",               "tau_meta",   "Pathology and tau change"),
    Model("PFC tau change ~ baseline amyloid",     f"tau_change_pfc ~ tau_meta + amyloid + {PFC_FU} + {COVARS}",               "amyloid",    "Pathology and tau change"),
    Model("PFC tau change ~ H",                    f"tau_change_pfc ~ H + tau_meta + amyloid + mean_fd + {PFC_FU} + {COVARS}", "H",          "Hurst exponent and pathology"),
    Model("PFC tau change ~ baseline tau × H",     f"tau_change_pfc ~ H * tau_meta + amyloid + mean_fd + {PFC_FU} + {COVARS}", "H:tau_meta", "Hurst exponent moderation"),
    Model("PFC tau change ~ baseline amyloid × H", f"tau_change_pfc ~ H * amyloid + tau_meta + mean_fd + {PFC_FU} + {COVARS}", "H:amyloid",  "Hurst exponent moderation"),
]

# MMSE change models (Table 3)
# Each predictor on its own first then all three together
MMSE_MODELS = [
    Model("MMSE change ~ baseline tau (alone)",     f"mmse_slope ~ tau_meta + {MMSE_COVARS} + {COVARS}",                                           "tau_meta",          "Pathology and cognition"),
    Model("MMSE change ~ tau change (alone)",       f"mmse_slope ~ tau_change_meta + {MMSE_COVARS} + {COVARS}",                                    "tau_change_meta",   "Pathology and cognition"),
    Model("MMSE change ~ baseline amyloid (alone)", f"mmse_slope ~ amyloid + {MMSE_COVARS} + {COVARS}",                                            "amyloid",           "Pathology and cognition"),
    Model("MMSE change ~ baseline tau",             f"mmse_slope ~ tau_meta + tau_change_meta + amyloid + {MMSE_COVARS} + {COVARS}",               "tau_meta"),
    Model("MMSE change ~ tau change",               f"mmse_slope ~ tau_meta + tau_change_meta + amyloid + {MMSE_COVARS} + {COVARS}",               "tau_change_meta"),
    Model("MMSE change ~ baseline amyloid",         f"mmse_slope ~ tau_meta + tau_change_meta + amyloid + {MMSE_COVARS} + {COVARS}",               "amyloid"),
    Model("MMSE change ~ H",                        f"mmse_slope ~ H + tau_change_meta + tau_meta + amyloid + mean_fd + {MMSE_COVARS} + {COVARS}", "H",                 "Pathology and cognition"),
    Model("MMSE change ~ tau change × H",           f"mmse_slope ~ H * tau_change_meta + mean_fd + {MMSE_COVARS} + {COVARS}",                      "H:tau_change_meta", "Cognition moderation"),
    Model("MMSE change ~ baseline tau × H",         f"mmse_slope ~ H * tau_meta + mean_fd + {MMSE_COVARS} + {COVARS}",                             "H:tau_meta",        "Cognition moderation"),
    Model("MMSE change ~ baseline amyloid × H",     f"mmse_slope ~ H * amyloid + mean_fd + {MMSE_COVARS} + {COVARS}",                              "H:amyloid",         "Cognition moderation"),
]

# Cohort moderation models (Supplementary Tables 1 to 3 text)
# Whether each interaction differs between cohorts in CN participants. ADNI is the reference cohort
COHORT_MODELS = [
    Model("Tau change ~ baseline tau × H × cohort",         f"tau_change_meta ~ H * tau_meta * C(cohort) + amyloid + mean_fd + {META_FU} + {CN_COVARS}", "H:tau_meta:C(cohort)[T.bacs]", subset=CN),
    Model("PFC tau change ~ baseline tau × H × cohort",     f"tau_change_pfc ~ H * tau_meta * C(cohort) + amyloid + mean_fd + {PFC_FU} + {CN_COVARS}",   "H:tau_meta:C(cohort)[T.bacs]", subset=CN),
    Model("Tau change ~ baseline amyloid × H × cohort",     f"tau_change_meta ~ H * amyloid * C(cohort) + tau_meta + mean_fd + {META_FU} + {CN_COVARS}", "H:amyloid:C(cohort)[T.bacs]",  subset=CN),
    Model("PFC tau change ~ baseline amyloid × H × cohort", f"tau_change_pfc ~ H * amyloid * C(cohort) + tau_meta + mean_fd + {PFC_FU} + {CN_COVARS}",   "H:amyloid:C(cohort)[T.bacs]",  subset=CN),
]
# fmt: on
COHORT_CONTRAST = "BACS vs ADNI"  # the sample name of the cohort moderation rows

# Tables written from the model lists
MODEL_TABLES = {AGE_TABLE: AGE_MODELS, META_TABLE: META_MODELS, PFC_TABLE: PFC_MODELS, MMSE_TABLE: MMSE_MODELS}
COHORT_TABLES = {
    META_COHORT_TABLE: "Tau change ~ baseline tau × H × cohort",
    PFC_COHORT_TABLE: "PFC tau change ~ baseline tau × H × cohort",
    META_AMY_COHORT_TABLE: "Tau change ~ baseline amyloid × H × cohort",
    PFC_AMY_COHORT_TABLE: "PFC tau change ~ baseline amyloid × H × cohort",
}
MODEL_BY_LABEL = {model.label: model for model in AGE_MODELS + META_MODELS + PFC_MODELS + MMSE_MODELS + COHORT_MODELS}

# Every age model is fit on the subjects these models share. PFC tau ~ age keeps those with PFC tau
AGE_SAMPLE = ["Hurst exponent ~ age", "Tau ~ age"]

# FDR grouping built from the model lists. Anything without a family is reported uncorrected
FAMILIES: dict[str, list[str]] = {}
for _model in AGE_MODELS + META_MODELS + PFC_MODELS + MMSE_MODELS:
    if _model.family:
        FAMILIES.setdefault(_model.family, []).append(_model.label)

# ---------------------------------------------------------------------------
# Refits of the models above, each named by its label
# ---------------------------------------------------------------------------
# The baseline tau models are refit without each model's participants above COOKS_CUT (Supplementary Table 4)
COOKS_MODELS = ["Tau change ~ baseline tau", "PFC tau change ~ baseline tau"]
COOKS_FAMILY = {"Cook's distance exclusion": COOKS_MODELS}

# The interactions refit in every subsample (Supplementary Tables 1 to 3)
SENSITIVITY_TABLES = {
    META_SENS_TABLE: "Tau change ~ baseline tau × H",
    PFC_SENS_TABLE: "PFC tau change ~ baseline tau × H",
    META_AMY_SENS_TABLE: "Tau change ~ baseline amyloid × H",
    PFC_AMY_SENS_TABLE: "PFC tau change ~ baseline amyloid × H",
}

# The interactions given Johnson-Neyman bounds (Table 2 text)
JN_MODELS = [
    "Tau change ~ baseline tau × H",
    "PFC tau change ~ baseline tau × H",
    "Tau change ~ baseline amyloid × H",
    "PFC tau change ~ baseline amyloid × H",
]

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _read_visits() -> pd.DataFrame:
    """Reads DATA_PATH once and keeps every visit of the analysis cohort. The result is cached.

    Returns:
        The rows of the subjects whose baseline row has all SAMPLE_VARS, with SHORT_NAMES applied.

    Raises:
        FileNotFoundError: If the compiled dataset has not been built yet.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Compiled dataset not found: {DATA_PATH}\n"
            "Build it with build_dataset/run_dataset_pipeline.py (see README.md)."
        )
    df = pd.read_csv(DATA_PATH, low_memory=False).rename(columns=SHORT_NAMES)
    cohort = df[df["timepoint"] == 1].dropna(subset=SAMPLE_VARS)["id"]
    return df[df["id"].isin(cohort)].reset_index(drop=True)


def visits() -> pd.DataFrame:
    """Loads every visit of the analysis cohort.

    Returns:
        A copy of the cached visit rows.
    """
    return _read_visits().copy()


def baseline() -> pd.DataFrame:
    """Loads the baseline rows of the analysis cohort.

    Returns:
        One row per subject.
    """
    df = visits()
    return df[df["timepoint"] == 1]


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


def formula_columns(formula: str) -> list[str]:
    """Lists the dataset columns a formula uses.

    Args:
        formula: A model formula (e.g., "tau_meta ~ H + C(sex)").

    Returns:
        The column names in the order they appear. The "C" of a categorical term is skipped.
    """
    names = re.findall(r"[A-Za-z_]\w*", formula)
    return list(dict.fromkeys(name for name in names if name != "C"))


def model_frame(model: Model, rows: pd.DataFrame | None = None, standardize: bool = True) -> pd.DataFrame:
    """Builds the complete cases one model is fit on.

    Args:
        model: The model.
        rows: The rows to start from. Defaults to every visit for an LME and the baseline rows otherwise.
        standardize: Z-scores every variable in the formula that is not wrapped in C().

    Returns:
        The subject id and every column in the formula.
    """
    if rows is None:
        rows = visits() if model.lme else baseline()
    if model.subset:
        rows = rows.query(model.subset)
    cols = formula_columns(model.formula)
    df = rows[["id", *cols]].dropna().reset_index(drop=True)
    if standardize:
        categorical = set(re.findall(r"C\((\w+)\)", model.formula))
        for col in cols:
            if col not in categorical:
                df[col] = zscore(df[col])
    return df


def age_frame(model: Model, standardize: bool = True) -> pd.DataFrame:
    """Builds the complete cases of one age model on the subjects the AGE_SAMPLE models share.

    Args:
        model: One of AGE_MODELS.
        standardize: Z-scores every variable in the formula that is not wrapped in C().

    Returns:
        The subject id and every column in the formula.
    """
    shared = set.intersection(
        *(set(model_frame(MODEL_BY_LABEL[label], standardize=False)["id"]) for label in AGE_SAMPLE)
    )
    rows = visits() if model.lme else baseline()
    return model_frame(model, rows[rows["id"].isin(shared)], standardize)


# ---------------------------------------------------------------------------
# Fitting, result rows, and FDR correction
# ---------------------------------------------------------------------------


def fit_model(model: Model, df: pd.DataFrame) -> RegressionResultsWrapper | MixedLMResultsWrapper:
    """Fits one model, an LME when model.lme is set and OLS otherwise.

    Args:
        model: The model.
        df: Its complete cases from model_frame.

    Returns:
        The fitted statsmodels result.
    """
    if model.lme:
        return smf.mixedlm(model.formula, data=df, groups=df["id"]).fit()
    return smf.ols(model.formula, data=df).fit()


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


def result_row(model: Model, fit: RegressionResultsWrapper | MixedLMResultsWrapper, df: pd.DataFrame) -> dict:
    """Extracts the stats for the reported term into a result row.

    Args:
        model: The model.
        fit: Its fitted result from fit_model.
        df: The complete cases it was fit on.

    Returns:
        The model label, beta, 95% CI, raw p-value, R^2, n subjects, and the formula.
    """
    params = fit.fe_params if model.lme else fit.params
    ci_lo, ci_hi = fit.conf_int().loc[model.report]
    return {
        "model": model.label,
        "beta": params[model.report],
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": fit.pvalues[model.report],
        "r2": _lme_r2(fit) if model.lme else fit.rsquared,
        "n": df["id"].nunique(),
        "formula": model.formula,
    }


def run_model(model: Model, rows: pd.DataFrame | None = None) -> dict:
    """Fits one model on its complete cases and returns its result row.

    Args:
        model: The model.
        rows: The rows to start from (see model_frame).

    Returns:
        The result row from result_row.
    """
    df = model_frame(model, rows)
    return result_row(model, fit_model(model, df), df)


def _fdr_family(res: pd.DataFrame, families: dict | None = None) -> pd.DataFrame:
    """Corrects p-values within each family in FAMILIES.

    Args:
        res: A results frame with model and p_raw columns.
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


# ---------------------------------------------------------------------------
# Main models and refits
# ---------------------------------------------------------------------------


def run_main() -> pd.DataFrame:
    """Fits every model in MODEL_TABLES and FDR-corrects them within FAMILIES.

    Returns:
        One row per model in list order.
    """
    rows = []
    for model in AGE_MODELS:
        df = age_frame(model)
        rows.append(result_row(model, fit_model(model, df), df))
    rows += [run_model(model) for model in META_MODELS + PFC_MODELS + MMSE_MODELS]
    return _fdr_family(pd.DataFrame(rows))


def run_cooks_exclusion() -> pd.DataFrame:
    """Refits COOKS_MODELS without each model's participants above COOKS_CUT Cook's distance.

    Returns:
        One row per model with the number of participants excluded, FDR-corrected within COOKS_FAMILY.
    """
    base = baseline()
    rows = []
    for label in COOKS_MODELS:
        model = MODEL_BY_LABEL[label]
        df = model_frame(model)
        cooks = pd.Series(fit_model(model, df).get_influence().cooks_distance[0], index=df["id"])
        excluded = cooks.index[cooks > COOKS_CUT]
        row = run_model(model, base[~base["id"].isin(excluded)])
        rows.append({**row, "n_excluded": len(excluded)})
    return _fdr_family(pd.DataFrame(rows), COOKS_FAMILY)


def subsamples() -> list[tuple[str, pd.DataFrame]]:
    """Splits the baseline rows into the robustness subsamples.

    Returns:
        Pairs of subsample name and its baseline rows.
    """
    base = baseline()
    # The median split is on meta temporal tau, the predictor region for both outcomes
    median = base["tau_meta"].median()
    genotyped = base["apoe_e4"].notna()
    carrier = base["apoe_e4"].str.contains("E4", na=False)
    return [
        ("Whole cohort", base),
        ("ADNI", base[base["cohort"] == "adni"]),
        ("BACS", base[base["cohort"] == "bacs"]),
        ("ADNI cognitively normal", base[(base["cohort"] == "adni") & (base["diagnosis"] == "CN")]),
        ("Amyloid-positive", base[base["amyloid_status"] == 1]),
        ("Amyloid-negative", base[base["amyloid_status"] == 0]),
        ("APOE e4 carrier", base[carrier]),
        ("APOE e4 non-carrier", base[genotyped & ~carrier]),
        ("High baseline tau", base[base["tau_meta"] > median]),
        ("Low baseline tau", base[base["tau_meta"] < median]),
    ]


def run_sensitivity(model: Model) -> pd.DataFrame:
    """Refits one model in every subsample.

    Args:
        model: The model.

    Returns:
        One row per subsample.
    """
    return pd.DataFrame([{"sample": name, **run_model(model, rows)} for name, rows in subsamples()])


def johnson_neyman(model: Model) -> dict:
    """Finds the Johnson-Neyman cut in H for one interaction.

    The model is refit in raw units. At H = h the predictor's slope is b_x + b_xh * h. The two
    bounds are the h where that slope's t equals the critical t. They are the roots of a quadratic
    in h. The cut is the lower bound. This is the first bound interactions::johnson_neyman gives in R.

    Args:
        model: An H x predictor interaction model.

    Returns:
        The model label, the cut in raw H units, n, the number of subjects above the cut, and the
        formula. The cut is NaN when significance never changes with H.
    """
    df = model_frame(model, standardize=False)
    fit = fit_model(model, df)
    b, v = fit.params, fit.cov_params()
    x, xh = model.report.removeprefix("H:"), model.report
    t2 = stats.t.ppf(1 - JN_ALPHA / 2, fit.df_resid) ** 2
    roots = np.roots(
        [
            b[xh] ** 2 - t2 * v.loc[xh, xh],
            2 * (b[x] * b[xh] - t2 * v.loc[x, xh]),
            b[x] ** 2 - t2 * v.loc[x, x],
        ]
    )
    cut = roots.real.min() if np.isreal(roots).all() else np.nan
    return {
        "model": model.label,
        "jn_cut": cut,
        "n": len(df),
        "n_above_cut": int((df["H"] > cut).sum()),
        "formula": model.formula,
    }


# ---------------------------------------------------------------------------
# Printing and CSV export
# ---------------------------------------------------------------------------


def print_section(heading: str) -> None:
    """Prints a banner over a block of results.

    Args:
        heading: The section heading.
    """
    print(f"\n{'=' * 88}\n{heading}\n{'=' * 88}")


def print_formulas(res: pd.DataFrame, key: str = "model") -> None:
    """Prints the formula fit for each row. Rows are grouped so a shared formula prints once.

    Args:
        res: Any results frame carrying a formula column.
        key: Column naming the rows (e.g., "model", "sample").
    """
    groups = list(res.groupby("formula", sort=False))
    if len(groups) == 1:
        print(f"  model: {groups[0][0]}")
        return
    for formula, rows in groups:
        print(f"  {', '.join(rows[key].astype(str))}:")
        print(f"    model: {formula}")


def save_table(res: pd.DataFrame, out: Path, columns: list[str], key: str = "model") -> None:
    """Prints a results frame with its formulas and writes the given columns to CSV.

    Args:
        res: A results frame carrying a formula column.
        out: Destination CSV path.
        columns: The columns to print and write.
        key: Column naming the rows (e.g., "model", "sample").
    """
    print(f"\n{out.name}:")
    print_formulas(res, key)
    with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
        print(res[columns].to_string(index=False))
    res[columns].to_csv(out, index=False)
    print(f"Saved table: {out}  ({len(res)} rows)")


# ---------------------------------------------------------------------------
# Runs every model and writes the tables
# ---------------------------------------------------------------------------


def main() -> None:
    """Fits every model and refit and writes the results tables."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print_section("Age, meta temporal ROI, PFC, and MMSE change models")
    res = run_main()
    for out, models in MODEL_TABLES.items():
        save_table(res[res["model"].isin([model.label for model in models])], out, TABLE_COLS)

    print_section("Johnson-Neyman cuts in raw H units")
    save_table(pd.DataFrame([johnson_neyman(MODEL_BY_LABEL[label]) for label in JN_MODELS]), JN_TABLE, JN_COLS)

    print_section("Sensitivity analyses")
    save_table(run_cooks_exclusion(), COOKS_TABLE, TABLE_COLS + ["n_excluded"])
    for out, label in SENSITIVITY_TABLES.items():
        save_table(run_sensitivity(MODEL_BY_LABEL[label]), out, SENS_COLS, key="sample")
    for out, label in COHORT_TABLES.items():
        row = run_model(MODEL_BY_LABEL[label])
        save_table(pd.DataFrame([{"sample": COHORT_CONTRAST, **row}]), out, SENS_COLS, key="sample")


if __name__ == "__main__":
    main()

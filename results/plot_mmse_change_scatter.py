#!/usr/bin/env python3
"""Subject-level scatterplot of annual MMSE change against the meta temporal ROI Hurst
exponent. Both axes are adjusted for tau change and baseline tau plus baseline amyloid, age,
education, mean framewise displacement, baseline MMSE, MMSE follow-up and visits, diagnosis,
sex and cohort.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_all_models import (CATEGORICAL, CONTINUOUS, META_RENAME, OUTCOME_COVARS,
                            load_base, zscore)
from plot_tau_change_scatter import (BOX_COLOR, DX_MARKERS, DX_ORDER, HIST_COLOR,
                                     POINT_COLOR, REF_COLOR, REG_COLOR, _format_p,
                                     save_panel_figure)

FIG_DIR   = REPO_ROOT / "figures"
TABLE_CSV = REPO_ROOT / "tables/mmse_change_models.csv"

# The MMSE_SPECS row from fit_all_models.py that this figure uses
MODEL   = "MMSE change ~ H"
OUTCOME = "mmse_slope"
TERM    = "H"
# The other predictors in this model but not all
EXTRA_TERMS = ["suvr_change", "baseline_tau"]

# Readable axis labels
AXIS_LABELS = {
    "H":          "Meta temporal Hurst exponent",
    "mmse_slope": "Annual MMSE change (points/yr)",
}


def load_frame() -> pd.DataFrame:
    """Rebuilds the complete-case, z-scored frame the MMSE change ~ H model was fit on.

    Returns:
        pd.DataFrame: One row per subject, carrying the z-scored outcome, terms and
            continuous covariates plus the categorical covariates.
    """
    continuous = CONTINUOUS + OUTCOME_COVARS[OUTCOME]
    work = load_base().rename(columns=META_RENAME)
    cols = list({OUTCOME, TERM, *EXTRA_TERMS} | set(continuous) | set(CATEGORICAL))
    work = work[cols].dropna().copy()
    for col in {OUTCOME, TERM, *EXTRA_TERMS} | set(continuous):
        work[col] = zscore(work[col])
    return work.reset_index(drop=True)


def residualize(df: pd.DataFrame, col: str) -> np.ndarray:
    """Regresses one column on every covariate in the model except itself.

    Args:
        df (pd.DataFrame): The complete-case frame.
        col (str): The column to residualize ("mmse_slope" or "H").

    Returns:
        np.ndarray: The residuals of col after removing the covariate fit.
    """
    cont = EXTRA_TERMS + CONTINUOUS + OUTCOME_COVARS[OUTCOME]
    formula = f"{col} ~ " + " + ".join(cont + [f"C({c})" for c in CATEGORICAL])
    return smf.ols(formula, data=df).fit().resid.to_numpy()


def _joint_panel(x: np.ndarray, y: np.ndarray, dx: np.ndarray, xlabel: str, ylabel: str,
                 n: int, beta: float, p: float, p_fdr: float, ci: tuple) -> np.ndarray:
    """Renders the regression jointplot, with different shapes by diagnosis, to an image array.

    Args:
        x (np.ndarray): Residualized Hurst exponent values.
        y (np.ndarray): Residualized MMSE change values.
        dx (np.ndarray): Per-point diagnosis labels (CN, MCI, AD).
        xlabel (str): X-axis label.
        ylabel (str): Y-axis label.
        n (int): Number of subjects plotted (shown in the annotation box).
        beta (float): Standardized regression coefficient from the MMSE model table.
        p (float): Raw p-value from the same table row.
        p_fdr (float): FDR-corrected p-value from the same table row.
        ci (tuple): The (lo, hi) confidence intervals from the same table row. The figure
            CI band is drawn from the table data instead of seaborn's bootstrap, so the band
            and the annotated p-value come from the same fit.

    Returns:
        np.ndarray: An HxWx4 RGBA float image array of the rendered jointplot.
    """
    grid = sns.JointGrid(x=x, y=y, height=5)
    grid.ax_joint.set_axisbelow(True)
    grid.ax_joint.grid(True, color="0.93", linewidth=0.7)
    grid.ax_joint.axhline(0, color=REF_COLOR, linewidth=0.8, zorder=0)
    grid.ax_joint.axvline(0, color=REF_COLOR, linewidth=0.8, zorder=0)
    sns.regplot(x=x, y=y, ax=grid.ax_joint, scatter=False, color=REG_COLOR,
                ci=None, line_kws=dict(linewidth=2))
    # The band is the beta CI fanned out over x
    xs = np.linspace(x.min(), x.max(), 100)
    edges = np.vstack([ci[0] * xs, ci[1] * xs])
    grid.ax_joint.fill_between(xs, edges.min(axis=0), edges.max(axis=0),
                               color=REG_COLOR, alpha=0.15, linewidth=0)
    sns.scatterplot(x=x, y=y, style=dx, style_order=DX_ORDER, markers=DX_MARKERS,
                    color=POINT_COLOR, ax=grid.ax_joint, s=28, alpha=0.5,
                    edgecolor="none")
    sns.histplot(x=x, ax=grid.ax_marg_x, bins=20, kde=True, color=HIST_COLOR)
    sns.histplot(y=y, ax=grid.ax_marg_y, bins=20, kde=True, color=HIST_COLOR)

    grid.set_axis_labels(xlabel, ylabel, fontsize=11)
    grid.ax_joint.legend(title="Diagnosis", fontsize=9, title_fontsize=9,
                         loc="lower right", frameon=True)
    grid.ax_joint.text(
        0.05, 0.95,
        rf"$\beta_{{std}} = {beta:.2f}$; $p = {_format_p(p)}$" "\n"
        rf"$p_{{FDR}} = {_format_p(p_fdr)}$; $n = {n}$",
        transform=grid.ax_joint.transAxes, va="top", ha="left", fontsize=10,
        bbox=dict(boxstyle="round", facecolor=BOX_COLOR, edgecolor="none"),
    )

    buf = io.BytesIO()
    grid.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(grid.figure)
    buf.seek(0)
    return plt.imread(buf)


def main() -> None:
    """Builds the residualized MMSE change against Hurst exponent panel and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mmse = pd.read_csv(TABLE_CSV).set_index("model")
    df = load_frame()
    n = len(df)
    print(f"Complete-case subjects: {n}")

    beta  = float(mmse.loc[MODEL, "beta"])
    p     = float(mmse.loc[MODEL, "p_raw"])
    p_fdr = float(mmse.loc[MODEL, "p_fdr"])
    ci    = (float(mmse.loc[MODEL, "ci_lo"]), float(mmse.loc[MODEL, "ci_hi"]))

    x = residualize(df, TERM)
    y = residualize(df, OUTCOME)
    # Sanity check: the slope of the drawn line should equal the standardized beta from the table.
    slope = float(np.polyfit(x, y, 1)[0])
    print(f"  {MODEL}: table beta={beta:+.3f}  p={p:.4g}  p_fdr={p_fdr:.4g}  "
          f"(drawn slope={slope:+.3f})")

    panel = _joint_panel(x, y, df["diagnosis"].to_numpy(), AXIS_LABELS[TERM],
                         AXIS_LABELS[OUTCOME], n, beta, p, p_fdr, ci)
    save_panel_figure([panel], FIG_DIR / "mmse_change_scatter_meta.png")


if __name__ == "__main__":
    main()

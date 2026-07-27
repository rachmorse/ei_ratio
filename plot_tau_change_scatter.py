#!/usr/bin/env python3
"""Subject-level scatterplots of meta temporal ROI annual tau change against amyloid
and against baseline tau. Each predictor is adjusted for the other predictor plus age, 
education, diagnosis, sex and cohort. 
"""
import io
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hurst_tau_interaction_brain import load_base, zscore

FIG_DIR   = REPO_ROOT / "figures"
TABLE_CSV = REPO_ROOT / "tables/meta_temporal_models.csv"

# Create short names
COLS = {
    "tau_change":   "suvr_change_meta_temporal",
    "baseline_tau": "suvr_meta_temporal",
    "amyloid":      "amyloid_centiloids",
}

# Covariates shared by both residualization models 
CONT_COVARS = ["age_at_fmri", "edu"]
CAT_COVARS  = ["diagnosis", "sex", "cohort"]

# Readable axis labels
AXIS_LABELS = {
    "amyloid":      "Amyloid (centiloids)",
    "baseline_tau": "Baseline tau (SUVR)",
    "tau_change":   "Annual tau change (SUVR/yr)",
}

# Diagnosis shape encoding for the scatter points 
DX_ORDER   = ["CN", "MCI", "AD"]
DX_MARKERS = {"CN": "o", "MCI": "s", "AD": "^"}

PANELS = [
    ("amyloid",      ["baseline_tau"], "Tau change ~ amyloid"),
    ("baseline_tau", ["amyloid"],      "Tau change ~ baseline tau"),
]


def load_frame() -> pd.DataFrame:
    """Loads the baseline rows, renames the meta ROI columns and z-scores continuously.

    Returns:
        pd.DataFrame: A complete-case baseline frame carrying z-scored tau_change, baseline_tau,
            amyloid and continuous covariates plus the categorical covariates.
    """
    base = load_base().rename(columns={v: k for k, v in COLS.items()})
    keep = list(COLS) + CONT_COVARS + CAT_COVARS
    df = base[keep].dropna().reset_index(drop=True)
    for col in list(COLS) + CONT_COVARS:
        df[col] = zscore(df[col])
    return df


def residualize(df: pd.DataFrame, col: str, extra_cont: list) -> np.ndarray:
    """Regresses one column on the covariates and returns its residuals.

    Args:
        df (pd.DataFrame): The complete-case frame.
        col (str): The column to residualize (e.g. "tau_change" or "amyloid").
        extra_cont (list): Extra continuous covariates to add (e.g. ["amyloid"]).

    Returns:
        np.ndarray: The residuals of col after removing the covariate fit.
    """
    cont = extra_cont + CONT_COVARS
    formula = f"{col} ~ " + " + ".join(cont + [f"C({c})" for c in CAT_COVARS])
    return smf.ols(formula, data=df).fit().resid.to_numpy()


def _format_p(p: float) -> str:
    """Formats a p-value as mathtext, using scientific notation when small.

    Args:
        p (float): The p-value.

    Returns:
        str: A mathtext string such as "0.015" or "1.5\\times10^{-4}".
    """
    if p < 1e-3:
        exp  = int(np.floor(np.log10(p)))
        mant = p / 10 ** exp
        return f"{mant:.1f}\\times10^{{{exp}}}"
    return f"{p:.3f}"


def _joint_panel(x: np.ndarray, y: np.ndarray, dx: np.ndarray, xlabel: str,
                 ylabel: str, title: str, n: int, beta: float, p: float) -> np.ndarray:
    """Renders one regression jointplot, with different shapes by diagnosis, to an image array.

    Args:
        x (np.ndarray): Predictor values.
        y (np.ndarray): Outcome values.
        dx (np.ndarray): Per-point diagnosis labels (CN, MCI, AD).
        xlabel (str): X-axis label.
        ylabel (str): Y-axis label.
        title (str): Panel title.
        n (int): Number of subjects plotted (shown in the annotation box).
        beta (float): Standardized regression coefficient from the meta model table.
        p (float): Raw p-value from the meta model table.

    Returns:
        np.ndarray: An HxWx4 RGBA float image array of the rendered jointplot.
    """
    grid = sns.JointGrid(x=x, y=y, height=5)
    grid.ax_joint.axhline(0, color="0.7", linewidth=0.8, zorder=0)
    grid.ax_joint.axvline(0, color="0.7", linewidth=0.8, zorder=0)
    sns.regplot(x=x, y=y, ax=grid.ax_joint, scatter=False, color="steelblue",
                line_kws=dict(linewidth=2))
    sns.scatterplot(x=x, y=y, style=dx, style_order=DX_ORDER, markers=DX_MARKERS,
                    color="darkred", ax=grid.ax_joint, s=28, alpha=0.5,
                    edgecolor="none")
    sns.histplot(x=x, ax=grid.ax_marg_x, bins=20, kde=True, color="steelblue")
    sns.histplot(y=y, ax=grid.ax_marg_y, bins=20, kde=True, color="steelblue")

    grid.set_axis_labels(xlabel, ylabel, fontsize=11)
    grid.ax_joint.legend(title="Diagnosis", fontsize=9, title_fontsize=9,
                         loc="lower right", frameon=True)
    grid.figure.suptitle(title, y=1.02, fontsize=11)
    grid.ax_joint.text(
        0.05, 0.95, rf"$\beta = {beta:.2f}$; $p = {_format_p(p)}$; $n = {n}$",
        transform=grid.ax_joint.transAxes, va="top", ha="left", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="lightsteelblue", edgecolor="none"),
    )

    buf = io.BytesIO()
    grid.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(grid.figure)
    buf.seek(0)
    return plt.imread(buf)


def save_panel_figure(panels: list, out_path: Path, suptitle: str) -> None:
    """Assembles the rendered jointplots into one multi-panel figure (2 columns).

    Args:
        panels (list): List of HxWx4 image arrays, one per analysis.
        out_path (Path): Path to write the combined PNG.
        suptitle (str): Figure-level title.
    """
    ncols = 2
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.2, nrows * 5.2))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, panel, letter in zip(axes, panels, "ABCDEFGH"):
        ax.imshow(panel)
        ax.set_title(letter, loc="left", fontweight="bold", fontsize=16)
    fig.suptitle(suptitle, fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_path}")


def main() -> None:
    """Builds the residualized tau change scatter panels and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(TABLE_CSV).set_index("model")
    df = load_frame()
    n = len(df)
    print(f"Complete-case subjects: {n}")

    dx = df["diagnosis"].to_numpy()
    panels = []
    for predictor, extra, model in PANELS:
        x = residualize(df, predictor, extra)
        y = residualize(df, "tau_change", extra)
        xlabel = f"{AXIS_LABELS[predictor]} (residual)"
        ylabel = f"{AXIS_LABELS['tau_change']} (residual)"
        title  = f"{AXIS_LABELS[predictor].split(' (')[0]} vs tau change, adjusted"

        beta, p = float(meta.loc[model, "beta"]), float(meta.loc[model, "p_raw"])
        # Sanity check: the slope of the drawn variable line should equal the standardized beta from the table.
        slope = float(np.polyfit(x, y, 1)[0])
        print(f"  {title}: table beta={beta:+.3f}  p={p:.4g}  (drawn slope={slope:+.3f})")
        panels.append(_joint_panel(x, y, dx, xlabel, ylabel, title, n, beta, p))

    save_panel_figure(panels, FIG_DIR / "tauchange_scatter_meta.png",
                      suptitle="Meta temporal ROI: annual tau change vs amyloid and baseline tau")


if __name__ == "__main__":
    main()

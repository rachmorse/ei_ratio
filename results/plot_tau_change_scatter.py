#!/usr/bin/env python3
"""Subject-level scatterplots of annual tau change against amyloid and baseline tau, and of
bilateral middle temporal gyrus (MTG) tau change against amyloid and meta temporal baseline tau
excluding the MTG. Each predictor is adjusted for the other predictor plus age, education, PET
follow-up duration and visits, diagnosis, sex and cohort.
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
from fit_all_models import load_base, mtg_base, zscore, PET_FOLLOWUP, PET_N_VISITS

FIG_DIR   = REPO_ROOT / "figures"
TABLE_CSV = REPO_ROOT / "tables/meta_temporal_models.csv"
MTG_CSV   = REPO_ROOT / "tables/mtg_models.csv"

# Create short names
COLS = {
    "tau_change":   "suvr_change_meta_temporal",
    "baseline_tau": "suvr_meta_temporal",
    "amyloid":      "amyloid_centiloids",
}

# Covariates shared by both residualization models, without mean_fd to match the table models
# which only adjust for motion when H is a term
CONT_COVARS = ["age_at_fmri", "edu", PET_FOLLOWUP, PET_N_VISITS]
CAT_COVARS  = ["diagnosis", "sex", "cohort"]

# Readable axis labels
AXIS_LABELS = {
    "amyloid":      "Baseline amyloid (centiloids)",
    "baseline_tau": "Meta temporal baseline tau (SUVR)",
    "tau_change":   "Meta temporal annual tau change (SUVR/yr)",
    "mtg_change":   "Middle temporal annual tau change (SUVR/yr)",
}

# Diagnosis shape encoding for the scatter points
DX_ORDER   = ["CN", "MCI", "AD"]
DX_MARKERS = {"CN": "o", "MCI": "s", "AD": "^"}

# Panel colors
REG_COLOR   = "steelblue"       # regression line and its confidence band
HIST_COLOR  = "steelblue"       # marginal histograms
POINT_COLOR = "darkred"         # scatter points
BOX_COLOR   = "#b0c4de"         # annotation box fill
REF_COLOR   = "0.7"             # zero reference lines

# One panel per model
PANELS = [
    dict(predictor="baseline_tau", extra=["amyloid"], mtg=False, table=TABLE_CSV,
         model="Tau change ~ baseline tau", xlabel=AXIS_LABELS["baseline_tau"],
         ylabel=AXIS_LABELS["tau_change"]),
    dict(predictor="amyloid", extra=["baseline_tau"], mtg=False, table=TABLE_CSV,
         model="Tau change ~ baseline amyloid", xlabel=AXIS_LABELS["amyloid"],
         ylabel=AXIS_LABELS["tau_change"]),
    dict(predictor="baseline_tau", extra=["amyloid"], mtg=True, table=MTG_CSV,
         model="Middle temporal tau change ~ baseline tau",
         xlabel=AXIS_LABELS["baseline_tau"], ylabel=AXIS_LABELS["mtg_change"]),
    dict(predictor="amyloid", extra=["baseline_tau"], mtg=True, table=MTG_CSV,
         model="Middle temporal tau change ~ baseline amyloid",
         xlabel=AXIS_LABELS["amyloid"], ylabel=AXIS_LABELS["mtg_change"]),
]

Y_PAD = 0.04   # share of the shared y-range left as padding


def load_frame(mtg: bool = False) -> pd.DataFrame:
    """Loads the baseline rows, renames the meta ROI columns and z-scores continuously.

    Args:
        mtg (bool): Swaps in the meta temporal predictors that exclude the middle temporal
            gyrus and the bilateral middle temporal tau change outcome.

    Returns:
        pd.DataFrame: A complete-case baseline frame carrying z-scored tau_change, baseline_tau,
            amyloid and continuous covariates plus the categorical covariates.
    """
    base = (mtg_base() if mtg else load_base()).rename(columns={v: k for k, v in COLS.items()})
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
                 ylabel: str, n: int, beta: float, p: float,
                 ci: tuple = None, ylim: tuple = None) -> np.ndarray:
    """Renders one regression jointplot, with different shapes by diagnosis, to an image array.

    Args:
        x (np.ndarray): Predictor values.
        y (np.ndarray): Outcome values.
        dx (np.ndarray): Per-point diagnosis labels (CN, MCI, AD).
        xlabel (str): X-axis label.
        ylabel (str): Y-axis label.
        n (int): Number of subjects plotted (shown in the annotation box).
        beta (float): Standardized regression coefficient from the meta model table.
        p (float): Raw p-value from the meta model table.
        ci (tuple): The (lo, hi) confidence intervals from the same table row. When
            given, the figure CI band is drawn from the table data instead of seaborn's bootstrap.
            Ensures the CI band and the annotated p-value come from the same fit.
        ylim (tuple): The (lower, upper) y-limits, shared across panels so their slopes
            stay comparable. Defaults to whatever the panel's own data needs.

    Returns:
        np.ndarray: An HxWx4 RGBA float image array of the rendered jointplot.
    """
    grid = sns.JointGrid(x=x, y=y, height=5)
    grid.ax_joint.set_axisbelow(True)
    grid.ax_joint.grid(True, color="0.93", linewidth=0.7)
    grid.ax_joint.axhline(0, color=REF_COLOR, linewidth=0.8, zorder=0)
    grid.ax_joint.axvline(0, color=REF_COLOR, linewidth=0.8, zorder=0)
    sns.regplot(x=x, y=y, ax=grid.ax_joint, scatter=False, color=REG_COLOR,
                ci=None if ci else 95, line_kws=dict(linewidth=2))
    if ci:
        # Both axes are residuals, so the line runs through the origin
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

    if ylim:
        grid.ax_joint.set_ylim(*ylim)
    grid.set_axis_labels(xlabel, ylabel, fontsize=11)
    grid.ax_joint.legend(title="Diagnosis", fontsize=9, title_fontsize=9,
                         loc="lower right", frameon=True)
    grid.ax_joint.text(
        0.05, 0.95, rf"$\beta_{{std}} = {beta:.2f}$; $p = {_format_p(p)}$; $n = {n}$",
        transform=grid.ax_joint.transAxes, va="top", ha="left", fontsize=10,
        bbox=dict(boxstyle="round", facecolor=BOX_COLOR, edgecolor="none"),
    )

    buf = io.BytesIO()
    grid.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(grid.figure)
    buf.seek(0)
    return plt.imread(buf)


def save_panel_figure(panels: list, out_path: Path, ncols: int = 3) -> None:
    """Assembles the rendered jointplots into one multi-panel figure, filled row by row.

    Args:
        panels (list): List of HxWx4 image arrays, one per analysis.
        out_path (Path): Path to write the combined PNG.
        ncols (int): Maximum number of panels per row.
    """
    ncols = min(len(panels), ncols)
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.2, nrows * 5.2))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    # No letter for a single panel
    letters = "" if len(panels) == 1 else "ABCD"
    for ax, panel, letter in zip(axes, panels, letters or [None]):
        ax.imshow(panel)
        if letter:
            ax.set_title(letter, loc="left", fontweight="bold", fontsize=16, y=0.94, pad=0)
    fig.tight_layout(pad=0.4, w_pad=0.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_path}")


def main() -> None:
    """Builds the residualized tau change scatter panels and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tables = {path: pd.read_csv(path).set_index("model")
              for path in {spec["table"] for spec in PANELS}}

    built = []
    for spec in PANELS:
        df = load_frame(spec["mtg"])
        n = len(df)
        x = residualize(df, spec["predictor"], spec["extra"])
        y = residualize(df, "tau_change", spec["extra"])
        xlabel = spec["xlabel"]
        label  = f"{xlabel.split(' (')[0]} vs tau change, adjusted"

        row = tables[spec["table"]].loc[spec["model"]]
        beta, p = float(row["beta"]), float(row["p_raw"])
        ci = (float(row["ci_lo"]), float(row["ci_hi"]))
        # Sanity check: the slope of the drawn variable line should equal the standardized beta from the table.
        slope = float(np.polyfit(x, y, 1)[0])
        print(f"  {label}: n={n}  table beta={beta:+.3f}  p={p:.4g}  "
              f"(drawn slope={slope:+.3f})")
        built.append(dict(x=x, y=y, dx=df["diagnosis"].to_numpy(), xlabel=xlabel,
                          ylabel=spec["ylabel"], n=n, beta=beta, p=p, ci=ci))

    # Every outcome is z-scored before residualizing so the panels share one y-scale
    lo = min(b["y"].min() for b in built)
    hi = max(b["y"].max() for b in built)
    pad = (hi - lo) * Y_PAD
    ylim = (lo - pad, hi + pad)

    panels = [_joint_panel(b["x"], b["y"], b["dx"], b["xlabel"],
                           b["ylabel"], b["n"], b["beta"], b["p"], b["ci"],
                           ylim=ylim)
              for b in built]
    save_panel_figure(panels, FIG_DIR / "tau_change_scatter_meta.png", ncols=2)


if __name__ == "__main__":
    main()

"""Plot style and drawing helpers shared by the figure scripts in results/."""

import io
import math
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from fit_all_models import Model, model_frame
from matplotlib.colors import to_rgba

# Panel colors
REG_COLOR = "steelblue"  # regression line and its confidence band
HIST_COLOR = "steelblue"  # marginal histograms
POINT_COLOR = "darkred"  # scatter points
BOX_COLOR = "#b0c4de"  # annotation box fill
REF_COLOR = "0.7"  # light grey for the x = 0 and y = 0 lines in the residual panels

# Diagnosis shape encoding for the scatter points
DX_ORDER = ["CN", "MCI", "AD"]
DX_MARKERS = {"CN": "o", "MCI": "s", "AD": "^"}

# Scatter points. Only the fill carries POINT_ALPHA and the outline stays opaque
MARKER_SIZE = 20
POINT_ALPHA = 0.4
EDGE_WIDTH = 0.6

PANEL_HEIGHT = 5  # inches per jointplot
FIG_DPI = 200


def load_results(*tables: Path) -> pd.DataFrame:
    """Reads result tables from fit_all_models.py into one frame indexed by model label.

    Args:
        *tables: Paths of the result tables.

    Returns:
        The rows of every table indexed by model label.
    """
    return pd.concat([pd.read_csv(path) for path in tables]).set_index("model")


def format_p(p: float) -> str:
    """Formats a p-value as mathtext. Small values use scientific notation.

    Args:
        p: The p-value.

    Returns:
        A mathtext string such as "0.015" or "1.5\\times10^{-4}".
    """
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / 10**exp
        return f"{mant:.1f}\\times10^{{{exp}}}"
    return f"{p:.3f}"


def residualize(model: Model, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Regresses a model's reported predictor and its outcome on every other term of the model.

    The slope of the outcome residuals on the predictor residuals equals the model's beta for
    the reported term.

    Args:
        model: An OLS model whose reported term is a main effect.
        df: Its complete cases from model_frame.

    Returns:
        The predictor residuals and the outcome residuals.

    Raises:
        ValueError: If the reported term is not one of the terms joined by "+" in the formula.
    """
    outcome, rhs = model.formula.split(" ~ ")
    terms = rhs.split(" + ")
    if model.report not in terms:
        raise ValueError(f"{model.label}: {model.report} is not a main effect in the formula")
    others = " + ".join(term for term in terms if term != model.report)
    x = smf.ols(f"{model.report} ~ {others}", data=df).fit().resid.to_numpy()
    y = smf.ols(f"{outcome} ~ {others}", data=df).fit().resid.to_numpy()
    return x, y


def residual_points(model: Model, row: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds the residualized points of one model and prints them against its table row.

    Args:
        model: An OLS model whose reported term is a main effect.
        row: The model's row from its results table.

    Returns:
        The predictor residuals, the outcome residuals, and the per-point diagnosis labels.
    """
    df = model_frame(model)
    x, y = residualize(model, df)
    # Sanity check: the slope of the drawn variable line should equal the standardized beta from the table
    slope = float(np.polyfit(x, y, 1)[0])
    print(
        f"  {model.label}: n plotted={len(df)} (table {int(row['n'])})  beta={row['beta']:+.3f}  "
        f"p={row['p_raw']:.4g}  p_fdr={row['p_fdr']:.4g}  (drawn slope={slope:+.3f})"
    )
    return x, y, df["diagnosis"].to_numpy()


def new_panel(x: np.ndarray, y: np.ndarray) -> sns.JointGrid:
    """Starts one jointplot panel with light gridlines behind the data.

    Args:
        x: X-axis values.
        y: Y-axis values.

    Returns:
        The empty JointGrid.
    """
    grid = sns.JointGrid(x=x, y=y, height=PANEL_HEIGHT)
    grid.ax_joint.set_axisbelow(True)
    grid.ax_joint.grid(True, color="0.93", linewidth=0.7)
    return grid


def draw_residual_fit(ax: plt.Axes, x: np.ndarray, y: np.ndarray, ci: tuple[float, float]) -> None:
    """Draws the zero lines, the regression line, and the table CI band of a residualized OLS panel.

    Only for panels whose axes are both OLS residuals. The line then runs through the origin
    with the standardized beta as its slope. The band is the beta CI from the model table
    fanned out over x. The band and the annotated stats come from the same fit.

    Args:
        ax: The panel's joint axes.
        x: Residualized predictor values.
        y: Residualized outcome values.
        ci: The (lo, hi) confidence interval of the standardized beta.
    """
    ax.axhline(0, color=REF_COLOR, linewidth=0.8, zorder=0)
    ax.axvline(0, color=REF_COLOR, linewidth=0.8, zorder=0)
    sns.regplot(x=x, y=y, ax=ax, scatter=False, color=REG_COLOR, ci=None, line_kws={"linewidth": 2})
    xs = np.linspace(x.min(), x.max(), 100)
    edges = np.vstack([ci[0] * xs, ci[1] * xs])
    ax.fill_between(xs, edges.min(axis=0), edges.max(axis=0), color=REG_COLOR, alpha=0.15, linewidth=0)


def draw_points(ax: plt.Axes, x: np.ndarray, y: np.ndarray, dx: np.ndarray, **kwargs) -> None:
    """Draws the scatter points with one marker shape per diagnosis.

    Args:
        ax: The panel's joint axes.
        x: X-axis values.
        y: Y-axis values.
        dx: Per-point diagnosis labels (CN, MCI, AD).
        **kwargs: Extra seaborn scatterplot arguments (e.g., zorder).
    """
    sns.scatterplot(
        x=x,
        y=y,
        style=dx,
        style_order=DX_ORDER,
        markers=DX_MARKERS,
        color=to_rgba(POINT_COLOR, POINT_ALPHA),
        edgecolor=POINT_COLOR,
        linewidth=EDGE_WIDTH,
        s=MARKER_SIZE,
        ax=ax,
        **kwargs,
    )


def finish_panel(
    grid: sns.JointGrid,
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    stats: str,
    legend_loc: str,
    ylim: tuple[float, float] | None = None,
    xlim: tuple[float, float] | None = None,
) -> np.ndarray:
    """Adds the marginal histograms, labels, legend, and stats box and renders the panel.

    Args:
        grid: The panel from new_panel with its data already drawn.
        x: X-axis values for the top histogram.
        y: Y-axis values for the side histogram.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        stats: Mathtext shown in the stats box.
        legend_loc: Matplotlib location of the diagnosis legend.
        ylim: Optional (lower, upper) y-limits shared across panels.
        xlim: Optional (lower, upper) x-limits.

    Returns:
        An HxWx4 RGBA float image array of the rendered panel.
    """
    sns.histplot(x=x, ax=grid.ax_marg_x, bins=20, kde=True, color=HIST_COLOR)
    sns.histplot(y=y, ax=grid.ax_marg_y, bins=20, kde=True, color=HIST_COLOR)
    if ylim:
        grid.ax_joint.set_ylim(*ylim)
    if xlim:
        grid.ax_joint.set_xlim(*xlim)
    grid.set_axis_labels(xlabel, ylabel, fontsize=11)
    grid.ax_joint.legend(title="Diagnosis", fontsize=9, title_fontsize=9, loc=legend_loc, frameon=True)
    grid.ax_joint.text(
        0.05,
        0.98,
        stats,
        transform=grid.ax_joint.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": BOX_COLOR, "edgecolor": "none"},
    )

    buf = io.BytesIO()
    grid.savefig(buf, format="png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(grid.figure)
    buf.seek(0)
    return plt.imread(buf)


def residual_panel(
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    xlabel: str,
    ylabel: str,
    row: pd.Series,
    ylim: tuple[float, float] | None = None,
    xlim: tuple[float, float] | None = None,
) -> np.ndarray:
    """Renders one residualized OLS panel with one marker shape per diagnosis.

    Args:
        x: Residualized predictor values.
        y: Residualized outcome values.
        dx: Per-point diagnosis labels (CN, MCI, AD).
        xlabel: X-axis label.
        ylabel: Y-axis label.
        row: The model's row from its results table. It sets the CI band and the stats box.
        ylim: Optional (lower, upper) y-limits shared across panels to keep their slopes comparable.
        xlim: Optional (lower, upper) x-limits.

    Returns:
        An HxWx4 RGBA float image array of the rendered panel.
    """
    grid = new_panel(x, y)
    draw_residual_fit(grid.ax_joint, x, y, (row["ci_lo"], row["ci_hi"]))
    draw_points(grid.ax_joint, x, y, dx)
    stats = (
        rf"$\beta_{{std}} = {row['beta']:.2f}$; $n = {int(row['n'])}$"
        "\n"
        rf"$p = {format_p(row['p_raw'])}$; $p_{{FDR}} = {format_p(row['p_fdr'])}$"
    )
    return finish_panel(grid, x, y, xlabel, ylabel, stats, legend_loc="lower right", ylim=ylim, xlim=xlim)


def save_panel_figure(panels: list[np.ndarray], out_path: Path, ncols: int = 3) -> None:
    """Assembles the rendered panels into one multi-panel figure filled row by row.

    Args:
        panels: HxWx4 image arrays, one per analysis.
        out_path: Path to write the combined PNG.
        ncols: Maximum number of panels per row.
    """
    ncols = min(len(panels), ncols)
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.2, nrows * 5.2))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    # No letter for a single panel
    letters = [None] if len(panels) == 1 else string.ascii_uppercase
    for ax, panel, letter in zip(axes, panels, letters):
        ax.imshow(panel)
        if letter:
            ax.set_title(letter, loc="left", fontweight="bold", fontsize=16, y=0.94, pad=0)
    fig.tight_layout(pad=0.4, w_pad=0.0)
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_path}")

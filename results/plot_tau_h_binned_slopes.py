#!/usr/bin/env python3
"""Binned slopes view of the H x baseline-tau interaction on annual tau change,
for the meta temporal ROI.

The adjusted interaction model tau_change ~ baseline_tau * H + covariates is fit once.
H is then split into 10 bins, and each bin gets its own predicted tau_change ~ baseline_tau
line: solid over the baseline tau values observed in that bin, and transparent where the
line is extrapolated across the rest of the sample's baseline tau range.

Everything is in raw SUVR units, not residuals, and covariates are adjusted for by holding
them at a reference (means / modes).
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.colors import ListedColormap, Normalize, to_hex
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
import hurst_tau_interaction_brain as HB
import yabplot as yab
from plot_hurst_brain import _trim_whitespace, _crop_colorbar

FIG_DIR   = REPO_ROOT / "figures"
TABLE_CSV = REPO_ROOT / "tables/meta_temporal_models.csv"

N_BINS = 10                          # H bins, one predicted line each
CMAP   = plt.colormaps["coolwarm"]   # H colomap
LINE_W = 3.5
N_PRED = 40                          # points per predicted line
EXT_ALPHA = 0.45                     # out-of-range extension opacity
BOX_BLUE  = CMAP(0.40)               # annotation box fill, from the colormap
BRAIN_FILL = to_hex(CMAP(0.85))      # meta ROI mask fill, from the colormap

INTERACTION_MODEL = "Tau change ~ baseline tau × H"

# Continuous covariates, matching the tau change model in hurst_tau_interaction_brain
CONTINUOUS = HB.CONTINUOUS + HB.OUTCOME_COVARS["tau_change"]

# Meta temporal ROIs as yabplot regions
META_CORTICAL = [f"{h}_{r}" for h in ("L", "R")
                 for r in ("entorhinal", "parahippocampal", "inferiortemporal",
                           "middletemporal", "fusiform")]
META_SUBCORTICAL = ["Left-Amygdala", "Right-Amygdala"]


def load_raw_frame() -> pd.DataFrame:
    """Loads the complete-case meta ROI frame in raw units.

    Returns:
        pd.DataFrame: A baseline frame with tau_change, baseline_tau, H and the interaction
            covariates, one row per subject, no missing values.
    """
    base = HB.load_base().rename(columns=HB.META_RENAME)
    keep = ["tau_change", "baseline_tau", "H"] + CONTINUOUS + HB.CATEGORICAL
    return base[keep].dropna().reset_index(drop=True)


def fit_interaction(df: pd.DataFrame):
    """Fits the adjusted H x baseline-tau interaction on annual tau change.

    Args:
        df (pd.DataFrame): The complete-case meta ROI frame.

    Returns:
        The fitted statsmodels OLS result (raw units).
    """
    covars = CONTINUOUS + [f"C({c})" for c in HB.CATEGORICAL]
    formula = "tau_change ~ baseline_tau * H + " + " + ".join(covars)
    print(f"Fitting interaction model: {formula}")
    return smf.ols(formula, data=df).fit()


def reference_row(df: pd.DataFrame) -> dict:
    """Builds the covariate reference at which the predicted lines are drawn.

    Continuous covariates are held at their mean and categorical covariates at their
    most common level, so the covariate contribution is a constant intercept shift.

    Args:
        df (pd.DataFrame): The complete-case meta ROI frame.

    Returns:
        dict: Covariate name to the held-fixed reference value.
    """
    ref = {c: df[c].mean() for c in CONTINUOUS}
    ref.update({c: df[c].mode().iloc[0] for c in HB.CATEGORICAL})
    return ref


def _predict(fit, bt: np.ndarray, h_rep: float, ref: dict) -> np.ndarray:
    """Predicts tau change over a baseline-tau grid at fixed H and covariates.

    Args:
        fit: The fitted interaction model.
        bt (np.ndarray): Baseline-tau values to predict at.
        h_rep (float): The bin's representative H.
        ref (dict): The covariate reference from reference_row.

    Returns:
        np.ndarray: The predicted tau change at each baseline-tau value.
    """
    return fit.predict(pd.DataFrame({"baseline_tau": bt, "H": h_rep, **ref})).to_numpy()


def binned_lines(df: pd.DataFrame, fit, ref: dict) -> list:
    """Builds one predicted baseline_tau -> tau_change line per H bin.

    Args:
        df (pd.DataFrame): The complete-case meta ROI frame.
        fit: The fitted interaction model.
        ref (dict): The covariate reference from reference_row.

    Returns:
        list: (obs_bt, obs_pred, full_bt, full_pred, representative H) tuples, one
            per non-empty H bin.
    """
    bins = pd.qcut(df["H"], N_BINS, duplicates="drop")
    full_bt = np.linspace(df["baseline_tau"].min(), df["baseline_tau"].max(), N_PRED)
    lines = []
    for _, grp in df.groupby(bins, observed=True):
        if len(grp) < 2:
            continue
        h_rep = grp["H"].mean()
        obs_bt = np.linspace(grp["baseline_tau"].min(), grp["baseline_tau"].max(), N_PRED)
        lines.append((obs_bt, _predict(fit, obs_bt, h_rep, ref),
                      full_bt, _predict(fit, full_bt, h_rep, ref), h_rep))
    return lines


def _format_p(p: float) -> str:
    """Formats a p-value as mathtext, using scientific notation when small.

    Args:
        p (float): The p-value.

    Returns:
        str: A mathtext string such as "0.006" or "1.5\\times10^{-4}".
    """
    if p < 1e-3:
        exp  = int(np.floor(np.log10(p)))
        mant = p / 10 ** exp
        return f"{mant:.1f}\\times10^{{{exp}}}"
    return f"{p:.3f}"


def panel(ax: plt.Axes, df: pd.DataFrame, lines: list, norm: Normalize,
          beta: float, p: float) -> None:
    """Draws one binned-slope panel for the figure.

    Args:
        ax (plt.Axes): The Matplotlib axis to draw on.
        df (pd.DataFrame): The complete-case meta ROI frame.
        lines (list): Predicted lines from binned_lines.
        norm (Normalize): The H to colour normalisation, shared with the colourbar.
        beta (float): Standardized interaction beta from the meta model table.
        p (float): FDR-corrected interaction p-value from the meta model table.
    """
    ax.set_axisbelow(True)
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.axhline(0, color="0.6", linewidth=0.9, zorder=1)

    for obs_bt, obs_y, full_bt, full_y, h_rep in lines:
        color = CMAP(norm(h_rep))
        ax.plot(full_bt, full_y, color=color, lw=LINE_W, alpha=EXT_ALPHA,
                solid_capstyle="round", zorder=2)
        ax.plot(obs_bt, obs_y, color=color, lw=LINE_W, alpha=0.95,
                solid_capstyle="round", zorder=3)

    ax.set_xlabel("Baseline tau (SUVR)", fontsize=14)
    ax.set_ylabel("Annual tau change (SUVR/yr)", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.text(0.05, 0.95,
            rf"H $\times$ baseline tau: $\beta = {beta:.2f}$, "
            rf"$p_{{FDR}} = {_format_p(p)}$, $n = {len(df)}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=13,
            bbox=dict(boxstyle="round", facecolor=BOX_BLUE, edgecolor="none"))


def colourbar(fig: plt.Figure, cax: plt.Axes, norm: Normalize) -> None:
    """Draws the H colourbar that the panel's line colours are read from.

    Args:
        fig (plt.Figure): The figure the colourbar belongs to.
        cax (plt.Axes): The Matplotlib axis to draw the colourbar in.
        norm (Normalize): The H to colour normalisation used by the panel.
    """
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Hurst exponent", fontsize=14)
    cbar.ax.tick_params(labelsize=12)


def make_figure(df: pd.DataFrame, lines: list, beta: float, p: float,
                out_path: Path) -> Path:
    """Assembles the binned-slope panel and its H colourbar.

    Args:
        df (pd.DataFrame): The complete-case meta ROI frame.
        lines (list): Predicted lines from binned_lines.
        beta (float): Standardized interaction beta from the meta model table.
        p (float): FDR-corrected interaction p-value from the meta model table.
        out_path (Path): Destination PNG path.

    Returns:
        Path: The path to the saved figure.
    """
    norm = Normalize(vmin=df["H"].min(), vmax=df["H"].max())

    fig = plt.figure(figsize=(7.8, 6.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[30, 1], wspace=0.06)
    panel(fig.add_subplot(gs[0, 0]), df, lines, norm, beta, p)
    colourbar(fig, fig.add_subplot(gs[0, 1]), norm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")
    return out_path


def render_meta_mask_views(temp_path: Path, fill_color: str = BRAIN_FILL,
                           style: str = "matte") -> dict:
    """Renders the meta ROI as a solid mask on cortical and subcortical surfaces.

    Args:
        temp_path (Path): Directory for the intermediate per view PNGs.
        fill_color (str): Hex colour used to fill the ROI regions.
        style (str): yabplot rendering style.

    Returns:
        dict: Mapping of panel name to its trimmed RGBA image array.
    """
    cmap = ListedColormap([fill_color])
    panels = {}

    cort_kw = dict(data={r: 1.0 for r in META_CORTICAL}, atlas="aparc",
                   vminmax=[0, 1], cmap=cmap, bmesh="midthickness",
                   figsize=(6, 6), style=style, display_type="object")
    for view in ["left_lateral", "left_medial", "right_medial", "right_lateral", "inferior"]:
        png = temp_path / f"meta_{view}.png"
        print(f"  Rendering cortical surface ({view})...")
        plotter = yab.plot_cortical(views=[view], **cort_kw)
        plotter.screenshot(str(png), transparent_background=True, scale=5)
        plotter.close()
        panels[view] = _trim_whitespace(_crop_colorbar(imread(str(png))))

    # Glass brain view of the amygdala, nan_alpha=0 hides other subcortical ROIs
    sub_kw = dict(data={r: 1.0 for r in META_SUBCORTICAL}, atlas="aseg",
                  vminmax=[0, 1], cmap=cmap, nan_alpha=0, figsize=(6, 6), style=style,
                  bmesh_color="lightgray", bmesh_alpha=0.15, display_type="object")
    png = temp_path / "meta_subcortical.png"
    print("  Rendering subcortical...")
    plotter = yab.plot_subcortical(views=["inferior"], **sub_kw)
    plotter.screenshot(str(png), transparent_background=True, scale=5)
    plotter.close()
    panels["subcortical"] = _trim_whitespace(_crop_colorbar(imread(str(png))))
    return panels


def make_brain_figure(df: pd.DataFrame, lines: list, beta: float, p: float,
                      out_path: Path, style: str = "matte") -> Path:
    """Builds the whole figure (binned-slope panel with the meta ROI surface panel below it).

    Args:
        df (pd.DataFrame): The complete-case meta ROI frame.
        lines (list): Predicted lines from binned_lines.
        beta (float): Standardized interaction beta from the meta model table.
        p (float): FDR-corrected interaction p-value from the meta model table.
        out_path (Path): Destination PNG path.
        style (str): yabplot rendering style.

    Returns:
        Path: The path to the saved figure.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.parent / "temp_meta_brain_slopes"
    temp_path.mkdir(parents=True, exist_ok=True)
    surfaces = render_meta_mask_views(temp_path, style=style)

    # Brain views
    grid = [["left_lateral", "left_medial", "right_medial", "right_lateral",
             "inferior", "subcortical"]]

    slope_w, slope_h = 7.8, 6.0
    gap_x, gap_y = 0.06, 0.1
    vgap = 0.2            # white space between the x axis label and the brain row
    brain_shift = -0.05   # nudge the brain row left to align it under the slope axes

    # The ventral cortical and subcortical panels render large, so shrink them
    shrink = {"inferior": 0.65, "subcortical": 0.65}

    # Sets the per image size so each brain row gap is the same
    grid_scale = 1.12
    grid_w = grid_scale * slope_w
    ncol = len(grid[0])
    w_cell = (grid_w - gap_x * (ncol - 1)) / ncol

    def cell_dims(name):
        a = surfaces[name]
        f = shrink.get(name, 1.0)
        return w_cell * f, w_cell * a.shape[0] / a.shape[1] * f

    row_h = [max(cell_dims(name)[1] for name in row) for row in grid]
    grid_h = sum(row_h) + gap_y * (len(grid) - 1)

    fig_w = slope_w
    fig_h = slope_h + vgap + grid_h

    fig = plt.figure(figsize=(fig_w, fig_h))

    # Slope panel on top with its colourbar in the right margin
    norm = Normalize(vmin=df["H"].min(), vmax=df["H"].max())
    ax_y = (grid_h + vgap + 0.55) / fig_h
    ax_h = (slope_h - 0.95) / fig_h
    ax = fig.add_axes([0.85 / fig_w, ax_y, (slope_w - 1.85) / fig_w, ax_h])
    cax = fig.add_axes([(slope_w - 0.92) / fig_w, ax_y, 0.13 / fig_w, ax_h])
    panel(ax, df, lines, norm, beta, p)
    colourbar(fig, cax, norm)

    # Brain row below packed at each image's own width so every gap is the same
    y_top = grid_h
    for r, row in enumerate(grid):
        y_top -= row_h[r]
        row_w = sum(cell_dims(name)[0] for name in row) + gap_x * (len(row) - 1)
        x = (fig_w - row_w) / 2 + brain_shift
        for name in row:
            w, h = cell_dims(name)
            y = y_top + (row_h[r] - h) / 2
            ax_img = fig.add_axes([x / fig_w, y / fig_h, w / fig_w, h / fig_h])
            ax_img.imshow(surfaces[name])
            ax_img.axis("off")
            x += w + gap_x
        y_top -= gap_y

    fig.text(0.03, (grid_h + vgap + slope_h) / fig_h, "A", fontsize=18,
             fontweight="bold", va="top", ha="left")
    fig.text(0.03, (grid_h + 0.22) / fig_h, "B", fontsize=18,
             fontweight="bold", va="top", ha="left")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.rmtree(temp_path)
    print(f"Saved figure -> {out_path}")
    return out_path


def main() -> None:
    """Fits the interaction, builds the H-binned predicted lines and saves the figures."""
    df = load_raw_frame()
    print(f"Complete-case subjects: {len(df)}")
    fit = fit_interaction(df)
    ref = reference_row(df)
    lines = binned_lines(df, fit, ref)
    print(f"Drew {len(lines)} H-bin lines "
          f"(interaction p from fit = {fit.pvalues['baseline_tau:H']:.4g})")

    meta = pd.read_csv(TABLE_CSV).set_index("model")
    beta = float(meta.loc[INTERACTION_MODEL, "beta"])
    p    = float(meta.loc[INTERACTION_MODEL, "p_fdr"])
    make_figure(df, lines, beta, p, FIG_DIR / "tau_h_binned_slopes_meta.png")
    make_brain_figure(df, lines, beta, p, FIG_DIR / "tau_h_binned_slopes_meta_brain.png")


if __name__ == "__main__":
    main()

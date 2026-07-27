#!/usr/bin/env python3
"""Johnson-Neyman plots for the H x baseline-tau interaction on annual tau change.

For each ROI, the interaction model tau_change ~ baseline_tau * H + covariates is 
fit once. From that covariate-adjusted model, the slope of tau change on baseline tau 
is evaluated across the observed range of H.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.colors import ListedColormap
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hurst_tau_interaction_brain as HB   
import yabplot as yab
from plot_hurst_brain import _trim_whitespace, _crop_colorbar

OUTPUT_DIR = HB.OUTPUT_DIR
TOP_N      = 10                 # top regions per atlas (laid out as 2 grid rows of 5)
NCOL       = 5

LINE = "#1d3557"                # slope line
BAND = "#dfe3e8"                # non-significant CI band
CUT  = "#e76f51"                # JN cutpoint verticals
ZERO = "#8d99ae"                # zero-slope reference
SIG  = {"dk": "#2a9d8f"}   # significant CI band color

# Meta temporal ROIs as yabplot regions
META_CORTICAL = [f"{h}_{r}" for h in ("L", "R")
                 for r in ("entorhinal", "parahippocampal", "inferiortemporal",
                           "middletemporal", "fusiform")]
META_SUBCORTICAL = ["Left-Amygdala", "Right-Amygdala"]

def high_baseline_tau(base: pd.DataFrame) -> pd.DataFrame:
    """Keeps the top half of subjects by mean cortical baseline tau (DK median split).

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).

    Returns:
        pd.DataFrame: The rows whose mean DK cortical baseline tau exceeds the cohort median.
    """
    tau_cols = [f"suvr_dk_{i}" for i in range(1, 69)]   # 68 cortical DK, excludes appended amygdala 69/70
    mean_tau = base[tau_cols].mean(axis=1)
    return base[mean_tau > mean_tau.median()]


def ranked_results(base: pd.DataFrame, atlas: str, top_n: int) -> pd.DataFrame:
    """Fits the interaction for every ROI, FDR-corrects, and returns the top-N by p.

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).
        atlas (str): Atlas identifier ("dk" or "s400").
        top_n (int): Number of smallest-raw-p ROIs to keep.

    Returns:
        pd.DataFrame: A results frame (roi, beta, p_raw, p_fdr, ...) for the top_n ROIs by raw p.
    """
    res = pd.DataFrame([HB.fit_interaction(base, roi, atlas)
                        for roi in HB.resolve_rois(atlas)])
    res["p_fdr"] = multipletests(res["p_raw"], method=HB.FDR_METHOD)[1]
    return res.sort_values("p_raw").head(top_n)


def jn_slope_curve(work: pd.DataFrame, n: int = 250) -> dict:
    """Builds the covariate-adjusted JN slope curve from a prepared work frame.

    Args:
        work (pd.DataFrame): A frame with columns y, H, baseline_tau and the model covariates.
        n (int): Number of H grid points at which to evaluate the slope.

    Returns:
        dict: The H grid, the slope and its 95% CI, the interaction
            p-value, and the Johnson-Neyman cutpoints where the CI crosses zero.
    """
    # Fit the interaction with all covariates in one model
    covariates = HB.CONTINUOUS + [f"C({c})" for c in HB.CATEGORICAL]
    fit = smf.ols("y ~ baseline_tau * H + " + " + ".join(covariates), data=work).fit()

    b1, b3 = fit.params["baseline_tau"], fit.params["baseline_tau:H"]
    cov = fit.cov_params()
    v11 = cov.loc["baseline_tau", "baseline_tau"]
    v33 = cov.loc["baseline_tau:H", "baseline_tau:H"]
    v13 = cov.loc["baseline_tau", "baseline_tau:H"]
    tcrit = stats.t.ppf(0.975, fit.df_resid)

    grid = np.linspace(work["H"].min(), work["H"].max(), n)
    slope = b1 + b3 * grid
    se = np.sqrt(v11 + 2 * grid * v13 + grid ** 2 * v33)
    lo, hi = slope - tcrit * se, slope + tcrit * se

    # JN cutpoints: solve slope(H)^2 = tcrit^2 * Var(slope(H)) for H
    # (see Bauer & Curran 2005 for details)
    A = b3 ** 2 - tcrit ** 2 * v33
    B = 2 * b1 * b3 - 2 * tcrit ** 2 * v13
    C = b1 ** 2 - tcrit ** 2 * v11
    disc = B ** 2 - 4 * A * C
    roots = sorted([(-B - np.sqrt(disc)) / (2 * A), (-B + np.sqrt(disc)) / (2 * A)]) \
        if disc >= 0 and A != 0 else []
    return dict(grid=grid, slope=slope, lo=lo, hi=hi, roots=roots,
                p_int=fit.pvalues["baseline_tau:H"])


def jn_curve(base: pd.DataFrame, roi: dict, atlas: str, n: int = 250) -> dict:
    """Builds the covariate-adjusted JN slope curve for one ROI.

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).
        roi (dict): An ROI entry from HB.resolve_rois.
        atlas (str): Atlas identifier ("dk" or "s400").
        n (int): Number of H grid points at which to evaluate the slope.

    Returns:
        dict: The H grid, the slope and its 95% CI, and the
            Johnson-Neyman cutpoints where the slope's CI crosses zero.
    """
    src = {"y":            f"suvr_change_{atlas}_{roi['outcome_index']}",
           "H":            f"hurst_{atlas}_{roi['predictor_index']}",
           "baseline_tau": f"suvr_{atlas}_{roi['outcome_index']}"}
    work = base[list(src.values()) + HB.CONTINUOUS + HB.CATEGORICAL].dropna().copy()
    work = work.rename(columns={v: k for k, v in src.items()})
    return jn_slope_curve(work, n)


def meta_curve(base: pd.DataFrame) -> tuple:
    """Builds the JN slope curve for the meta temporal ROI.

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).

    Returns:
        tuple: The JN curve dict from jn_slope_curve and the number of
            complete-case subjects it was fit on.
    """
    src = {"y":            "suvr_change_meta_temporal",
           "H":            "hurst_meta_temporal",
           "baseline_tau": "suvr_meta_temporal"}
    work = base[list(src.values()) + HB.CONTINUOUS + HB.CATEGORICAL].dropna().copy()
    work = work.rename(columns={v: k for k, v in src.items()})
    return jn_slope_curve(work), len(work)


def panel(ax, curve: dict, name: str, pval: float, sig_color: str,
          p_label: str = "p_{FDR}") -> None:
    """Draws one JN panel.

    Args:
        ax: The Matplotlib axis to draw on.
        curve (dict): A JN curve dict from jn_curve.
        name (str): The ROI's anatomical name (panel title).
        pval (float): The interaction p-value shown in the panel title.
        sig_color (str): Fill colour for the significant (JN) region of the CI band.
        p_label (str): LaTeX label for the p-value (e.g. "p_{FDR}" or "p").
    """
    sig = (curve["lo"] > 0) | (curve["hi"] < 0)
    ax.fill_between(curve["grid"], curve["lo"], curve["hi"], color=BAND, lw=0)
    ax.fill_between(curve["grid"], curve["lo"], curve["hi"], where=sig,
                    color=sig_color, alpha=0.55, lw=0)
    ax.plot(curve["grid"], curve["slope"], color=LINE, lw=1.8)
    ax.axhline(0, color=ZERO, lw=0.9, ls="--")
    for root in curve["roots"]:
        if curve["grid"].min() <= root <= curve["grid"].max():
            ax.axvline(root, color=CUT, lw=1.1, ls=":")
    ax.set_title(f"{name}\n" + rf"${p_label}$={pval:.2g}", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def make_figure(base: pd.DataFrame, out: Path, label: str) -> Path:
    """Builds the 4x5 top-10 JN grid (DK over Schaefer) for the given sample.

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject) for this sample.
        out (Path): Destination PNG path.
        label (str): A short label for the sample (printed with its n).

    Returns:
        Path: The path to the saved figure.
    """
    print(f"{label}: n={len(base)}")
    rows_per_atlas = TOP_N // NCOL           # 10 regions -> 2 grid rows per atlas
    nrow = len(HB.ATLASES) * rows_per_atlas
    fig, axes = plt.subplots(nrow, NCOL, figsize=(NCOL * 2.7, nrow * 2.7), squeeze=False)
    letters = iter("abcdefghijklmnopqrstuvwxyz")

    for ai, atlas in enumerate(HB.ATLASES):
        by_name = {roi["name"]: roi for roi in HB.resolve_rois(atlas)}
        top = ranked_results(base, atlas, TOP_N)
        for i, r in enumerate(top.itertuples()):
            grid_row = ai * rows_per_atlas + i // NCOL
            ax = axes[grid_row][i % NCOL]
            panel(ax, jn_curve(base, by_name[r.roi], atlas), r.roi, r.p_fdr, SIG[atlas])
            ax.text(-0.08, 1.12, next(letters), transform=ax.transAxes,
                    fontsize=13, fontweight="bold", va="top", ha="right")
            if i % NCOL == 0:
                lbl = "covariate-adjusted slope\nof baseline tau"
                ax.set_ylabel(f"{HB.ATLAS_TITLE[atlas]}\n{lbl}" if i == 0 else lbl, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("H (Hurst exponent)", fontsize=8)

    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def render_meta_mask_views(temp_path: Path, fill_color: str = SIG["dk"],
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


def make_meta_brain_jn_figure(base: pd.DataFrame, out: Path,
                              style: str = "matte") -> Path:
    """Builds the meta ROI JN figure. The top panel is the H x baseline tau JN plot. 
    The lower is the meta temporal ROI surface.

    Args:
        base (pd.DataFrame): Baseline row data frame (one row per subject).
        out (Path): Destination PNG path.
        style (str): yabplot rendering style.

    Returns:
        Path: The path to the saved figure.
    """
    curve, n = meta_curve(base)
    print(f"Meta temporal ROI brain + JN: n={n}")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out.parent / "temp_meta_brain"
    temp_path.mkdir(parents=True, exist_ok=True)
    panels = render_meta_mask_views(temp_path, style=style)

    # 2x3 brain grid: outer lateral views on top, inner medial views below,
    # the ventral cortical and subcortical views filling the third column
    grid = [["left_lateral", "right_lateral", "inferior"],
            ["left_medial", "right_medial", "subcortical"]]

    jn_w, jn_h = 4.2, 3.6
    gap_x, gap_y = 0.1, 0.1
    vgap = -0.05
    brain_shift = 0.2   # nudge the brain grid right to align it under the JN axes

    # The ventral cortical and subcortical panels render large, so shrink them
    shrink = {"inferior": 0.65, "subcortical": 0.65}

    # Scale the whole grid down relative to the JN panel and centre it
    grid_scale = 0.9
    grid_w = grid_scale * jn_w
    ncol = len(grid[0])
    w_cell = (grid_w - gap_x * (ncol - 1)) / ncol

    def cell_dims(name):
        a = panels[name]
        f = shrink.get(name, 1.0)
        return w_cell * f, w_cell * a.shape[0] / a.shape[1] * f

    row_h = [max(cell_dims(name)[1] for name in row) for row in grid]
    grid_h = sum(row_h) + gap_y * (len(grid) - 1)

    fig_w = jn_w
    fig_h = jn_h + vgap + grid_h

    fig = plt.figure(figsize=(fig_w, fig_h))

    # JN panel on top
    ax_jn = fig.add_axes([0.85 / fig_w, (grid_h + vgap + 0.55) / fig_h,
                          (jn_w - 1.05) / fig_w, (jn_h - 0.95) / fig_h])
    panel(ax_jn, curve, "Meta temporal ROI", curve["p_int"], SIG["dk"], p_label="p")
    ax_jn.set_ylabel("covariate-adjusted slope\nof baseline tau", fontsize=8)
    ax_jn.set_xlabel("Hurst exponent", fontsize=8)

    # Brain grid below, nudged right, each image centered within its cell
    x_margin = (fig_w - grid_w) / 2 + brain_shift
    y_top = grid_h
    for r, row in enumerate(grid):
        y_top -= row_h[r]
        for c, name in enumerate(row):
            a = panels[name]
            w, h = cell_dims(name)
            x = x_margin + c * (w_cell + gap_x) + (w_cell - w) / 2
            y = y_top + (row_h[r] - h) / 2
            ax = fig.add_axes([x / fig_w, y / fig_h, w / fig_w, h / fig_h])
            ax.imshow(a)
            ax.axis("off")
        y_top -= gap_y

    fig.text(0.06, (grid_h + vgap + jn_h) / fig_h, "a", fontsize=15,
             fontweight="bold", va="top", ha="left")
    fig.text(0.06, grid_h / fig_h, "b", fontsize=15,
             fontweight="bold", va="top", ha="left")

    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.rmtree(temp_path)
    print(f"Saved {out}")
    return out


def make_meta_figure(base: pd.DataFrame, out: Path) -> Path:
    """Builds the single-panel JN figure for the meta temporal ROI.

    Args:
        base (pd.DataFrame): Baseline-row data frame (one row per subject).
        out (Path): Destination PNG path.

    Returns:
        Path: The path to the saved figure.
    """
    curve, n = meta_curve(base)
    print(f"Meta temporal ROI: n={n}")

    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    panel(ax, curve, "Meta temporal ROI", curve["p_int"], SIG["dk"], p_label="p")
    ax.set_ylabel("covariate-adjusted slope\nof baseline tau", fontsize=8)
    ax.set_xlabel("Hurst exponent", fontsize=8)

    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def main() -> None:
    """Builds the whole-cohort, high baseline-tau, and meta temporal ROI JN figures."""
    base = HB.load_base()
    make_figure(base, OUTPUT_DIR / "hurst_baseline_tau_interaction_jn_wholecohort.png",
                "Whole cohort")
    make_figure(high_baseline_tau(base), OUTPUT_DIR / "hurst_baseline_tau_interaction_jn_hightau.png",
                "High baseline-tau subgroup")
    make_meta_figure(base, OUTPUT_DIR / "hurst_baseline_tau_interaction_jn_meta_temporal.png")
    make_meta_brain_jn_figure(base, OUTPUT_DIR / "meta_temporal_roi_brain_jn.png")


if __name__ == "__main__":
    main()

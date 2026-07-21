#!/usr/bin/env python3
"""Johnson-Neyman plots for the H x baseline-tau interaction on annual tau change.

For each ROI, the interaction model tau_change ~ baseline_tau * H + covariates is 
fit once. From that covariate-adjusted model, the slope of tau change on baseline tau 
is evaluated across the observed range of H.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hurst_tau_interaction_brain as HB

OUTPUT_DIR = HB.OUTPUT_DIR
TOP_N      = 10                 # top regions per atlas (laid out as 2 grid rows of 5)
NCOL       = 5

LINE = "#1d3557"                # slope line
BAND = "#dfe3e8"                # non-significant CI band
CUT  = "#e76f51"                # JN cutpoint verticals
ZERO = "#8d99ae"                # zero-slope reference
SIG  = {"dk": "#2a9d8f", "s400": "#7b6aa0"}   # significant CI band, one color per atlas

def high_baseline_tau(base: pd.DataFrame) -> pd.DataFrame:
    """Keeps the top half of subjects by mean cortical baseline tau (DK median split).

    Args:
        base: Baseline-row data frame (one row per subject).

    Returns:
        The rows whose mean DK cortical baseline tau exceeds the cohort median.
    """
    tau_cols = [c for c in base.columns if c.startswith("suvr_dk_")]
    mean_tau = base[tau_cols].mean(axis=1)
    return base[mean_tau > mean_tau.median()]


def ranked_results(base: pd.DataFrame, atlas: str, top_n: int) -> pd.DataFrame:
    """Fits the interaction for every ROI, FDR-corrects, and returns the top-N by p.

    Args:
        base: Baseline-row data frame (one row per subject).
        atlas: Atlas identifier ("dk" or "s400").
        top_n: Number of smallest-raw-p ROIs to keep.

    Returns:
        A results frame (roi, beta, p_raw, p_fdr, ...) for the top_n ROIs by raw p.
    """
    res = pd.DataFrame([HB.fit_interaction(base, roi, atlas)
                        for roi in HB.resolve_rois(atlas)])
    res["p_fdr"] = multipletests(res["p_raw"], method=HB.FDR_METHOD)[1]
    return res.sort_values("p_raw").head(top_n)


def jn_slope_curve(work: pd.DataFrame, n: int = 250) -> dict:
    """Builds the covariate-adjusted JN slope curve from a prepared work frame.

    Args:
        work: A frame with columns y, H, baseline_tau and the model covariates.
        n: Number of H grid points at which to evaluate the slope.

    Returns:
        A dict with the H grid, the slope and its 95% CI, the interaction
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
        base: Baseline-row data frame (one row per subject).
        roi: An ROI entry from HB.resolve_rois.
        atlas: Atlas identifier ("dk" or "s400").
        n: Number of H grid points at which to evaluate the slope.

    Returns:
        A dict with the H grid, the slope and its 95% CI, and the
        Johnson-Neyman cutpoints where the slope's CI crosses zero.
    """
    src = {"y":            f"suvr_change_{atlas}_{roi['outcome_index']}",
           "H":            f"hurst_{atlas}_{roi['predictor_index']}",
           "baseline_tau": f"suvr_{atlas}_{roi['outcome_index']}"}
    work = base[list(src.values()) + HB.CONTINUOUS + HB.CATEGORICAL].dropna().copy()
    work = work.rename(columns={v: k for k, v in src.items()})
    return jn_slope_curve(work, n)


def panel(ax, curve: dict, name: str, pval: float, sig_color: str,
          p_label: str = "p_{FDR}") -> None:
    """Draws one JN panel.

    Args:
        ax: The Matplotlib axis to draw on.
        curve: A JN curve dict from jn_curve.
        name: The ROI's anatomical name (panel title).
        pval: The interaction p-value shown in the panel title.
        sig_color: Fill colour for the significant (JN) region of the CI band.
        p_label: LaTeX label for the p-value (e.g. "p_{FDR}" or "p").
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
        base: Baseline-row data frame (one row per subject) for this sample.
        out: Destination PNG path.
        label: A short label for the sample (printed with its n).

    Returns:
        The path to the saved figure.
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


def make_meta_figure(base: pd.DataFrame, out: Path) -> Path:
    """Builds the single-panel JN figure for the meta temporal ROI.

    Args:
        base: Baseline-row data frame (one row per subject).
        out: Destination PNG path.

    Returns:
        The path to the saved figure.
    """
    src = {"y":            "suvr_change_meta_temporal",
           "H":            "hurst_meta_temporal",
           "baseline_tau": "suvr_meta_temporal"}
    work = base[list(src.values()) + HB.CONTINUOUS + HB.CATEGORICAL].dropna().copy()
    work = work.rename(columns={v: k for k, v in src.items()})
    print(f"Meta temporal ROI: n={len(work)}")

    curve = jn_slope_curve(work)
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


if __name__ == "__main__":
    main()

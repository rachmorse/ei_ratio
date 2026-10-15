#!/usr/bin/env python3
"""Simple slopes view of the H x pathology interactions on annual tau change.

One panel per interaction reported in the moderation table: baseline tau x H and baseline
amyloid x H on tau change in the meta temporal ROI, and baseline tau x H and baseline amyloid x H
in the meta temporal ROI excluding the middle temporal gyrus on tau change in the bilateral
middle temporal gyrus.

Each adjusted model suvr_change ~ predictor * H + covariates is fit once, then drawn at
three levels of H: the mean and +/- 1 SD.

Everything is in raw SUVR units, not residuals, and covariates are adjusted for by holding
them at a reference (means / modes).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
import fit_all_models as HB

FIG_DIR   = REPO_ROOT / "figures"
TABLE_CSV = REPO_ROOT / "tables/meta_temporal_models.csv"
MTG_CSV   = REPO_ROOT / "tables/mtg_models.csv"

CMAP   = plt.colormaps["coolwarm"]        # H colomap
LINE_W = 3.5                              # line width
N_PRED = 40                               # points per predicted line
WEDGE_ALPHA = 0.15                        # slope confidence wedge opacity for per SD CIs
BOX_BLUE  = CMAP(0.40)                    # annotation box fill, from the colormap
Y_PAD     = 0.06                          # share of the shared y-range left as padding
LABEL_FS, TICK_FS, BOX_FS = 14, 12, 9.5   # axis label, tick, and stats box type sizes
PANEL_W, PANEL_H = 7.6, 5.5               # one panel and its colourbar, in inches
N_COLS = 2                                # panels per row

# H levels each panel is drawn at, lowest first
H_LEVELS = [("$-$1 SD", -1.0), ("Mean", 0.0), ("$+$1 SD", 1.0)]

# One panel per interaction
PANEL_SPECS = [
    dict(predictor="baseline_tau", term="Meta temporal H $\\times$ meta temporal baseline tau",
         xlabel="Meta temporal baseline tau (SUVR)", table=TABLE_CSV, mtg=False,
         model="Tau change ~ baseline tau × H"),
    dict(predictor="amyloid_centiloids", term="Meta temporal H $\\times$ baseline amyloid",
         xlabel="Baseline amyloid (Centiloids)", table=TABLE_CSV, mtg=False,
         model="Tau change ~ baseline amyloid × H"),
    dict(predictor="baseline_tau",
         term="Meta temporal H $\\times$ meta temporal baseline tau",
         xlabel="Meta temporal baseline tau (SUVR)", table=MTG_CSV, mtg=True,
         model="Middle temporal tau change ~ baseline tau × H",
         ylabel="Middle temporal annual tau change (SUVR/yr)"),
    dict(predictor="amyloid_centiloids", term="Meta temporal H $\\times$ baseline amyloid",
         xlabel="Baseline amyloid (Centiloids)", table=MTG_CSV, mtg=True,
         model="Middle temporal tau change ~ baseline amyloid × H",
         ylabel="Middle temporal annual tau change (SUVR/yr)"),
]
PANEL_LETTERS = "ABCD"


def covariates(spec: dict) -> list:
    """Lists the continuous covariates for one panel, matching fit_all_models.

    Amyloid drops out when it is the predictor of interest, and baseline tau is added.

    Args:
        spec (dict): A panel from PANEL_SPECS.

    Returns:
        list: Continuous covariate column names.
    """
    return ([c for c in HB.CONTINUOUS if c != spec["predictor"]]
            + (["baseline_tau"] if spec["predictor"] == "amyloid_centiloids" else [])
            + HB.OUTCOME_COVARS["suvr_change"])


def load_raw_frame(spec: dict) -> pd.DataFrame:
    """Loads one panel's complete-case frame in raw units.

    Args:
        spec (dict): A panel from PANEL_SPECS.

    Returns:
        pd.DataFrame: A baseline frame with suvr_change, predictor, H and the interaction
            covariates, one row per subject, no missing values.
    """
    base = HB.mtg_base() if spec["mtg"] else HB.load_base()
    base = base.rename(columns=HB.META_RENAME).rename(columns={spec["predictor"]: "predictor"})
    keep = ["suvr_change", "predictor", "H"] + covariates(spec) + HB.CATEGORICAL
    return base[keep].dropna().reset_index(drop=True)


def fit_interaction(df: pd.DataFrame, spec: dict):
    """Fits the adjusted H x predictor interaction on annual tau change.

    Args:
        df (pd.DataFrame): The complete-case frame for this panel.
        spec (dict): A panel from PANEL_SPECS.

    Returns:
        The fitted statsmodels OLS result (raw units).
    """
    covars = covariates(spec) + [f"C({c})" for c in HB.CATEGORICAL]
    formula = "suvr_change ~ predictor * H + " + " + ".join(covars)
    print(f"Fitting interaction model: {formula}")
    return smf.ols(formula, data=df).fit()


def reference_row(df: pd.DataFrame, spec: dict) -> dict:
    """Builds the covariate reference at which the predicted lines are drawn.

    Continuous covariates are held at their mean and categorical covariates at their
    most common level, so the covariate contribution is a constant intercept shift.

    Args:
        df (pd.DataFrame): The complete-case frame for this panel.
        spec (dict): A panel from PANEL_SPECS.

    Returns:
        dict: Covariate name to the held-fixed reference value.
    """
    ref = {c: df[c].mean() for c in covariates(spec)}
    ref.update({c: df[c].mode().iloc[0] for c in HB.CATEGORICAL})
    return ref


def _predict(fit, x: np.ndarray, h: float, ref: dict) -> np.ndarray:
    """Predicts tau change over a predictor grid at fixed H and covariates.

    Args:
        fit: The fitted interaction model.
        x (np.ndarray): Predictor values to predict at.
        h (float): The level of H to predict at.
        ref (dict): The covariate reference from reference_row.

    Returns:
        np.ndarray: The predicted tau change at each predictor value.
    """
    return fit.predict(pd.DataFrame({"predictor": x, "H": h, **ref})).to_numpy()


def simple_slope(fit, h: float) -> tuple:
    """Tests the predictor's slope at one level of H, as a contrast on the interaction fit.

    Args:
        fit: The fitted interaction model.
        h (float): The level of H to evaluate the slope at.

    Returns:
        tuple: (slope, CI lower, CI upper, p-value) in raw units.
    """
    contrast = pd.Series(0.0, index=fit.params.index)
    contrast["predictor"]      = 1.0
    contrast["predictor:H"]    = h
    test = fit.t_test(contrast.to_numpy())
    ci_lo, ci_hi = np.squeeze(test.conf_int())
    return (float(np.squeeze(test.effect)), float(ci_lo), float(ci_hi),
            float(np.squeeze(test.pvalue)))


def sd_lines(df: pd.DataFrame, fit, ref: dict) -> list:
    """Builds one predicted predictor -> suvr_change line per H level in H_LEVELS.

    Args:
        df (pd.DataFrame): The complete-case frame for this panel.
        fit: The fitted interaction model.
        ref (dict): The covariate reference from reference_row.

    Returns:
        list: Dicts holding each level's label, H, predictor grid and prediction, the point
            on that line at the mean predictor value its slope wedge pivots on, and its
            slope with CI and p-value.
    """
    h_mean, h_sd = df["H"].mean(), df["H"].std(ddof=0)
    x = np.linspace(df["predictor"].min(), df["predictor"].max(), N_PRED)
    x_mid = df["predictor"].mean()
    lines = []
    for label, n_sd in H_LEVELS:
        h = h_mean + n_sd * h_sd
        slope, lo, hi, p = simple_slope(fit, h)
        lines.append(dict(label=label, h=h, x=x, y=_predict(fit, x, h, ref), x_mid=x_mid,
                          y_mid=float(_predict(fit, np.array([x_mid]), h, ref)[0]),
                          slope=slope, lo=lo, hi=hi, p=p))
    return lines


def build_panel(spec: dict) -> dict:
    """Fits one panel's interaction and builds everything needed to draw it.

    Args:
        spec (dict): A panel from PANEL_SPECS.

    Returns:
        dict: The spec, its complete-case frame, predicted lines, and the reported
            interaction effect, FDR-corrected where the table has a corrected p-value.
    """
    df = load_raw_frame(spec)
    print(f"\n{spec['model']}\nComplete-case subjects: {len(df)}")
    fit = fit_interaction(df, spec)
    lines = sd_lines(df, fit, reference_row(df, spec))
    print(f"Interaction p from fit = {fit.pvalues['predictor:H']:.4g}")
    for ln in lines:
        print(f"  H = {ln['h']:.3f}: slope = {ln['slope']:+.4f} "
              f"[{ln['lo']:+.4f}, {ln['hi']:+.4f}], p = {ln['p']:.3g}")

    row = pd.read_csv(spec["table"]).set_index("model").loc[spec["model"]]
    is_fdr = pd.notna(row["p_fdr"])
    return {"spec": spec, "df": df, "lines": lines, "beta": float(row["beta"]),
            "p": float(row["p_fdr"] if is_fdr else row["p_raw"]), "is_fdr": is_fdr}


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


def std_scale(pan: dict) -> float:
    """Converts a raw slope into a standardized beta:

        multiply by SD(predictor)/SD(outcome)

    Args:
        pan (dict): A panel from build_panel.

    Returns:
        float: SD(predictor) / SD(outcome).
    """
    return (float(pan["df"]["predictor"].std(ddof=0))
            / float(pan["df"]["suvr_change"].std(ddof=0)))


def shared_ylim(panels: list) -> tuple:
    """Finds y-limits covering every panel's lines and slope wedges.

    Args:
        panels (list): Panels from build_panel.

    Returns:
        tuple: (lower, upper) y-limits.
    """
    bounds = []
    for pan in panels:
        for ln in pan["lines"]:
            dx = ln["x"] - ln["x_mid"]
            bounds += [ln["y"], ln["y_mid"] + ln["lo"] * dx, ln["y_mid"] + ln["hi"] * dx]
    lo = min(b.min() for b in bounds)
    hi = max(b.max() for b in bounds)
    pad = (hi - lo) * Y_PAD
    return lo - pad, hi + pad


def panel(ax: plt.Axes, pan: dict, norm: Normalize) -> None:
    """Draws one simple-slope panel for the figure.

    Args:
        ax (plt.Axes): The Matplotlib axis to draw on.
        pan (dict): A panel from build_panel.
        norm (Normalize): The H to colour normalisation, shared with the key.
    """
    ax.set_axisbelow(True)
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.axhline(0, color="0.6", linewidth=0.9, zorder=1)

    for ln in pan["lines"]:
        color = CMAP(norm(ln["h"]))
        # Slope CI as a wedge pivoting on the line at the mean predictor value
        dx = ln["x"] - ln["x_mid"]
        ax.fill_between(ln["x"], ln["y_mid"] + ln["lo"] * dx, ln["y_mid"] + ln["hi"] * dx,
                        color=color, alpha=WEDGE_ALPHA, linewidth=0, zorder=2)
        ax.plot(ln["x"], ln["y"], color=color, lw=LINE_W, alpha=0.95,
                solid_capstyle="round", zorder=3)

    ax.set_xlabel(pan["spec"]["xlabel"], fontsize=LABEL_FS)
    ax.set_ylabel(pan["spec"].get("ylabel", "Meta temporal annual tau change (SUVR/yr)"),
                  fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)

    # The interaction and then its simple slope at each level the panel is drawn at
    sd = std_scale(pan)
    rows = [pan["spec"]["term"]]
    for ln in pan["lines"]:
        rows.append(rf"{ln['label']}: $\beta_{{std}} = {ln['slope'] * sd:+.2f}$ "
                    rf"[${ln['lo'] * sd:+.2f}$, ${ln['hi'] * sd:+.2f}$]; "
                    rf"$p = {_format_p(ln['p'])}$")
    ax.text(0.04, 0.96, "\n".join(rows), transform=ax.transAxes, va="top", ha="left",
            fontsize=BOX_FS, linespacing=1.6,
            bbox=dict(boxstyle="round", facecolor=BOX_BLUE, edgecolor="none"))


def colourbar(fig: plt.Figure, cax: plt.Axes, norm: Normalize, pan: dict) -> None:
    """Draws the H colourbar that the panel's line colours are read from.

    Args:
        fig (plt.Figure): The figure the colourbar belongs to.
        cax (plt.Axes): The Matplotlib axis to draw the colourbar in.
        norm (Normalize): The H to colour normalisation used by the panel.
        pan (dict): A panel from build_panel, naming the region H is taken from.
    """
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(pan["spec"].get("cbar", "Meta temporal Hurst exponent"),
                   fontsize=LABEL_FS)
    cbar.ax.tick_params(labelsize=TICK_FS)


def h_norm(pan: dict) -> Normalize:
    """Builds the H to colour normalisation over one panel's sample.

    Args:
        pan (dict): A panel from build_panel.

    Returns:
        Normalize: Spanning the H values observed in that panel.
    """
    return Normalize(vmin=pan["df"]["H"].min(), vmax=pan["df"]["H"].max())


def make_figure(panels: list, out_path: Path) -> Path:
    """Draws the simple-slope panels in a grid of N_COLS per row, each with its own H colourbar.

    Args:
        panels (list): Panels from build_panel, drawn left to right then top to bottom.
        out_path (Path): Destination PNG path.

    Returns:
        Path: The path to the saved figure.
    """
    n_rows = int(np.ceil(len(panels) / N_COLS))
    fig = plt.figure(figsize=(PANEL_W * N_COLS, PANEL_H * n_rows))
    # Each panel is a wide axis, a thin colourbar, then a spacer before the next panel
    ratios = ([30, 1, 9.5] * N_COLS)[:-1]
    gs = fig.add_gridspec(n_rows, len(ratios), width_ratios=ratios, wspace=0.06, hspace=0.3)
    ylim = shared_ylim(panels)
    for i, (letter, pan) in enumerate(zip(PANEL_LETTERS, panels)):
        row, col = divmod(i, N_COLS)
        norm = h_norm(pan)
        ax = fig.add_subplot(gs[row, 3 * col])
        panel(ax, pan, norm)
        ax.set_ylim(*ylim)
        colourbar(fig, fig.add_subplot(gs[row, 3 * col + 1]), norm, pan)
        ax.text(-0.27, 1.08, letter, transform=ax.transAxes, fontsize=18,
                fontweight="bold", va="top", ha="left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")
    return out_path


def main() -> None:
    """Fits each interaction, builds the mean and +/- 1 SD lines and saves the figure."""
    panels = [build_panel(spec) for spec in PANEL_SPECS]
    make_figure(panels, FIG_DIR / "tau_h_binned_slopes_meta.png")


if __name__ == "__main__":
    main()

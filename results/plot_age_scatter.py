"""Scatterplots of the meta temporal Hurst exponent, meta temporal tau, and PFC tau against age.

The models are the AGE_SPECS fits from fit_all_models.py. Points are in raw units,
and the fitted line controls for covariates. The two tau panels share one y-axis.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.regression.mixed_linear_model import MixedLMResultsWrapper

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_all_models import AGE_SPECS, age_frames, fit_age
from plot_utils import POINT_COLOR, REG_COLOR, draw_points, finish_panel, format_p, new_panel, save_panel_figure

FIG_DIR = REPO_ROOT / "figures"
FIG_FILE = FIG_DIR / "age_scatter.png"
TABLE_CSV = REPO_ROOT / "tables/age_models.csv"

AXIS_LABELS = {
    "hurst_meta_temporal_hemi": "Meta temporal Hurst exponent",
    "suvr_meta_temporal": "Meta temporal tau (SUVR)",
    "suvr_pfc": "Prefrontal tau (SUVR)",
    "age": "Age",
}

# Points on the fitted line and its confidence band
GRID_N = 200

# The tau panels share one y-axis to show the scale of tau in each region
SHARED_Y = ["suvr_meta_temporal", "suvr_pfc"]
Y_PAD = 0.03  # share of the shared y-range left as padding


def age_term(fit: RegressionResultsWrapper | MixedLMResultsWrapper, age_col: str, longitudinal: bool) -> tuple:
    """Returns the age coefficient and its p-value.

    Args:
        fit: A fitted statsmodels result from fit_age.
        age_col: The age column.
        longitudinal: True for an LME, whose fixed effects are held separately.

    Returns:
        The coefficient and p-value.
    """
    params = fit.fe_params if longitudinal else fit.params
    return float(params[age_col]), float(fit.pvalues[age_col])


def age_curve(
    fit: RegressionResultsWrapper | MixedLMResultsWrapper, df: pd.DataFrame, age_col: str, longitudinal: bool
) -> pd.DataFrame:
    """Builds the fitted line and its 95% band across the observed age range.

    Each point on the line and band is the average prediction over every participant at that
    age. The line reflects the sample's covariate mix rather than one reference participant.

    value = intercept + β_age·50 + β_edu·mean(edu) + β_M·P(male) + β_CN·P(CN) + β_MCI·P(MCI) + β_BACS·P(BACS)
    where P is the proportion of the sample in that category for the example age 50.
    The Hurst model carries an extra β_fd·mean(mean_fd) term.

    Args:
        fit: A fitted statsmodels result from fit_age.
        df: The frame the model was fit on.
        age_col: The age column.
        longitudinal: True for an LME.

    Returns:
        Columns age, fit, lo, and hi.
    """
    params = np.asarray(fit.fe_params if longitudinal else fit.params)
    cov = np.asarray(fit.cov_params())[: len(params), : len(params)]
    design_info = fit.model.data.design_info

    rows = []
    for age in np.linspace(df[age_col].min(), df[age_col].max(), GRID_N):
        x = np.asarray(
            patsy.build_design_matrices([design_info], df.assign(**{age_col: age}), return_type="dataframe")[0]
        ).mean(axis=0)
        value = float(x @ params)
        se = float(np.sqrt(x @ cov @ x))
        rows.append({"age": age, "fit": value, "lo": value - 1.96 * se, "hi": value + 1.96 * se})
    return pd.DataFrame(rows)


def age_panel(
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    curve: pd.DataFrame,
    xlabel: str,
    ylabel: str,
    n: int,
    raw_beta: float,
    beta: float,
    p: float,
    subject: np.ndarray | None = None,
    ylim: tuple[float, float] | None = None,
) -> np.ndarray:
    """Renders one age panel with one marker shape per diagnosis.

    Args:
        x: Age values.
        y: Outcome values.
        dx: Per-point diagnosis labels (CN, MCI, AD).
        curve: The fitted line and band from age_curve.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        n: Number of subjects plotted (shown in the stats box).
        raw_beta: Age coefficient in raw units, the slope of the drawn line.
        beta: Standardized age coefficient from the age model table.
        p: FDR-corrected p-value from the same table row.
        subject: Per-point subject ids, which join each subject's visits.
        ylim: Optional (lower, upper) y-limits shared across panels.

    Returns:
        An HxWx4 RGBA float image array of the rendered panel.
    """
    grid = new_panel(x, y)

    if subject is not None:
        for sid in pd.unique(subject):
            visits = subject == sid
            if visits.sum() > 1:
                order = np.argsort(x[visits])
                grid.ax_joint.plot(
                    x[visits][order], y[visits][order], color=POINT_COLOR, linewidth=0.5, alpha=0.35, zorder=1
                )

    grid.ax_joint.fill_between(
        curve["age"], curve["lo"], curve["hi"], color=REG_COLOR, alpha=0.15, linewidth=0, zorder=3
    )
    grid.ax_joint.plot(curve["age"], curve["fit"], color=REG_COLOR, linewidth=2, zorder=4)
    draw_points(grid.ax_joint, x, y, dx, zorder=2)

    stats = (
        rf"$\beta = {raw_beta:.4f}$; $\beta_{{std}} = {beta:.2f}$"
        "\n"
        rf"$p_{{FDR}} = {format_p(p)}$; $n = {n}$"
    )
    return finish_panel(grid, x, y, xlabel, ylabel, stats, legend_loc="upper right", ylim=ylim)


def main() -> None:
    """Builds the Hurst and tau against age panels and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    age = pd.read_csv(TABLE_CSV).set_index("model")
    frames = age_frames()

    tau = pd.concat([frames[label][outcome] for outcome, _, _, label in AGE_SPECS if outcome in SHARED_Y])
    pad = Y_PAD * (tau.max() - tau.min())
    shared_ylim = (tau.min() - pad, tau.max() + pad)

    panels = []
    for outcome, age_col, longitudinal, label in AGE_SPECS:
        df = frames[label]

        # Raw units set the axes and the fitted line, the table sets the annotated stats
        raw = fit_age(df, outcome, age_col, longitudinal, standardized=False)
        raw_beta, _ = age_term(raw, age_col, longitudinal)
        beta, p = float(age.loc[label, "beta"]), float(age.loc[label, "p_fdr"])
        n = int(age.loc[label, "n"])

        print(
            f"  {label}: n plotted={df['id'].nunique()} (table {n}), {len(df)} scans  table beta={beta:+.3f}  "
            f"p_fdr={p:.4g}  (drawn slope={raw_beta:+.5f} per year)"
        )
        panels.append(
            age_panel(
                df[age_col].to_numpy(),
                df[outcome].to_numpy(),
                df["diagnosis"].to_numpy(),
                age_curve(raw, df, age_col, longitudinal),
                AXIS_LABELS["age"],
                AXIS_LABELS[outcome],
                n,
                raw_beta,
                beta,
                p,
                subject=df["id"].to_numpy() if longitudinal else None,
                ylim=shared_ylim if outcome in SHARED_Y else None,
            )
        )

    save_panel_figure(panels, FIG_FILE)


if __name__ == "__main__":
    main()

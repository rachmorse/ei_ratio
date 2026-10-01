#!/usr/bin/env python3
"""Scatterplots of meta temporal ROI Hurst exponent and tau SUVR against age.

The models are the AGE_SPECS fits from fit_all_models.py. Points are in raw units, 
and the fitted line controls for covariates. 
"""
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_all_models import AGE_SPECS, age_frames, fit_age
from plot_tau_change_scatter import (BOX_COLOR, DX_MARKERS, DX_ORDER, HIST_COLOR,
                                     POINT_COLOR, REG_COLOR, _format_p,
                                     save_panel_figure)

FIG_DIR   = REPO_ROOT / "figures"
TABLE_CSV = REPO_ROOT / "tables/age_models.csv"

AXIS_LABELS = {
    "hurst_meta_temporal_hemi": "Meta temporal Hurst exponent",
    "suvr_meta_temporal":  "Meta temporal tau (SUVR)",
    "age":                 "Age",
}

# Points on the fitted line and its confidence band
GRID_N = 200


def age_term(fit, age_col: str, longitudinal: bool) -> tuple:
    """Returns the age coefficient and its p-value.

    Args:
        fit: A fitted statsmodels result from fit_age.
        age_col (str): The age column.
        longitudinal (bool): True for an LME, whose fixed effects are held separately.

    Returns:
        tuple: The coefficient and p-value.
    """
    params = fit.fe_params if longitudinal else fit.params
    return float(params[age_col]), float(fit.pvalues[age_col])


def age_curve(fit, df: pd.DataFrame, age_col: str, longitudinal: bool) -> pd.DataFrame:
    """Builds the fitted line and its 95% band across the observed age range.

    For the CIs and fitted line, predicts every participant at each age and averages, 
    so the line reflects the sample's covariate mix rather than one reference participant.

    value = intercept + β_age·50 + β_edu·mean(edu) + β_M·P(male) + β_CN·P(CN) + β_MCI·P(MCI) + β_BACS·P(BACS)
    where P is the proportion of the sample in that category for the example age 50.
    The Hurst model carries an extra β_fd·mean(mean_fd) term.

    Args:
        fit: A fitted statsmodels result from fit_age.
        df (pd.DataFrame): The frame the model was fit on.
        age_col (str): The age column.
        longitudinal (bool): True for an LME.

    Returns:
        pd.DataFrame: Columns age, fit, lo and hi.
    """
    params = np.asarray(fit.fe_params if longitudinal else fit.params)
    cov = np.asarray(fit.cov_params())[:len(params), :len(params)]
    design_info = fit.model.data.design_info

    rows = []
    for age in np.linspace(df[age_col].min(), df[age_col].max(), GRID_N):
        x = np.asarray(patsy.build_design_matrices(
            [design_info], df.assign(**{age_col: age}),
            return_type="dataframe")[0]).mean(axis=0)
        value = float(x @ params)
        se = float(np.sqrt(x @ cov @ x))
        rows.append({"age": age, "fit": value, "lo": value - 1.96 * se,
                     "hi": value + 1.96 * se})
    return pd.DataFrame(rows)


def _joint_panel(x: np.ndarray, y: np.ndarray, dx: np.ndarray, curve: pd.DataFrame,
                 xlabel: str, ylabel: str, n: int, raw_beta: float, beta: float,
                 p: float, subject: np.ndarray = None) -> np.ndarray:
    """Renders one jointplot, with different shapes by diagnosis, to an image array.

    Args:
        x (np.ndarray): Age values.
        y (np.ndarray): Outcome values.
        dx (np.ndarray): Per-point diagnosis labels (CN, MCI, AD).
        curve (pd.DataFrame): The fitted line and band from age_curve.
        xlabel (str): X-axis label.
        ylabel (str): Y-axis label.
        n (int): Number of subjects plotted (shown in the annotation box).
        raw_beta (float): Age coefficient in raw units, the slope of the drawn line.
        beta (float): Standardized age coefficient from the meta model table.
        p (float): FDR-corrected p-value from the same table row.
        subject (np.ndarray): Per-point subject ids, which join each subject's visits.

    Returns:
        np.ndarray: An HxWx4 RGBA float image array of the rendered jointplot.
    """
    grid = sns.JointGrid(x=x, y=y, height=5)
    grid.ax_joint.set_axisbelow(True)
    grid.ax_joint.grid(True, color="0.93", linewidth=0.7)

    if subject is not None:
        for sid in pd.unique(subject):
            visits = subject == sid
            if visits.sum() > 1:
                order = np.argsort(x[visits])
                grid.ax_joint.plot(x[visits][order], y[visits][order], color=POINT_COLOR,
                                   linewidth=0.5, alpha=0.35, zorder=1)

    grid.ax_joint.fill_between(curve["age"], curve["lo"], curve["hi"], color=REG_COLOR,
                               alpha=0.15, linewidth=0, zorder=3)
    grid.ax_joint.plot(curve["age"], curve["fit"], color=REG_COLOR, linewidth=2, zorder=4)
    sns.scatterplot(x=x, y=y, style=dx, style_order=DX_ORDER, markers=DX_MARKERS,
                    color=POINT_COLOR, ax=grid.ax_joint, s=28, alpha=0.5,
                    edgecolor="none", zorder=2)
    sns.histplot(x=x, ax=grid.ax_marg_x, bins=20, kde=True, color=HIST_COLOR)
    sns.histplot(y=y, ax=grid.ax_marg_y, bins=20, kde=True, color=HIST_COLOR)

    grid.set_axis_labels(xlabel, ylabel, fontsize=11)
    grid.ax_joint.legend(title="Diagnosis", fontsize=9, title_fontsize=9,
                         loc="upper right", frameon=True)
    grid.ax_joint.text(
        0.05, 0.95,
        rf"$\beta = {raw_beta:.4f}$; $\beta_{{std}} = {beta:.2f}$" "\n"
        rf"$p_{{FDR}} = {_format_p(p)}$; $n = {n}$",
        transform=grid.ax_joint.transAxes, va="top", ha="left", fontsize=10,
        bbox=dict(boxstyle="round", facecolor=BOX_COLOR, edgecolor="none"),
    )

    buf = io.BytesIO()
    grid.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(grid.figure)
    buf.seek(0)
    return plt.imread(buf)


def main() -> None:
    """Builds the Hurst and tau against age scatter panels and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    age = pd.read_csv(TABLE_CSV).set_index("model")
    frames = age_frames()

    panels = []
    for outcome, age_col, longitudinal, label in AGE_SPECS:
        df = frames[label]

        # Raw units set the axes and the fitted line, the table sets the annotated stats
        raw = fit_age(df, outcome, age_col, longitudinal, standardized=False)
        raw_beta, _ = age_term(raw, age_col, longitudinal)
        beta, p = float(age.loc[label, "beta"]), float(age.loc[label, "p_fdr"])
        n = int(age.loc[label, "n"])

        print(f"  {label}: n={n} subjects, {len(df)} scans  table beta={beta:+.3f}  "
              f"p_fdr={p:.4g}  (drawn slope={raw_beta:+.5f} per year)")
        panels.append(_joint_panel(
            df[age_col].to_numpy(), df[outcome].to_numpy(), df["diagnosis"].to_numpy(),
            age_curve(raw, df, age_col, longitudinal),
            AXIS_LABELS["age"], AXIS_LABELS[outcome], n, raw_beta, beta, p,
            subject=df["id"].to_numpy() if longitudinal else None,
        ))

    save_panel_figure(panels, FIG_DIR / "age_scatter_meta.png")


if __name__ == "__main__":
    main()

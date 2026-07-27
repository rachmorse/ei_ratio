#!/usr/bin/env python3
"""Violin of mean cortical baseline tau for the low vs high median-split groups."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PATH   = "data/compiled_dataset.csv"
FIG_DIR     = Path("figures")
BASELINE_TP = 1
COVARIATES  = ["amyloid_centiloids", "age_at_fmri", "edu", "diagnosis", "sex", "cohort"]
TAU_COLORS = ["#2a78d6", "#eb6834"]
INK   = "#0b0b0b"    # Color of text
MUTED = "#52514e"    # Color of axes 


def load_groups() -> tuple:
    """Builds the low/high median-split groups on the analytic sample.

    Returns:
        tuple: (mean_tau, masks, median) where mean_tau is a per-subject Series, masks
            maps "Low"/"High" to a boolean Series, and median is the baseline-tau split value.
    """
    d = pd.read_csv(DATA_PATH)
    d = d[d["timepoint"] == BASELINE_TP]
    tau_cols = [f"suvr_dk_{i}" for i in range(1, 69)]   # 68 cortical DK, excludes appended amygdala 69/70
    mean_tau = d[tau_cols].mean(axis=1)

    analytic = (d["hurst_dk_1"].notna() & d["suvr_change_dk_1"].notna()
                & d[COVARIATES].notna().all(axis=1))
    med = mean_tau.median()
    masks = {"Low": (mean_tau < med) & analytic, "High": (mean_tau > med) & analytic}
    return mean_tau, masks, med


def violin(values: pd.Series, masks: dict, colors: list, ylabel: str, title: str,
           out_file: Path, refline: tuple = None) -> Path:
    """Renders a low-vs-high violin plot and saves it.

    Args:
        values (pd.Series): Per-subject values to plot.
        masks (dict): Mapping "Low"/"High" to a boolean membership Series over `values`.
        colors (list): [low_color, high_color].
        ylabel (str): Y-axis label.
        title (str): Plot title.
        out_file (Path): Destination PNG path.
        refline (tuple): Optional (y, label) horizontal reference line.

    Returns:
        Path: The path to the saved figure.
    """
    labels = ["Low", "High"]
    data   = [values[masks[k]].to_numpy() for k in labels]

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    if refline is not None:
        y, txt = refline
        ax.axhline(y, color=MUTED, lw=1, ls="--", zorder=1)
        ax.text(2.48, y, txt, color=MUTED, fontsize=8, va="center", ha="left")

    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(0.25)
        body.set_edgecolor(color)
        body.set_linewidth(1.5)

    rng = np.random.default_rng(0)
    for i, (vals, color) in enumerate(zip(data, colors), start=1):
        x = i + rng.uniform(-0.07, 0.07, size=vals.size)
        ax.scatter(x, vals, s=12, color=color, alpha=0.55, linewidths=0, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [vals.mean()] * 2, color=color, lw=2.5, zorder=4)

    # Per-group mean +/- SD box, styled like the spin-correlation stat box
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + 0.13 * (y1 - y0))   # headroom so the boxes clear the data
    y_box = y1 + 0.11 * (y1 - y0)
    for i, vals in enumerate(data, start=1):
        ax.text(i, y_box, f"mean = {vals.mean():.2f}\nSD = {vals.std(ddof=1):.2f}",
                va="top", ha="center", fontsize=9, color=INK, zorder=5,
                bbox=dict(boxstyle="round", facecolor="#e8e8e8", edgecolor="none"))

    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"{lab}\n(n = {vals.size})" for lab, vals in zip(labels, data)],
                       color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, color=INK, fontsize=11)
    ax.tick_params(colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file}  (low n={data[0].size}, high n={data[1].size})")
    return out_file


def main() -> None:
    """Renders the low-vs-high baseline-tau violin."""
    mean_tau, masks, median = load_groups()
    violin(mean_tau, masks, TAU_COLORS,
           "Mean cortical baseline tau (SUVR)", "Baseline tau by median-split group",
           FIG_DIR / "mean_baseline_tau_violin.png",
           refline=(median, f"median split\n{median:.2f}"))


if __name__ == "__main__":
    main()

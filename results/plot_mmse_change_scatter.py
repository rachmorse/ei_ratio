#!/usr/bin/env python3
"""Scatterplots of annual MMSE change plotted against meta temporal ROI baseline tau
and annual tau change. Each predictor is adjusted for amyloid, age, education,
diagnosis, sex, cohort, baseline MMSE, and MMSE follow-up time.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_tau_change_scatter as scatter
from plot_tau_change_scatter import (load_frame, residualize, _joint_panel,
                                     save_panel_figure)

FIG_DIR   = REPO_ROOT / "figures"
TABLE_CSV = REPO_ROOT / "tables/mmse_change_models.csv"

# Dataset column behind each short name used in the models
SOURCES = {
    "mmse_change":  "mmse_slope",
    "baseline_tau": "suvr_meta_temporal",
    "tau_change":   "suvr_change_meta_temporal",
    "amyloid":      "amyloid_centiloids",
}

# Covariates for the MMSE models, replacing the PET follow-up set in the tau script
CONT_COVARS = ["age_at_fmri", "edu", "mmse_followup_yrs", "mmse_bl"]

AXIS_LABELS = {
    "baseline_tau": "Baseline tau (SUVR)",
    "tau_change":   "Annual tau change (SUVR/year)",
    "mmse_change":  "Annual MMSE change (points/year)",
}

# (predictor, model label in the MMSE table)
PANELS = [
    ("baseline_tau", "MMSE change ~ baseline tau"),
    ("tau_change",   "MMSE change ~ tau change"),
]


def panel_frame(predictor: str) -> pd.DataFrame:
    """Loads the complete-case frame for one panel by reusing the tau script loader.

    Only the predictor of interest is kept alongside the outcome, so each
    panel matches the complete-case sample of its own model.

    Args:
        predictor (str): Short name of the predictor for this panel.

    Returns:
        pd.DataFrame: A complete-case baseline frame with z-scored continuous columns.
    """
    scatter.COLS = {k: SOURCES[k] for k in ("mmse_change", predictor, "amyloid")}
    scatter.CONT_COVARS = CONT_COVARS
    return load_frame()


def main() -> None:
    """Builds the residualized MMSE change scatter panels and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mmse = pd.read_csv(TABLE_CSV).set_index("model")

    panels = []
    for predictor, model in PANELS:
        df = panel_frame(predictor)
        n = len(df)
        x = residualize(df, predictor, ["amyloid"])
        y = residualize(df, "mmse_change", ["amyloid"])
        xlabel = f"{AXIS_LABELS[predictor]}"
        ylabel = f"{AXIS_LABELS['mmse_change']}"
        label  = f"{AXIS_LABELS[predictor].split(' (')[0]} vs MMSE change, adjusted"

        beta, p = float(mmse.loc[model, "beta"]), float(mmse.loc[model, "p_raw"])
        # Sanity check: the slope of the drawn line should equal the standardized beta from the table.
        slope = float(np.polyfit(x, y, 1)[0])
        print(f"  {label}: n={n}  table beta={beta:+.3f}  p={p:.4g}  (drawn slope={slope:+.3f})")
        panels.append(_joint_panel(x, y, df["diagnosis"].to_numpy(), xlabel, ylabel,
                                   n, beta, p))

    save_panel_figure(panels, FIG_DIR / "mmse_change_scatter_meta.png")


if __name__ == "__main__":
    main()

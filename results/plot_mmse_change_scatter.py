#!/usr/bin/env python3
"""Scatterplot of annual MMSE change against meta temporal ROI annual tau change,
adjusted for baseline tau, amyloid, age, education, diagnosis, sex, cohort, baseline
MMSE, MMSE follow-up time and MMSE visit count.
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
CONT_COVARS = ["age_at_fmri", "edu", "mmse_followup_yrs", "mmse_bl", "mmse_n_visits"]

AXIS_LABELS = {
    "baseline_tau": "Baseline tau (SUVR)",
    "tau_change":   "Annual tau change (SUVR/year)",
    "mmse_change":  "Annual MMSE change (points/year)",
}

# (predictor, model label in the MMSE table)
PANELS = [
    ("tau_change", "MMSE change ~ tau change"),
]

# Predictors held in the model alongside the plotted one, matching the joint MMSE model
JOINT_PREDICTORS = ["baseline_tau", "tau_change", "amyloid"]


def panel_frame(predictor: str) -> pd.DataFrame:
    """Loads the complete-case frame for one panel by reusing the tau script loader.

    Every joint-model predictor is kept, so the frame matches the complete-case sample
    of the joint model regardless of which one is plotted.

    Args:
        predictor (str): Short name of the predictor for this panel.

    Returns:
        pd.DataFrame: A complete-case baseline frame with z-scored continuous columns.
    """
    scatter.COLS = {k: SOURCES[k] for k in ["mmse_change"] + JOINT_PREDICTORS}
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
        # Residualize on the other joint-model predictors so the drawn slope
        # matches the beta the joint model reports for this predictor
        others = [p for p in JOINT_PREDICTORS if p != predictor]
        x = residualize(df, predictor, others)
        y = residualize(df, "mmse_change", others)
        xlabel = f"{AXIS_LABELS[predictor]}"
        ylabel = f"{AXIS_LABELS['mmse_change']}"
        label  = f"{AXIS_LABELS[predictor].split(' (')[0]} vs MMSE change, adjusted"

        beta, p = float(mmse.loc[model, "beta"]), float(mmse.loc[model, "p_raw"])
        ci = (float(mmse.loc[model, "ci_lo"]), float(mmse.loc[model, "ci_hi"]))
        # Sanity check: the slope of the drawn line should equal the standardized beta from the table.
        slope = float(np.polyfit(x, y, 1)[0])
        print(f"  {label}: n={n}  table beta={beta:+.3f}  p={p:.4g}  (drawn slope={slope:+.3f})")
        panels.append(_joint_panel(x, y, df["diagnosis"].to_numpy(), xlabel, ylabel,
                                   n, beta, p, ci))

    save_panel_figure(panels, FIG_DIR / "mmse_change_scatter_meta.png")


if __name__ == "__main__":
    main()

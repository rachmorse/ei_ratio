"""Subject-level scatterplots of annual meta temporal and PFC tau change against amyloid and baseline tau.

The predictors are meta temporal baseline tau and baseline amyloid for both outcomes. Each
predictor is adjusted for the other predictor plus age, education, PET follow-up duration and
visits, diagnosis, sex, and cohort.
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_all_models import META_TABLE, MODEL_BY_LABEL, PFC_TABLE
from plot_utils import residual_panel, residual_points, save_panel_figure

FIG_DIR = REPO_ROOT / "figures"
FIG_FILE = FIG_DIR / "tau_change_scatter.png"
RESULT_TABLES = [META_TABLE, PFC_TABLE]  # the tables that hold the PANELS models

# Readable axis labels
AXIS_LABELS = {
    "amyloid": "Baseline amyloid (Centiloids)",
    "baseline_tau": "Meta temporal baseline tau (SUVR)",
    "tau_change": "Meta temporal annual tau change (SUVR/yr)",
    "pfc_change": "Prefrontal annual tau change (SUVR/yr)",
}

# One panel per model
PANELS = [
    {
        "model": "Tau change ~ baseline tau",
        "xlabel": AXIS_LABELS["baseline_tau"],
        "ylabel": AXIS_LABELS["tau_change"],
    },
    {
        "model": "Tau change ~ baseline amyloid",
        "xlabel": AXIS_LABELS["amyloid"],
        "ylabel": AXIS_LABELS["tau_change"],
    },
    {
        "model": "PFC tau change ~ baseline tau",
        "xlabel": AXIS_LABELS["baseline_tau"],
        "ylabel": AXIS_LABELS["pfc_change"],
    },
    {
        "model": "PFC tau change ~ baseline amyloid",
        "xlabel": AXIS_LABELS["amyloid"],
        "ylabel": AXIS_LABELS["pfc_change"],
    },
]

Y_PAD = 0.04  # share of the shared y-range left as padding


def main() -> None:
    """Builds the residualized tau change scatter panels and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.concat([pd.read_csv(path) for path in RESULT_TABLES]).set_index("model")

    built = []
    for spec in PANELS:
        row = table.loc[spec["model"]]
        x, y, dx = residual_points(MODEL_BY_LABEL[spec["model"]], row)
        built.append({"x": x, "y": y, "dx": dx, "xlabel": spec["xlabel"], "ylabel": spec["ylabel"], "row": row})

    # Every outcome is z-scored before residualizing so the panels share one y-scale
    lo = min(b["y"].min() for b in built)
    hi = max(b["y"].max() for b in built)
    pad = (hi - lo) * Y_PAD
    ylim = (lo - pad, hi + pad)

    panels = [residual_panel(b["x"], b["y"], b["dx"], b["xlabel"], b["ylabel"], b["row"], ylim) for b in built]
    save_panel_figure(panels, FIG_FILE, ncols=2)


if __name__ == "__main__":
    main()

"""Subject-level scatterplot of annual MMSE change against the meta temporal ROI Hurst exponent.

Both axes are adjusted for tau change and baseline tau plus baseline amyloid, age, education,
mean framewise displacement, baseline MMSE, MMSE follow-up and visits, diagnosis, sex, and cohort.
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_all_models import MMSE_TABLE, MODEL_BY_LABEL
from plot_utils import residual_panel, residual_points, save_panel_figure

FIG_DIR = REPO_ROOT / "figures"
FIG_FILE = FIG_DIR / "mmse_change_scatter_meta.png"

# The MMSE_MODELS line from fit_all_models.py that this figure uses
MODEL = "MMSE change ~ H"

# Readable axis labels
XLABEL = "Meta temporal Hurst exponent"
YLABEL = "Annual MMSE change (points/yr)"

LEFT_PAD = 0.15  # share of the x-range added on the left to move the stats box clear of the points
RIGHT_PAD = 0.05  # share of the x-range added on the right (the matplotlib default)


def main() -> None:
    """Builds the residualized MMSE change against Hurst exponent panel and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    row = pd.read_csv(MMSE_TABLE).set_index("model").loc[MODEL]
    x, y, dx = residual_points(MODEL_BY_LABEL[MODEL], row)
    span = x.max() - x.min()
    xlim = (x.min() - LEFT_PAD * span, x.max() + RIGHT_PAD * span)
    save_panel_figure([residual_panel(x, y, dx, XLABEL, YLABEL, row, xlim=xlim)], FIG_FILE)


if __name__ == "__main__":
    main()

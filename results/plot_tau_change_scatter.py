"""Subject-level scatterplots of annual meta temporal and PFC tau change against amyloid and baseline tau.

The predictors are meta temporal baseline tau and baseline amyloid for both outcomes. Each
predictor is adjusted for the other predictor plus age, education, PET follow-up duration and
visits, diagnosis, sex, and cohort.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_all_models import PET_FOLLOWUP, PET_N_VISITS, load_base, pfc_base, zscore
from plot_utils import draw_points, draw_residual_fit, finish_panel, format_p, new_panel, save_panel_figure

FIG_DIR = REPO_ROOT / "figures"
FIG_FILE = FIG_DIR / "tau_change_scatter.png"
TABLE_CSV = REPO_ROOT / "tables/meta_temporal_models.csv"
PFC_CSV = REPO_ROOT / "tables/pfc_models.csv"

# Create short names
COLS = {
    "tau_change": "suvr_change_meta_temporal",
    "baseline_tau": "suvr_meta_temporal",
    "amyloid": "amyloid_centiloids",
}

# Covariates shared by both residualization models, without mean_fd to match the table models
# which only adjust for motion when H is a term
CONT_COVARS = ["age_at_fmri", "edu", PET_FOLLOWUP, PET_N_VISITS]
CAT_COVARS = ["diagnosis", "sex", "cohort"]

# Readable axis labels
AXIS_LABELS = {
    "amyloid": "Baseline amyloid (centiloids)",
    "baseline_tau": "Meta temporal baseline tau (SUVR)",
    "tau_change": "Meta temporal annual tau change (SUVR/yr)",
    "pfc_change": "Prefrontal annual tau change (SUVR/yr)",
}

# One panel per model
PANELS = [
    {
        "predictor": "baseline_tau",
        "extra": ["amyloid"],
        "pfc": False,
        "table": TABLE_CSV,
        "model": "Tau change ~ baseline tau",
        "xlabel": AXIS_LABELS["baseline_tau"],
        "ylabel": AXIS_LABELS["tau_change"],
    },
    {
        "predictor": "amyloid",
        "extra": ["baseline_tau"],
        "pfc": False,
        "table": TABLE_CSV,
        "model": "Tau change ~ baseline amyloid",
        "xlabel": AXIS_LABELS["amyloid"],
        "ylabel": AXIS_LABELS["tau_change"],
    },
    {
        "predictor": "baseline_tau",
        "extra": ["amyloid"],
        "pfc": True,
        "table": PFC_CSV,
        "model": "PFC tau change ~ baseline tau",
        "xlabel": AXIS_LABELS["baseline_tau"],
        "ylabel": AXIS_LABELS["pfc_change"],
    },
    {
        "predictor": "amyloid",
        "extra": ["baseline_tau"],
        "pfc": True,
        "table": PFC_CSV,
        "model": "PFC tau change ~ baseline amyloid",
        "xlabel": AXIS_LABELS["amyloid"],
        "ylabel": AXIS_LABELS["pfc_change"],
    },
]

Y_PAD = 0.04  # share of the shared y-range left as padding


def load_frame(pfc: bool = False) -> pd.DataFrame:
    """Loads the baseline rows, renames the meta ROI columns, and z-scores the continuous ones.

    Args:
        pfc: Swaps in PFC tau change as the outcome. The predictors stay meta temporal.

    Returns:
        A complete-case baseline frame carrying z-scored tau_change, baseline_tau, amyloid,
        and continuous covariates plus the categorical covariates.
    """
    base = (pfc_base() if pfc else load_base()).rename(columns={v: k for k, v in COLS.items()})
    keep = list(COLS) + CONT_COVARS + CAT_COVARS
    df = base[keep].dropna().reset_index(drop=True)
    for col in list(COLS) + CONT_COVARS:
        df[col] = zscore(df[col])
    return df


def residualize(df: pd.DataFrame, col: str, extra_cont: list[str]) -> np.ndarray:
    """Regresses one column on the covariates and returns its residuals.

    Args:
        df: The complete-case frame.
        col: The column to residualize (e.g., "tau_change" or "amyloid").
        extra_cont: Extra continuous covariates to add (e.g., ["amyloid"]).

    Returns:
        The residuals of col after removing the covariate fit.
    """
    cont = extra_cont + CONT_COVARS
    formula = f"{col} ~ " + " + ".join(cont + [f"C({c})" for c in CAT_COVARS])
    return smf.ols(formula, data=df).fit().resid.to_numpy()


def tau_change_panel(
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    xlabel: str,
    ylabel: str,
    row: pd.Series,
    ylim: tuple[float, float],
) -> np.ndarray:
    """Renders one residualized tau change panel with one marker shape per diagnosis.

    Args:
        x: Residualized predictor values.
        y: Residualized tau change values.
        dx: Per-point diagnosis labels (CN, MCI, AD).
        xlabel: X-axis label.
        ylabel: Y-axis label.
        row: The model's row from its results table. It sets the CI band and the stats box.
        ylim: The (lower, upper) y-limits shared across panels to keep their slopes comparable.

    Returns:
        An HxWx4 RGBA float image array of the rendered panel.
    """
    grid = new_panel(x, y)
    draw_residual_fit(grid.ax_joint, x, y, (row["ci_lo"], row["ci_hi"]))
    draw_points(grid.ax_joint, x, y, dx)
    stats = (
        rf"$\beta_{{std}} = {row['beta']:.2f}$; $n = {int(row['n'])}$"
        "\n"
        rf"$p = {format_p(row['p_raw'])}$; $p_{{FDR}} = {format_p(row['p_fdr'])}$"
    )
    return finish_panel(grid, x, y, xlabel, ylabel, stats, legend_loc="lower right", ylim=ylim)


def main() -> None:
    """Builds the residualized tau change scatter panels and saves the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tables = {path: pd.read_csv(path).set_index("model") for path in {spec["table"] for spec in PANELS}}

    built = []
    for spec in PANELS:
        df = load_frame(spec["pfc"])
        x = residualize(df, spec["predictor"], spec["extra"])
        y = residualize(df, "tau_change", spec["extra"])
        row = tables[spec["table"]].loc[spec["model"]]

        # Sanity check: the slope of the drawn variable line should equal the standardized beta from the table.
        slope = float(np.polyfit(x, y, 1)[0])
        print(
            f"  {spec['model']}: n plotted={len(df)} (table {int(row['n'])})  beta={row['beta']:+.3f}  "
            f"p={row['p_raw']:.4g}  p_fdr={row['p_fdr']:.4g}  (drawn slope={slope:+.3f})"
        )
        built.append(
            {
                "x": x,
                "y": y,
                "dx": df["diagnosis"].to_numpy(),
                "xlabel": spec["xlabel"],
                "ylabel": spec["ylabel"],
                "row": row,
            }
        )

    # Every outcome is z-scored before residualizing so the panels share one y-scale
    lo = min(b["y"].min() for b in built)
    hi = max(b["y"].max() for b in built)
    pad = (hi - lo) * Y_PAD
    ylim = (lo - pad, hi + pad)

    panels = [tau_change_panel(b["x"], b["y"], b["dx"], b["xlabel"], b["ylabel"], b["row"], ylim) for b in built]
    save_panel_figure(panels, FIG_FILE, ncols=2)


if __name__ == "__main__":
    main()

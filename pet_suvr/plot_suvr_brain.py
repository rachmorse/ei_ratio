"""Plots mean SUVR and annual SUVR change per DK ROI on the cortical surface for the pooled cohorts."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ATLAS, COHORTS, COMPILED_DATASET, FIG_DIR, SURFACE_FIG
from shared.dk_atlas import dk_roi_names
from shared.surface_utils import final_cohort_ids, plot_surface

# Configure
SESSIONS = [1]  # Session 1 = PET closest to fMRI. 2, 3 = follow-ups
VMIN = None  # Mean SUVR colorbar min. None uses the data min
VMAX = None  # Mean SUVR colorbar max. None uses the data max
VMIN_CHANGE = 0  # Change colorbar min. 0 removes negatives. None uses the data min
VMAX_CHANGE = None  # Change colorbar max. None uses the data max
CMAP = "OrRd"  # Colormap for the cortical surface and colorbar


def load_roi_means(
    cohorts: list[str], change: bool = False, sessions: list[int] | None = None, keep_ids: set[str] | None = None
) -> tuple[np.ndarray, int]:
    """Averages SUVR or annual SUVR change per DK ROI from the compiled dataset.

    Reads the compiled dataset rather than the per-subject CSVs because the tau PET QC is applied there.
    Partial pass ROIs are NaN and change is refitted on the surviving scans.

    Args:
        cohorts: Cohort names to include.
        change: Average annual SUVR change if True and SUVR if False.
        sessions: Session numbers to include (e.g., [1]). None includes all. Mean SUVR mode only.
        keep_ids: Restrict to these subject IDs (final_cohort_ids). None keeps all.

    Returns:
        1D array of the mean per ROI and the number of subjects (change) or subject sessions (SUVR) with any ROI
        left.
    """
    df = pd.read_csv(COMPILED_DATASET, low_memory=False)
    df = df[df["cohort"].isin(cohorts)]
    if keep_ids is not None:
        df = df[df["id"].astype(str).isin(keep_ids)]

    # Change is repeated on every scan row. Keep one row per subject
    if change:
        df = df[df["timepoint"] == 1]
    elif sessions is not None:
        df = df[df["timepoint"].isin(sessions)]

    prefix = "suvr_change_dk_" if change else "suvr_dk_"
    values = df[[c for c in df.columns if c.startswith(prefix)]].to_numpy(dtype=float)
    values = values[np.isfinite(values).any(axis=1)]
    label = "annual change" if change else "SUVR"

    if not len(values):
        raise ValueError(f"No {label} found for cohorts {cohorts} in {COMPILED_DATASET}")

    # Partial passes leave NaN outside the meta temporal ROIs. Each ROI is averaged over the rows that have it
    mean_vals = np.nanmean(values, axis=0)
    print(f"  Averaging {label} across {len(values)} rows ({', '.join(cohorts)}).")
    print(f"  Mean {label}: {np.nanmean(mean_vals):.4f}, range: {np.nanmin(mean_vals):.4f}–{np.nanmax(mean_vals):.4f}")
    return mean_vals, len(values)


def plot_suvr_surface(
    output_dir: Path,
    cohorts: list[str],
    atlas: str = "desikan_killiany",
    sessions: list[int] | None = None,
    change: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = CMAP,
    style: str = "matte",
    keep_ids: set[str] | None = None,
) -> plt.Figure:
    """Plot mean SUVR or annual SUVR change per ROI on the cortical surface.

    Args:
        output_dir: Directory where the output PNG is saved.
        cohorts: Cohort names to pool into one figure.
        atlas: Atlas name ('desikan_killiany').
        sessions: Session numbers to include (e.g., [1]). None includes all.
        change: Plot annual SUVR change instead of mean SUVR if True.
        vmin: Colormap min. None uses the data min.
        vmax: Colormap max. None uses the data max.
        cmap: Matplotlib colormap name.
        style: yabplot rendering style.
        keep_ids: Restrict to these subject IDs (final_cohort_ids). None keeps all.

    Returns:
        Matplotlib figure.
    """
    mean_suvr, n_sub = load_roi_means(cohorts, change, sessions, keep_ids=keep_ids)

    # Default the colorbar to the data range (nan-safe) in both change and mean modes
    if vmin is None:
        vmin = float(np.nanmin(mean_suvr))
    if vmax is None:
        vmax = float(np.nanmax(mean_suvr))

    print(f"  {'Change' if change else 'SUVR'} range: {vmin:.4f} – {vmax:.4f}")

    measure = "change" if change else "suvr"
    return plot_surface(
        roi_values=dict(zip(dk_roi_names(), mean_suvr)),
        atlas=atlas,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        cbar_label="Annual SUVR\nchange (/year)" if change else "SUVR",
        title=f"{' + '.join(c.upper() for c in cohorts)}  (n = {n_sub})",
        out_file=Path(output_dir) / SURFACE_FIG.format(measure=measure, atlas=atlas, cohorts="_".join(cohorts)),
        style=style,
    )


def main() -> None:
    """Plots the mean SUVR and the annual SUVR change surfaces of the final analysis cohort."""
    keep_ids = final_cohort_ids()  # restrict every figure to the final analysis cohort

    # Each mode takes its own colorbar limits
    for change, vmin, vmax in [(False, VMIN, VMAX), (True, VMIN_CHANGE, VMAX_CHANGE)]:
        plot_suvr_surface(
            output_dir=FIG_DIR,
            cohorts=COHORTS,
            atlas=ATLAS,
            sessions=SESSIONS,
            change=change,
            vmin=vmin,
            vmax=vmax,
            cmap=CMAP,
            style="matte",
            keep_ids=keep_ids,
        )


if __name__ == "__main__":
    main()

"""Plots the mean Hurst exponent (H) per cortical DK ROI on the brain surface for the pooled cohorts."""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ATLAS, COHORTS, COMBAT_DATASET, COMPILED_DATASET, FIG_DIR, SURFACE_FIG
from shared.dk_atlas import DK_SUBCORTICAL_LABELS, dk_roi_names
from shared.surface_utils import final_cohort_ids, plot_surface

# Configure
HARMONIZED = True  # True plots the ComBat harmonized H. False plots H before harmonization
VMIN = None  # Set to None to use data min
VMAX = None  # Set to None to use data max
CMAP = "coolwarm"  # Colormap for the cortical surface
STYLE = "matte"  # yabplot rendering style


def load_hurst_means(
    dataset_path: Path, cohorts: list[str], keep_ids: set[str] | None = None
) -> tuple[np.ndarray, int]:
    """Gets the mean H per DK ROI across baseline subjects for the given cohort(s).

    Args:
        dataset_path: Compiled dataset holding the hurst_dk columns.
        cohorts: Cohort names to include.
        keep_ids: Restrict to these subject IDs (final_cohort_ids). None keeps all.

    Returns:
        The 1D array of mean H per ROI and the number of subjects averaged.
    """
    df = pd.read_csv(dataset_path, low_memory=False)
    df = df[(df["timepoint"] == 1) & df["cohort"].isin(cohorts)]
    if keep_ids is not None:
        df = df[df["id"].isin(keep_ids)]

    # The columns are numbered in the same ROI order as the per subject CSVs
    cols = sorted((c for c in df.columns if re.fullmatch(r"hurst_dk_\d+", c)), key=lambda c: int(c.rsplit("_", 1)[1]))
    df = df.dropna(subset=cols)

    print(f"  Averaging Hurst exponents across {len(df)} subjects ({', '.join(cohorts)}).")
    return df[cols].mean().to_numpy(), len(df)


def plot_hurst_surface(
    output_dir: Path,
    cohorts: list[str],
    atlas: str = "desikan_killiany",
    harmonized: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = CMAP,
    style: str = STYLE,
    keep_ids: set[str] | None = None,
) -> plt.Figure:
    """Plot mean Hurst exponent per ROI on the brain surface.

    Args:
        output_dir: Directory where the output PNG is saved.
        cohorts: Cohort names to pool into one figure.
        atlas: Atlas name ('desikan_killiany').
        harmonized: Plot the ComBat harmonized H if True.
        vmin: Colormap min. None uses the min of the rendered ROIs.
        vmax: Colormap max. None uses the max of the rendered ROIs.
        cmap: Matplotlib colormap name.
        style: yabplot rendering style.
        keep_ids: Restrict to these subject IDs (final_cohort_ids). None keeps all.

    Returns:
        Matplotlib figure.
    """
    mean_h, n_sub = load_hurst_means(COMBAT_DATASET if harmonized else COMPILED_DATASET, cohorts, keep_ids)

    # The subcortical ROIs come first and are not rendered
    cortical_h = mean_h[len(DK_SUBCORTICAL_LABELS) :]
    cortical_data = dict(zip(dk_roi_names(), cortical_h, strict=True))

    # Scale the colormap to only the ROIs rendered
    if vmin is None:
        vmin = float(cortical_h.min())
    if vmax is None:
        vmax = float(cortical_h.max())

    print(f"  Hurst range: {vmin:.3f} – {vmax:.3f}")

    return plot_surface(
        roi_values=cortical_data,
        atlas=atlas,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        cbar_label="Hurst\nexponent",
        title=f"{' + '.join(c.upper() for c in cohorts)}  (n = {n_sub})",
        out_file=Path(output_dir) / SURFACE_FIG.format(measure="hurst", atlas=atlas, cohorts="_".join(cohorts)),
        style=style,
    )


def main() -> None:
    """Plots the mean H surface of the final analysis cohort."""
    plot_hurst_surface(
        output_dir=FIG_DIR,
        cohorts=COHORTS,
        atlas=ATLAS,
        harmonized=HARMONIZED,
        vmin=VMIN,
        vmax=VMAX,
        cmap=CMAP,
        style=STYLE,
        keep_ids=final_cohort_ids(),
    )


if __name__ == "__main__":
    main()

"""Combines the three surface plots (for H, SUVR, and SUVR change) into the single figure.

It does not rerender the surface plots.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ATLAS, COHORTS, FIG_DIR, SURFACE_FIG
from shared.surface_utils import trim_whitespace

OUT_FILE = FIG_DIR / "surface_grid.png"

# One row per measure: the row label then the measure of the render pooled across cohorts
PANELS = [
    ("A. Hurst exponent", "hurst"),
    ("B. Baseline tau (SUVR)", "suvr"),
    ("C. Annual tau change (SUVR/year)", "change"),
]

# One panel of roughly 5:1 fills the width
FIGSIZE = (7.8, 6.2)
LABEL_SIZE = 13
DPI = 300


def load_panel(measure: str) -> np.ndarray:
    """Reads one saved surface render cropped to its content.

    Args:
        measure: The measure of the render (hurst, suvr, or change).

    Returns:
        The RGBA image with the padding around the brains removed.
    """
    name = SURFACE_FIG.format(measure=measure, atlas=ATLAS, cohorts="_".join(COHORTS))
    return trim_whitespace(imread(str(FIG_DIR / name)))


def main() -> None:
    """Draws the figures as three rows and saves the combined figure."""
    panels = [(label, load_panel(measure)) for label, measure in PANELS]
    # The renders differ in width because of their colorbar labels. The widest one sets a shared
    # scale to keep the brains and colorbars the same size in every row
    width = max(img.shape[1] for _, img in panels)
    height = max(img.shape[0] for _, img in panels)

    fig, axes = plt.subplots(len(PANELS), 1, figsize=FIGSIZE, gridspec_kw={"hspace": 0.05})
    for (label, img), ax in zip(panels, axes):
        ax.imshow(img)
        # Shared limits give every row the same scale. Narrower renders stay left-aligned
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)
        ax.axis("off")
        ax.set_title(label, loc="left", fontsize=LABEL_SIZE, fontweight="bold")

    fig.savefig(OUT_FILE, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {OUT_FILE}")


if __name__ == "__main__":
    main()

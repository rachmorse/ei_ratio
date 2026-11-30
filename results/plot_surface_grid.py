"""Combines the three surface plots (for H, SUVR, and SUVR change) into the single figure.

It does not rerender the surface plots.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
from plot_hurst_brain import _trim_whitespace

FIG_DIR = REPO_ROOT / "figures"
OUT_FILE = FIG_DIR / "surface_grid.png"

# One row per measure: the row label then the render pooled across cohorts
PANELS = [
    ("A. Hurst exponent", "hurst_surface_aparc_bacs_adni.png"),
    ("B. Baseline tau (SUVR)", "suvr_surface_desikan_killiany_bacs_adni.png"),
    ("C. Annual tau change (SUVR/year)", "change_surface_desikan_killiany_bacs_adni.png"),
]

# One panel of roughly 5:1 fills the width
FIGSIZE = (7.8, 6.2)
LABEL_SIZE = 13
DPI = 300


def load_panel(name: str) -> np.ndarray:
    """Reads one saved surface render cropped to its content.

    Args:
        name: File name of the render inside FIG_DIR.

    Returns:
        The RGBA image with the padding around the brains removed.
    """
    return _trim_whitespace(imread(str(FIG_DIR / name)))


def main() -> None:
    """Draws the figures as three rows and saves the combined figure."""
    panels = [(label, load_panel(name)) for label, name in PANELS]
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

#!/usr/bin/env python3
"""Combines the six cohort surface plot (for H, SUVR, SUVR change) into the single figure.
It does not rerender the surface plots. 
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.image import imread

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "fmri_hurst"))
from plot_hurst_brain import _trim_whitespace

FIG_DIR  = REPO_ROOT / "figures"
OUT_FILE = FIG_DIR / "surface_grid.png"

# One row per measure: the row label, then the ADNI and BACS renders
PANELS = [
    ("A. Hurst exponent",
     "hurst_surface_aparc_adni.png",
     "hurst_surface_aparc_bacs.png"),
    ("B. Baseline tau (SUVR)",
     "suvr_surface_desikan_killiany_adni.png",
     "suvr_surface_desikan_killiany_bacs.png"),
    ("C. Annual tau change (SUVR/year)",
     "change_surface_desikan_killiany_adni.png",
     "change_surface_desikan_killiany_bacs.png"),
]

# Two panels of roughly 5:1 fill the width
FIGSIZE    = (15.6, 6.2)
LABEL_SIZE = 13
DPI        = 300


def load_panel(name: str):
    """Reads one saved surface render, cropped to its content.

    Args:
        name (str): File name of the render inside FIG_DIR.

    Returns:
        np.ndarray: The RGBA image, with the padding around the brains removed.
    """
    return _trim_whitespace(imread(str(FIG_DIR / name)))


def main() -> None:
    """Draws the figures as three rows of two cohorts and saves the combined figure."""
    fig, axes = plt.subplots(len(PANELS), 2, figsize=FIGSIZE,
                             gridspec_kw={"wspace": 0.02, "hspace": 0.05})
    for (label, adni, bacs), row in zip(PANELS, axes):
        for ax, name in zip(row, (adni, bacs)):
            ax.imshow(load_panel(name))
            ax.axis("off")
        # Left-aligned title on the first panel labels the whole row
        row[0].set_title(label, loc="left", fontsize=LABEL_SIZE, fontweight="bold")

    fig.savefig(OUT_FILE, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {OUT_FILE}")


if __name__ == "__main__":
    main()

"""Shared helpers for the brain surface figures: the final analysis cohort and the figure layout."""

import os

# Render offscreen. This must be set before yabplot is imported
os.environ["VTK_DEFAULT_RENDER_WINDOW_BACKEND"] = "egl"
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import yabplot as yab
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.image import imread

from config import COMPILED_DATASET, SAMPLE_VARS

# Maps config atlas names to yabplot atlas identifiers
ATLAS_YABPLOT = {
    "desikan_killiany": "aparc",
}

# yabplot regions with no value because the native DK atlas has no corpus callosum
CORTICAL_WM_EXCLUDED = {"L_corpuscallosum", "R_corpuscallosum"}

VIEWS = ["left_lateral", "left_medial", "right_medial", "right_lateral"]


def final_cohort_ids(dataset_path: Path = COMPILED_DATASET, sample_vars: list[str] = SAMPLE_VARS) -> set[str]:
    """Subject IDs of the final analysis cohort: baseline subjects with all sample_vars present.

    Args:
        dataset_path: Path to the compiled dataset CSV.
        sample_vars: Columns that must all be non-null.

    Returns:
        Subject ID strings.
    """
    df = pd.read_csv(dataset_path)
    base = df[df["timepoint"] == 1].dropna(subset=list(sample_vars))
    return set(base["id"].astype(str))


def trim_whitespace(img: np.ndarray) -> np.ndarray:
    """Crop whitespace from edges of a rendered brain image.

    Args:
        img: HxWx3 or HxWx4 uint8 or float RGB(A) image array.

    Returns:
        Cropped image array.
    """
    threshold = 250 if img.dtype == np.uint8 else 0.98
    if img.ndim == 3 and img.shape[2] == 4:
        alpha_mask = img[:, :, 3] > 0
        color_mask = ~np.all(img[:, :, :3] >= threshold, axis=2)
        mask = alpha_mask & color_mask
    else:
        mask = ~np.all(img[:, :, :3] >= threshold, axis=2)
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return img
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return img[rmin : rmax + 1, cmin : cmax + 1]


def crop_colorbar(img: np.ndarray) -> np.ndarray:
    """Remove the colorbar and tick labels from the bottom of the image.

    Runs the tail-colorbar-gap-brain state machine until the image stops changing.
    Each pass strips one non-white band (tick labels, then the colorbar).

    Args:
        img: HxWx3 or HxWx4 uint8 or float RGB(A) image array.

    Returns:
        Cropped image array.
    """
    threshold = 250 if img.dtype == np.uint8 else 0.98
    while True:
        row_is_white = np.mean(np.all(img[:, :, :3] >= threshold, axis=2), axis=1) > 0.9
        state = "tail"
        cut = None
        for r in range(img.shape[0] - 1, img.shape[0] // 2, -1):
            if state == "tail" and not row_is_white[r]:
                state = "colorbar"
            elif state == "colorbar" and row_is_white[r]:
                state = "gap"
            elif state == "gap" and not row_is_white[r]:
                cut = r + 1
                break
        if cut is None or cut >= img.shape[0]:
            break
        img = img[:cut]
    return img


def plot_surface(
    roi_values: dict[str, float],
    atlas: str,
    vmin: float,
    vmax: float,
    cmap: str,
    cbar_label: str,
    title: str,
    out_file: Path,
    style: str = "matte",
) -> plt.Figure:
    """Render ROI values on four cortical views and save them as one figure with a colorbar and a title.

    Args:
        roi_values: Value per ROI keyed by yabplot region name (e.g., L_precentral).
        atlas: Atlas name ('desikan_killiany').
        vmin: Colormap min.
        vmax: Colormap max.
        cmap: Matplotlib colormap name.
        cbar_label: Colorbar label.
        title: Title above the views.
        out_file: PNG to save the figure to.
        style: yabplot rendering style.

    Returns:
        Matplotlib figure.

    Raises:
        ValueError: If a yabplot cortical region other than the corpus callosum has no value.
    """
    cortical_atlas = ATLAS_YABPLOT[atlas]
    colormap = plt.colormaps[cmap]

    out_file.parent.mkdir(parents=True, exist_ok=True)
    yab_cortical_regions = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))

    cortical_data = {r: roi_values[r] for r in yab_cortical_regions if r in roi_values}
    print(f"  Cortical ROIs: {len(cortical_data)} mapped.")
    unexpected_missing = [r for r in yab_cortical_regions if r not in roi_values and r not in CORTICAL_WM_EXCLUDED]
    if unexpected_missing:
        raise ValueError(
            f"Cortical region name mismatch — {len(unexpected_missing)} regions not found: "
            f"{unexpected_missing[:5]}{'...' if len(unexpected_missing) > 5 else ''}"
        )

    shared_cort_kw = {
        "data": cortical_data,
        "atlas": cortical_atlas,
        "vminmax": [vmin, vmax],
        "cmap": colormap,
        "bmesh": "midthickness",
        "figsize": (6, 6),
        "style": style,
        "display_type": "object",
    }

    all_arrs = []
    with tempfile.TemporaryDirectory() as temp_dir:
        for view in VIEWS:
            png = Path(temp_dir) / f"{view}.png"
            print(f"  Rendering cortical surface ({view})…")
            plotter = yab.plot_cortical(views=[view], **shared_cort_kw)
            plotter.screenshot(str(png), transparent_background=True, scale=5)
            plotter.close()
            all_arrs.append(trim_whitespace(crop_colorbar(imread(str(png)))))

    # Assemble figure with a wide colorbar and a title strip
    max_h_px = max(arr.shape[0] for arr in all_arrs)
    scale = 3.0 / max_h_px
    widths = [arr.shape[1] * scale for arr in all_arrs]
    heights = [arr.shape[0] * scale for arr in all_arrs]
    row_h = max(heights)
    gap_in = 0.25
    cbar_w = 1.2
    title_h = 0.9
    fig_w = sum(widths) + gap_in * (len(all_arrs) - 1) + cbar_w + gap_in
    fig_h = row_h + title_h

    fig = plt.figure(figsize=(fig_w, fig_h))
    x_cursor = 0.0

    for arr, w_in, h_in in zip(all_arrs, widths, heights):
        y_off = (row_h - h_in) / 2
        ax = fig.add_axes([x_cursor / fig_w, y_off / fig_h, w_in / fig_w, h_in / fig_h])
        ax.imshow(arr)
        ax.axis("off")
        x_cursor += w_in + gap_in

    cbar_ax = fig.add_axes([(x_cursor + 0.05) / fig_w, (row_h * 0.05) / fig_h, 0.16 / fig_w, (row_h * 0.9) / fig_h])
    sm = cm.ScalarMappable(cmap=colormap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(cbar_label, fontsize=20, labelpad=18)
    cbar.ax.tick_params(labelsize=18)
    cbar.ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=7))

    fig.text(0.01, (row_h + title_h * 0.45) / fig_h, title, fontsize=30, fontweight="bold", va="center", ha="left")

    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.3)
    print(f"  Saved: {out_file}")
    return fig

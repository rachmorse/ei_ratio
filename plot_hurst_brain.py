#!/usr/bin/env python3
import os
os.environ["VTK_DEFAULT_RENDER_WINDOW_BACKEND"] = "egl"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.image import imread
from pathlib import Path
# pip install git+https://github.com/teanijarv/yabplot.git
import yabplot as yab
import shutil

# Configure paths
ATLAS    = "schaefer400"  # Options: "schaefer400", "desikan_killiany"
SESSIONS = ["1"]          # Options: "1", "2"

BBHI_ROOT  = "/home/rachel/Desktop/"
OTHER_ROOT = "/home/jagust/rmorse/Desktop/"
ROOT = BBHI_ROOT if os.path.exists(BBHI_ROOT) else OTHER_ROOT

HURST_DIR  = Path(ROOT + "hurst_exponent/data/{atlas}/hurst_exponent/".format(atlas=ATLAS))
OUTPUT_DIR = Path(ROOT + "hurst_exponent/figures/")

# Maps config atlas names to yabplot atlas identifiers
ATLAS_YABPLOT = {
    "schaefer400":      "schaefer400",
    "desikan_killiany": "aparc",
}


# Helpers
def _trim_whitespace(img):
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
    return img[rmin:rmax + 1, cmin:cmax + 1]


def _crop_colorbar(img):
    """Remove the colorbar and tick labels from the bottom of image.

    Runs the tail->colorbar->gap->brain state machine repeatedly until stable,
    stripping each non-white band (tick labels, then colorbar bar) in turn.

    Args:
        img: HxWx3 or HxWx4 uint8 or float RGB(A)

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


def load_and_average_hurst(hurst_dir):
    """Gets the mean H across subjects.
    
    Args:
        hurst_dir: Directory containing per-subject *_hurst_results.csv files.
        
    Returns:
        1D numpy array of mean Hurst exponent per ROI.
    """
    files = sorted(Path(hurst_dir).glob("*_hurst_results.csv"))
    if not files:
        raise FileNotFoundError(f"No hurst result CSVs found in {hurst_dir}")
    all_H = [pd.read_csv(f, header=None).values.flatten() for f in files]
    print(f"  Averaging Hurst exponents across {len(all_H)} subjects.")
    return np.mean(all_H, axis=0)


# Main plot function
def plot_hurst_surface(
    hurst_dir,
    output_dir,
    vmin=None,
    vmax=None,
    cmap="plasma",
    cortical_atlas="schaefer400",
    style="glossy",
):
    """Plot mean Hurst exponent per ROI on the brain surface.

    Args:
        hurst_dir:      Directory containing per-subject *_hurst_results.csv files.
        output_dir:     Directory where the output PNG is saved.
        vmin/vmax:      Colormap range. Defaults to data min/max.
        cmap:           Matplotlib colormap name.
        cortical_atlas: yabplot atlas identifier.
        style:          yabplot rendering style.

    Returns:
        Matplotlib figure.
    """
    include_subcortical = (cortical_atlas == "aparc")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    temp_path = output_path / "temp_hurst"
    temp_path.mkdir(parents=True, exist_ok=True)

    # Build ROI name list in the same order NiftiLabelsMasker extracts them
    yab_cortical_regions   = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))
    yab_subcortical_regions = list(yab.get_atlas_regions(atlas="aseg", category="subcortical")) if include_subcortical else []
    roi_names = yab_cortical_regions + yab_subcortical_regions

    # Load data
    mean_H    = load_and_average_hurst(hurst_dir)
    roi_hurst = dict(zip(roi_names, mean_H))

    if vmin is None:
        vmin = float(mean_H.min())
    if vmax is None:
        vmax = float(mean_H.max())

    print(f"  Hurst range: {vmin:.3f} – {vmax:.3f}")

    colormap = cm.get_cmap(cmap)

    # Cortical rendering
    cortical_data = {r: roi_hurst[r] for r in yab_cortical_regions if r in roi_hurst}
    print(f"  {len(cortical_data)}/{len(yab_cortical_regions)} cortical regions mapped.")

    shared_cort_kw = dict(
        data=cortical_data,
        atlas=cortical_atlas,
        vminmax=[vmin, vmax],
        cmap=colormap,
        bmesh="midthickness",
        figsize=(600, 600),
        style=style,
        display_type="object",
    )

    views    = ["left_lateral", "left_medial", "right_medial", "right_lateral"]
    all_arrs = []

    for view in views:
        png = temp_path / f"hurst_{view}.png"
        print(f"  Rendering cortical surface ({view})…")
        plotter = yab.plot_cortical(views=[view], **shared_cort_kw)
        plotter.screenshot(str(png), transparent_background=True, scale=5)
        plotter.close()
        all_arrs.append(_trim_whitespace(_crop_colorbar(imread(str(png)))))

    # Subcortical rendering — DK atlas only
    if include_subcortical:
        subcortical_data = {r: roi_hurst[r] for r in yab_subcortical_regions if r in roi_hurst}
        print(f"  {len(subcortical_data)}/{len(yab_subcortical_regions)} subcortical regions mapped.")

        shared_sub_kw = dict(
            data=subcortical_data,
            atlas="aseg",
            vminmax=[vmin, vmax],
            cmap=colormap,
            figsize=(600, 600),
            style=style,
            bmesh_color="lightgray",
            bmesh_alpha=0.15,
            display_type="object",
        )

        for view in ["anterior", "superior"]:
            png = temp_path / f"hurst_subcortical_{view}.png"
            print(f"  Rendering subcortical ({view})…")
            plotter = yab.plot_subcortical(views=[view], **shared_sub_kw)
            plotter.screenshot(str(png), transparent_background=True, scale=5)
            plotter.close()
            all_arrs.append(_trim_whitespace(_crop_colorbar(imread(str(png)))))

    # Assemble figure
    max_h_px = max(arr.shape[0] for arr in all_arrs)
    scale    = 3.0 / max_h_px
    widths   = [arr.shape[1] * scale for arr in all_arrs]
    heights  = [arr.shape[0] * scale for arr in all_arrs]
    row_h    = max(heights)
    gap_in   = 0.25
    cbar_w   = 0.4
    fig_w    = sum(widths) + gap_in * (len(all_arrs) - 1) + cbar_w + gap_in

    fig      = plt.figure(figsize=(fig_w, row_h))
    x_cursor = 0.0

    for arr, w_in, h_in in zip(all_arrs, widths, heights):
        y_off = (row_h - h_in) / 2
        ax = fig.add_axes([
            x_cursor / fig_w,
            y_off    / row_h,
            w_in     / fig_w,
            h_in     / row_h,
        ])
        ax.imshow(arr)
        ax.axis("off")
        x_cursor += w_in + gap_in

    # Colorbar
    cbar_ax = fig.add_axes([
        (x_cursor + 0.05) / fig_w,
        0.15,
        (cbar_w * 0.3)   / fig_w,
        0.7,
    ])
    sm = cm.ScalarMappable(cmap=colormap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Hurst exponent (H)", fontsize=10)

    out_file = output_path / f"hurst_surface_{cortical_atlas}.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.1)
    print(f"  Saved: {out_file}")
    shutil.rmtree(temp_path)
    return fig


if __name__ == "__main__":
    plot_hurst_surface(
        hurst_dir=HURST_DIR,
        output_dir=OUTPUT_DIR,
        cortical_atlas=ATLAS_YABPLOT[ATLAS],
        cmap="RdBu_r",
        style="matte",
    )

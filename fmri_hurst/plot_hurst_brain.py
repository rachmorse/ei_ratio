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
ATLAS    = "schaefer100"        # Options: "schaefer100", "schaefer400", "desikan_killiany"
COHORTS  = ["adni"]          # Options: "bbhi", "bbhi senior", "adni", "bacs"
SESSIONS = ["1"]                     # Options: "1", "2"
VMIN     = 0.55                      # Set to None to use data min
VMAX     = 1.3                       # Set to None to use data max

BBHI_ROOT  = "/home/rachel/Desktop/"
OTHER_ROOT = "/home/jagust/rmorse/Desktop/"
ROOT = BBHI_ROOT if os.path.exists(BBHI_ROOT) else OTHER_ROOT

HURST_BASE_DIR = Path(ROOT + "hurst_exponent/data/{atlas}/mni_space/hurst_exponent/".format(atlas=ATLAS))
OUTPUT_DIR     = Path(ROOT + "hurst_exponent/figures/")

# Maps config atlas names to yabplot atlas identifiers
ATLAS_YABPLOT = {
    "schaefer100":      "schaefer100",
    "schaefer400":      "schaefer400",
    "desikan_killiany": "aparc",
}

# ROI names in the order NiftiLabelsMasker extracts them for the DK atlas
# used to match the values to yabplot's order
DK_ROI_ORDER = [
    "Left-Thalamus", "Left-Caudate", "Left-Putamen", "Left-Pallidum",
    "Left-Hippocampus", "Left-Amygdala", "Left-Accumbens-area",
    "Right-Thalamus", "Right-Caudate", "Right-Putamen", "Right-Pallidum",
    "Right-Hippocampus", "Right-Amygdala", "Right-Accumbens-area",
    "L_bankssts", "L_caudalanteriorcingulate", "L_caudalmiddlefrontal",
    "L_cuneus", "L_entorhinal", "L_fusiform",
    "L_inferiorparietal", "L_inferiortemporal", "L_isthmuscingulate",
    "L_lateraloccipital", "L_lateralorbitofrontal", "L_lingual",
    "L_medialorbitofrontal", "L_middletemporal", "L_parahippocampal",
    "L_paracentral", "L_parsopercularis", "L_parsorbitalis",
    "L_parstriangularis", "L_pericalcarine", "L_postcentral",
    "L_posteriorcingulate", "L_precentral", "L_precuneus",
    "L_rostralanteriorcingulate", "L_rostralmiddlefrontal", "L_superiorfrontal",
    "L_superiorparietal", "L_superiortemporal", "L_supramarginal",
    "L_frontalpole", "L_temporalpole", "L_transversetemporal", "L_insula",
    "R_bankssts", "R_caudalanteriorcingulate", "R_caudalmiddlefrontal",
    "R_cuneus", "R_entorhinal", "R_fusiform",
    "R_inferiorparietal", "R_inferiortemporal", "R_isthmuscingulate",
    "R_lateraloccipital", "R_lateralorbitofrontal", "R_lingual",
    "R_medialorbitofrontal", "R_middletemporal", "R_parahippocampal",
    "R_paracentral", "R_parsopercularis", "R_parsorbitalis",
    "R_parstriangularis", "R_pericalcarine", "R_postcentral",
    "R_posteriorcingulate", "R_precentral", "R_precuneus",
    "R_rostralanteriorcingulate", "R_rostralmiddlefrontal", "R_superiorfrontal",
    "R_superiorparietal", "R_superiortemporal", "R_supramarginal",
    "R_frontalpole", "R_temporalpole", "R_transversetemporal", "R_insula",
]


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

    Runs the tail-colorbar-gap-brain state machine repeatedly until stable,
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


def _matches_cohort(filepath, cohort):
    """Determine which cohort a given filepath belongs to.
    
    Args:
        filepath: Path to a file.
        cohort:   Cohort name to check against.
        
    Returns:
        bool: True if the file belongs to the specified cohort, False otherwise.
    """
    name = Path(filepath).name
    if cohort == "adni":
        return "_S_" in name
    elif cohort == "bacs":
        return name.startswith("B")
    elif cohort in ("bbhi", "bbhi senior"):
        import re
        m = re.match(r"sub-(\d+)", name)
        if not m:
            return False
        num = int(m.group(1))
        return (num > 6000) if cohort == "bbhi" else (num <= 6000)
    return False


def load_and_average_hurst(hurst_dir, cohorts, sessions=None):
    """Gets the mean H across subjects for the given cohort(s).

    Args:
        hurst_dir: Directory containing per-subject *_hurst_results.csv files.
        cohorts:   List of cohort names to include.
        sessions:  List of session strings (e.g. ["1", "2"]) to include. None includes all.

    Returns:
        1D numpy array of mean Hurst exponent per ROI.
    """
    # Gather files
    all_files = sorted(Path(hurst_dir).glob("*_hurst_results.csv"))
    files = [f for f in all_files if any(_matches_cohort(f, c) for c in cohorts)]

    # Filter by sessions
    if sessions is not None:
        files = [f for f in files if any(f"ses-0{s}" in f.stem for s in sessions)]

    # Check file existence
    if not files:
        raise FileNotFoundError(f"No hurst result CSVs found for cohorts {cohorts} in {hurst_dir}")
    
    # Load and make sure file lengths are consistent
    all_H = [pd.read_csv(f, header=None).values.flatten() for f in files]
    lengths = {len(h) for h in all_H}
    if len(lengths) > 1:
        raise ValueError(f"Hurst result files have inconsistent ROI counts: {lengths}. Check for mixed atlas versions.")
    
    print(f"  Averaging Hurst exponents across {len(all_H)} subjects ({', '.join(cohorts)}).")
    return np.mean(all_H, axis=0)


# Main plot function
def plot_hurst_surface(
    hurst_dir,
    output_dir,
    cohorts,
    sessions=None,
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
        sessions:       List of session strings (e.g. ["1"]) to include. None includes all.
        vmin/vmax:      Colormap range. Defaults to data min/max.
        cmap:           Matplotlib colormap name.
        cortical_atlas: yabplot atlas identifier.
        style:          yabplot rendering style.

    Returns:
        Matplotlib figure.
    """
    # Determine if subcortical regions should be included based on atlas choice
    include_subcortical = (cortical_atlas == "aparc")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    temp_path = output_path / "temp_hurst"
    temp_path.mkdir(parents=True, exist_ok=True)

    # Load ROI names from yabplot for the specified atlas
    yab_cortical_regions   = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))
    yab_subcortical_regions = list(yab.get_atlas_regions(atlas="aseg", category="subcortical")) if include_subcortical else []

    mean_H    = load_and_average_hurst(hurst_dir, cohorts, sessions=sessions)
    roi_names = DK_ROI_ORDER if include_subcortical else yab_cortical_regions
    roi_hurst = dict(zip(roi_names, mean_H))

    if vmin is None:
        vmin = float(mean_H.min())
    if vmax is None:
        vmax = float(mean_H.max())

    print(f"  Hurst range: {vmin:.3f} – {vmax:.3f}")

    colormap = plt.colormaps[cmap]

    # Corpus callosum is white matter — intentionally absent from H estimates
    CORTICAL_WM_EXCLUDED = {"L_corpuscallosum", "R_corpuscallosum"}

    # Cortical rendering
    cortical_data = {r: roi_hurst[r] for r in yab_cortical_regions if r in roi_hurst}
    print(f"  Cortical ROIs: {len(cortical_data)} mapped (corpus callosum excluded).")
    unexpected_missing = [r for r in yab_cortical_regions if r not in roi_hurst and r not in CORTICAL_WM_EXCLUDED]
    if unexpected_missing:
        raise ValueError(f"Cortical region name mismatch — {len(unexpected_missing)} unexpected regions not found: {unexpected_missing[:5]}{'...' if len(unexpected_missing) > 5 else ''}")

    shared_cort_kw = dict(
        data=cortical_data,
        atlas=cortical_atlas,
        vminmax=[vmin, vmax],
        cmap=colormap,
        bmesh="midthickness",
        figsize=(6, 6),
        style=style,
        display_type="object",
    )

    views    = ["left_lateral", "left_medial", "right_medial", "right_lateral"]
    all_arrs = []

    # Generate cortical views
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
        print(f"  Subcortical ROIs: {len(subcortical_data)} mapped.")
        if len(subcortical_data) != len(yab_subcortical_regions):
            missing = [r for r in yab_subcortical_regions if r not in roi_hurst]
            raise ValueError(f"Subcortical region name mismatch — {len(missing)} regions not found: {missing[:5]}{'...' if len(missing) > 5 else ''}")

        shared_sub_kw = dict(
            data=subcortical_data,
            atlas="aseg",
            vminmax=[vmin, vmax],
            cmap=colormap,
            figsize=(6, 6),
            style=style,
            bmesh_color="lightgray",
            bmesh_alpha=0.15,
            display_type="object",
        )

        for view in ["left_lateral", "superior", "right_lateral"]:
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

    cohort_label = "_".join(cohorts)
    out_file = output_path / f"hurst_surface_{cortical_atlas}_{cohort_label}.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.1)
    print(f"  Saved: {out_file}")
    shutil.rmtree(temp_path)
    return fig


if __name__ == "__main__":
    plot_hurst_surface(
        hurst_dir=HURST_BASE_DIR,
        output_dir=OUTPUT_DIR,
        cohorts=COHORTS,
        sessions=SESSIONS,
        vmin=VMIN,
        vmax=VMAX,
        cortical_atlas=ATLAS_YABPLOT[ATLAS],
        cmap="RdBu_r",
        style="matte",
    )

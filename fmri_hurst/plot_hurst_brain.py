import os
import re

os.environ["VTK_DEFAULT_RENDER_WINDOW_BACKEND"] = "egl"
import shutil
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import nibabel as nib
import numpy as np
import pandas as pd

# pip install git+https://github.com/teanijarv/yabplot.git as needed
import yabplot as yab
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.image import imread

# Configure paths
ATLAS:    Literal["desikan_killiany"] = "desikan_killiany"
COHORTS:  list[Literal["bbhi", "bbhi senior", "adni", "bacs"]] = ["bacs", "adni"]
SESSIONS: list[Literal["1", "2"]] = ["1"]
VMIN     = None                       # Set to None to use data min
VMAX     = None                       # Set to None to use data max
SUBCORT  = False                      # Set to False to render cortex only (DK atlas)
CMAP     = "coolwarm"                 # Colormap for the cortical and subcortical surfaces
STYLE    = "matte"                    # yabplot rendering style

BBHI_ROOT  = "/home/rachel/Desktop/"
OTHER_ROOT = "/home/jagust/rmorse/Desktop/"
ROOT = BBHI_ROOT if os.path.exists(BBHI_ROOT) else OTHER_ROOT

HURST_BASE_DIR = Path(ROOT + f"hurst_exponent/data/{ATLAS}/native_space/hurst_exponent/")
OUTPUT_DIR     = Path(ROOT + "hurst_exponent/figures/")

# Compiled dataset defining the final analysis cohort to restrict the group-mean
# surface figures to subjects with H, tau and amyloid
COMPILED_DATASET   = Path(ROOT + "hurst_exponent/data/compiled_dataset.csv")
COHORT_SAMPLE_VARS = ["hurst_meta_temporal_hemi", "suvr_meta_temporal", "amyloid_centiloids"]

# Import combat harmonized H. Set to None to average the per subject CSVs instead
HARMONIZED_DATASET = Path(ROOT + "hurst_exponent/data/compiled_dataset_combat.csv")

# Native DK reslice mask defining the ROI order of the CSVs
DK_ATLAS_FILE = str(next(Path(ROOT + "hurst_exponent/data/fmri/preproc")
                         .glob("*/*/struct_1/reslicedtorest_*_raparc+aseg.nii")))

# Maps config atlas names to yabplot atlas identifiers
ATLAS_YABPLOT = {
    "desikan_killiany": "aparc",
}

# DK cortical label offset - region name (LH = 1000+offset, RH = 2000+offset)
DK_LABEL_NAMES = {
    1: "bankssts",                 2: "caudalanteriorcingulate", 3: "caudalmiddlefrontal",
    4: "corpuscallosum",           5: "cuneus",                  6: "entorhinal",
    7: "fusiform",                 8: "inferiorparietal",        9: "inferiortemporal",
    10: "isthmuscingulate",        11: "lateraloccipital",       12: "lateralorbitofrontal",
    13: "lingual",                 14: "medialorbitofrontal",    15: "middletemporal",
    16: "parahippocampal",         17: "paracentral",            18: "parsopercularis",
    19: "parsorbitalis",           20: "parstriangularis",       21: "pericalcarine",
    22: "postcentral",             23: "posteriorcingulate",     24: "precentral",
    25: "precuneus",               26: "rostralanteriorcingulate", 27: "rostralmiddlefrontal",
    28: "superiorfrontal",         29: "superiorparietal",       30: "superiortemporal",
    31: "supramarginal",           32: "frontalpole",            33: "temporalpole",
    34: "transversetemporal",      35: "insula",
}

# aseg subcortical label: yabplot 'aseg' region name. These are the 14
# grey-matter ROIs extract_timeseries.py keeps alongside the cortical labels
DK_SUBCORTICAL_NAMES = {
    10: "Left-Thalamus",   11: "Left-Caudate",   12: "Left-Putamen",   13: "Left-Pallidum",
    17: "Left-Hippocampus", 18: "Left-Amygdala", 26: "Left-Accumbens-area",
    49: "Right-Thalamus",  50: "Right-Caudate",  51: "Right-Putamen",  52: "Right-Pallidum",
    53: "Right-Hippocampus", 54: "Right-Amygdala", 58: "Right-Accumbens-area",
}


def dk_roi_names(atlas_file: Path = DK_ATLAS_FILE, include_subcortical: bool = False) -> list:
    """DK ROI names in NiftiLabelsMasker (ascending-label) order.

    Reads the atlas so the returned names match the per-subject CSV column order.
    Corpus callosum is absent from the atlas, so 68 cortical names are returned.
    With include_subcortical, the 14 aseg grey-matter ROIs precede them in
    ascending-label order (labels 10-58 < cortical 1001+), giving 82 names.

    Args:
        atlas_file (Path): Path to the DK aparc+aseg atlas NIfTI.
        include_subcortical (bool): If True, prepend the 14 aseg subcortical ROIs.

    Returns:
        list: ROI names in CSV order.
    """
    atlas = nib.load(atlas_file).get_fdata().astype(int)
    names = []
    for lab in sorted(set(np.unique(atlas).tolist())):
        if include_subcortical and lab in DK_SUBCORTICAL_NAMES:
            names.append(DK_SUBCORTICAL_NAMES[lab])
        elif 1001 <= lab <= 1035:
            names.append(f"L_{DK_LABEL_NAMES[lab - 1000]}")
        elif 2001 <= lab <= 2035:
            names.append(f"R_{DK_LABEL_NAMES[lab - 2000]}")
    return names


# Helpers
def _trim_whitespace(img: np.ndarray) -> np.ndarray:
    """Crop whitespace from edges of a rendered brain image.

    Args:
        img (np.ndarray): HxWx3 or HxWx4 uint8 or float RGB(A) image array.

    Returns:
        np.ndarray: Cropped image array.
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


def _crop_colorbar(img: np.ndarray) -> np.ndarray:
    """Remove the colorbar and tick labels from the bottom of image.

    Runs the tail-colorbar-gap-brain state machine repeatedly until stable,
    stripping each non-white band (tick labels, then colorbar bar) in turn.

    Args:
        img (np.ndarray): HxWx3 or HxWx4 uint8 or float RGB(A)

    Returns:
        np.ndarray: Cropped image array.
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


def _matches_cohort(filepath: Path, cohort: str) -> bool:
    """Determine which cohort a given filepath belongs to.

    Args:
        filepath (Path): Path to a file.
        cohort (str): Cohort name to check against.

    Returns:
        bool: True if the file belongs to the specified cohort, False otherwise.
    """
    name = Path(filepath).name
    if cohort == "adni":
        return "_S_" in name or "-S-" in name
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


def final_cohort_ids(dataset_path: Path = COMPILED_DATASET,
                     sample_vars: list = COHORT_SAMPLE_VARS) -> set:
    """Subject IDs of the final analysis cohort: baseline subjects with all sample_vars present.

    Args:
        dataset_path (Path): Path to the compiled dataset CSV.
        sample_vars (list): Columns that must all be non-null (H, baseline tau and amyloid).

    Returns:
        set: Subject-id strings.
    """
    df = pd.read_csv(dataset_path)
    base = df[df["timepoint"] == 1].dropna(subset=list(sample_vars))
    return set(base["id"].astype(str))


def filter_files_to_cohort(files: list, keep_ids: set | None, label: str = "subjects") -> list:
    """Keeps only per-subject files whose subject ID is in keep_ids.

    IDs prefix the filename, so a file is kept when its name starts with '<id>_'.

    Args:
        files (list): Per-subject file paths.
        keep_ids (set | None): Allowed subject-id set. None keeps every file.
        label (str): Noun used in the printed drop report.

    Returns:
        list: The filtered list of files.
    """
    if keep_ids is None:
        return files
    kept = [f for f in files if any(Path(f).name.startswith(f"{sid}_") for sid in keep_ids)]
    dropped = len(files) - len(kept)
    if dropped:
        print(f"  Final-cohort filter: kept {len(kept)}, dropped {dropped} {label} not in cohort.")
    return kept


def load_and_average_hurst(hurst_dir: Path, cohorts: list, sessions: list | None = None,
                           keep_ids: set | None = None) -> tuple:
    """Gets the mean H across subjects for the given cohort(s).

    Args:
        hurst_dir (Path): Directory containing per-subject *_hurst_results.csv files.
        cohorts (list): List of cohort names to include.
        sessions (list | None): List of session strings (e.g. ["1", "2"]) to include. None includes all.
        keep_ids (set | None): Restrict to these subject IDs (final_cohort_ids). None keeps all.

    Returns:
        tuple: The 1D numpy array of mean Hurst exponent per ROI and the
            number of subjects averaged.
    """
    # Gather files
    all_files = sorted(Path(hurst_dir).glob("*_hurst_results.csv"))
    files = [f for f in all_files if any(_matches_cohort(f, c) for c in cohorts)]

    # Filter by sessions
    if sessions is not None:
        files = [f for f in files if any(f"ses-0{s}" in f.stem for s in sessions)]

    files = filter_files_to_cohort(files, keep_ids)

    # Check file existence
    if not files:
        raise FileNotFoundError(f"No hurst result CSVs found for cohorts {cohorts} in {hurst_dir}")

    # Load and make sure file lengths are consistent
    all_H = [pd.read_csv(f, header=None).values.flatten() for f in files]
    lengths = {len(h) for h in all_H}
    if len(lengths) > 1:
        raise ValueError(f"Hurst result files have inconsistent ROI counts: {lengths}. Check for mixed atlas versions.")

    print(f"  Averaging Hurst exponents across {len(all_H)} subjects ({', '.join(cohorts)}).")
    return np.nanmean(all_H, axis=0), len(all_H)


def load_harmonized_hurst(dataset_path: Path, cohorts: list, keep_ids: set | None = None) -> tuple:
    """Gets the mean harmonized (combat) H across subjects for the given cohort(s).

    Args:
        dataset_path (Path): Compiled dataset holding the harmonized hurst_dk columns.
        cohorts (list): List of cohort names to include.
        keep_ids (set | None): Restrict to these subject IDs. None keeps all.

    Returns:
        tuple: The 1D numpy array of mean Hurst exponent per ROI and the
            number of subjects averaged.
    """
    df = pd.read_csv(dataset_path, low_memory=False)
    df = df[(df["timepoint"] == 1) & df["cohort"].isin(cohorts)]
    if keep_ids is not None:
        df = df[df["id"].isin(keep_ids)]

    # The columns are numbered in the same ROI order as the per subject CSVs
    cols = sorted((c for c in df.columns if re.fullmatch(r"hurst_dk_\d+", c)),
                  key=lambda c: int(c.rsplit("_", 1)[1]))
    df = df.dropna(subset=cols)

    print(f"  Averaging harmonized Hurst exponents across {len(df)} subjects "
          f"({', '.join(cohorts)}).")
    return df[cols].mean().to_numpy(), len(df)


def plot_hurst_surface(
    hurst_dir: Path,
    output_dir: Path,
    cohorts: list,
    sessions: list | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = CMAP,
    cortical_atlas: str = "aparc",
    style: str = STYLE,
    include_subcortical: bool | None = None,
    keep_ids: set | None = None,
) -> plt.Figure:
    """Plot mean Hurst exponent per ROI on the brain surface.

    Args:
        hurst_dir (Path): Directory containing per-subject *_hurst_results.csv files.
        output_dir (Path): Directory where the output PNG is saved.
        sessions (list | None): List of session strings (e.g. ["1"]) to include. None includes all.
        vmin/vmax:      Colormap range. Defaults to the min/max of the rendered ROIs.
        cmap (str): Matplotlib colormap name.
        cortical_atlas (str): yabplot atlas identifier.
        style (str): yabplot rendering style.
        keep_ids (set | None): Restrict to these subject IDs (final_cohort_ids). None keeps all.

    Returns:
        plt.Figure: Matplotlib figure.
    """
    # DK data carries 14 subcortical ROIs ahead of the 68 cortical ones. Whether to
    # render them defaults to yes, but can be overridden to show cortex only
    is_dk = (cortical_atlas == "aparc")
    if include_subcortical is None:
        include_subcortical = is_dk

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    temp_path = output_path / "temp_hurst"
    temp_path.mkdir(parents=True, exist_ok=True)

    # Load ROI names from yabplot for the specified atlas
    yab_cortical_regions   = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))
    yab_subcortical_regions = list(yab.get_atlas_regions(atlas="aseg", category="subcortical")) if include_subcortical else []

    if HARMONIZED_DATASET is not None:
        mean_H, n_sub = load_harmonized_hurst(HARMONIZED_DATASET, cohorts, keep_ids=keep_ids)
    else:
        mean_H, n_sub = load_and_average_hurst(hurst_dir, cohorts, sessions=sessions,
                                               keep_ids=keep_ids)
    roi_names = dk_roi_names(include_subcortical=True) if is_dk else yab_cortical_regions
    roi_hurst = dict(zip(roi_names, mean_H))

    # Scale the colormap to only the ROIs rendered (allows subcortical exclusion)
    plotted_H = np.array([roi_hurst[r] for r in yab_cortical_regions + yab_subcortical_regions
                          if r in roi_hurst])

    if vmin is None:
        vmin = float(plotted_H.min())
    if vmax is None:
        vmax = float(plotted_H.max())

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

    shared_cort_kw = {
        "data":         cortical_data,
        "atlas":        cortical_atlas,
        "vminmax":      [vmin, vmax],
        "cmap":         colormap,
        "bmesh":        "midthickness",
        "figsize":      (6, 6),
        "style":        style,
        "display_type": "object",
    }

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

        shared_sub_kw = {
            "data":         subcortical_data,
            "atlas":        "aseg",
            "vminmax":      [vmin, vmax],
            "cmap":         colormap,
            "figsize":      (6, 6),
            "style":        style,
            "bmesh_color":  "lightgray",
            "bmesh_alpha":  0.15,
            "display_type": "object",
        }

        for view in ["left_lateral", "superior", "right_lateral"]:
            png = temp_path / f"hurst_subcortical_{view}.png"
            print(f"  Rendering subcortical ({view})…")
            plotter = yab.plot_subcortical(views=[view], **shared_sub_kw)
            plotter.screenshot(str(png), transparent_background=True, scale=5)
            plotter.close()
            all_arrs.append(_trim_whitespace(_crop_colorbar(imread(str(png)))))

    # Assemble figure with a wide colorbar and a title strip carrying the cohort and n
    max_h_px = max(arr.shape[0] for arr in all_arrs)
    scale    = 3.0 / max_h_px
    widths   = [arr.shape[1] * scale for arr in all_arrs]
    heights  = [arr.shape[0] * scale for arr in all_arrs]
    row_h    = max(heights)
    gap_in   = 0.25
    cbar_w   = 1.2
    title_h  = 0.9
    fig_w    = sum(widths) + gap_in * (len(all_arrs) - 1) + cbar_w + gap_in
    fig_h    = row_h + title_h

    fig      = plt.figure(figsize=(fig_w, fig_h))
    x_cursor = 0.0

    for arr, w_in, h_in in zip(all_arrs, widths, heights):
        y_off = (row_h - h_in) / 2
        ax = fig.add_axes([
            x_cursor / fig_w,
            y_off    / fig_h,
            w_in     / fig_w,
            h_in     / fig_h,
        ])
        ax.imshow(arr)
        ax.axis("off")
        x_cursor += w_in + gap_in

    # Colorbar
    cbar_ax = fig.add_axes([
        (x_cursor + 0.05)   / fig_w,
        (row_h * 0.05)      / fig_h,
        0.16                / fig_w,
        (row_h * 0.9)       / fig_h,
    ])
    sm = cm.ScalarMappable(cmap=colormap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Hurst\nexponent", fontsize=20, labelpad=18)
    cbar.ax.tick_params(labelsize=18)
    cbar.ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=7))

    fig.text(0.01, (row_h + title_h * 0.45) / fig_h,
             f"{' + '.join(c.upper() for c in cohorts)}  (n = {n_sub})",
             fontsize=30, fontweight="bold", va="center", ha="left")

    cohort_label = "_".join(cohorts)
    out_file = output_path / f"hurst_surface_{cortical_atlas}_{cohort_label}.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.3)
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
        cmap=CMAP,
        style=STYLE,
        include_subcortical=SUBCORT,
        keep_ids=final_cohort_ids(),
    )

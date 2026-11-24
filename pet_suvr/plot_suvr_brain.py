#!/usr/bin/env python3
import os
os.environ["VTK_DEFAULT_RENDER_WINDOW_BACKEND"] = "egl"
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize
from matplotlib.image import imread
from pathlib import Path
from typing import Literal
import yabplot as yab
import shutil

# Reuse shared config and helpers from the fMRI Hurst plotting script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fmri_hurst"))
from plot_hurst_brain import (
    ATLAS_YABPLOT,
    COMPILED_DATASET,
    DK_ATLAS_FILE,
    dk_roi_names,
    _trim_whitespace,
    _crop_colorbar,
    final_cohort_ids,
)

# Configure
ATLASES: list[Literal["desikan_killiany"]] = ["desikan_killiany"]
COHORTS: list[Literal["adni", "bacs"]] = ["bacs"]   # One figure per cohort, per atlas
SESSIONS = ["1"]                # Session 1 = PET closest to fMRI. 2, 3 = follow-ups
CHANGE   = True                # True: plot annual SUVR change. False: plot mean SUVR
VMIN     = None                 # Mean SUVR colorbar min. None uses the per-cohort data min
VMAX     = None                 # Mean SUVR colorbar max. None uses the per-cohort data max
VMIN_CHANGE = 0                 # Change colorbar min. 0 removes negatives, None uses data min
VMAX_CHANGE = None              # Change colorbar max. None uses the per-cohort data max
CMAP     = "OrRd"               # Colormap for the cortical surface and colorbar
SHARED_SCALE = False            # True: use one colorbar spanning every cohort

ROOT = "/home/jagust/rmorse/Desktop/"
OUTPUT_DIR    = Path(ROOT + "hurst_exponent/figures/")


def load_roi_means(cohorts: list[str], change: bool = False,
                   sessions: list[str] | None = None,
                   keep_ids: set[str] | None = None) -> tuple[np.ndarray, int]:
    """Averages SUVR or annual SUVR change per DK ROI from the compiled dataset.

    Reads the compiled dataset rather than the per-subject CSVs so the tau PET QC
    applies: partial pass ROIs are NaN and change is refitted on the surviving scans.

    Args:
        cohorts (list[str]): List of cohort names to include.
        change (bool): If True, average annual SUVR change. If False, average SUVR.
        sessions (list[str] | None): List of session strings (e.g. ["1"]).
            None includes all. Mean SUVR mode only.
        keep_ids (set[str] | None): Restrict to these subject IDs (final_cohort_ids).
            None keeps all.

    Returns:
        tuple[np.ndarray, int]: The 1D numpy array of the mean per ROI and the
            number of subjects (change) or subject-sessions (SUVR) with any ROI left.
    """
    df = pd.read_csv(COMPILED_DATASET, low_memory=False)
    df = df[df["cohort"].isin(cohorts)]
    if keep_ids is not None:
        df = df[df["id"].astype(str).isin(keep_ids)]

    # Change is repeated on every scan row, so keep one row per subject
    if change:
        df = df[df["timepoint"] == 1]
    elif sessions is not None:
        df = df[df["timepoint"].astype(str).isin(sessions)]

    prefix = "suvr_change_dk_" if change else "suvr_dk_"
    values = df[[c for c in df.columns if c.startswith(prefix)]].to_numpy(dtype=float)
    values = values[np.isfinite(values).any(axis=1)]
    label  = "annual change" if change else "SUVR"

    if not len(values):
        raise ValueError(f"No {label} found for cohorts {cohorts} in {COMPILED_DATASET}")

    # Partial passes leave NaN outside the meta temporal ROIs, so average per ROI
    mean_vals = np.nanmean(values, axis=0)
    print(f"  Averaging {label} across {len(values)} rows ({', '.join(cohorts)}).")
    print(f"  Mean {label}: {np.nanmean(mean_vals):.4f}, range: {np.nanmin(mean_vals):.4f}–{np.nanmax(mean_vals):.4f}")
    return mean_vals, len(values)


def plot_suvr_surface(
    output_dir: Path,
    cohorts: list[str],
    atlas: str = "desikan_killiany",
    sessions: list[str] | None = None,
    change: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = CMAP,
    style: str = "matte",
    keep_ids: set[str] | None = None,
) -> plt.Figure:
    """Plot mean SUVR or annual SUVR change per ROI on the cortical surface.

    Args:
        output_dir (Path): Directory where the output PNG is saved.
        cohorts (list[str]): List of cohort names to include.
        atlas (str): Atlas identifier ('desikan_killiany').
        sessions (list[str] | None): List of session strings (e.g. ["1"]).
            None includes all.
        change (bool): If True, plot annual SUVR change instead of mean SUVR.
        vmin (float | None): Colormap min. None uses the data min.
        vmax (float | None): Colormap max. None uses the data max.
        cmap (str): Matplotlib colormap name.
        style (str): yabplot rendering style.
        keep_ids (set[str] | None): Restrict to these subject IDs (final_cohort_ids).
            None keeps all.

    Returns:
        plt.Figure: Matplotlib figure.
    """
    cortical_atlas = ATLAS_YABPLOT[atlas]

    if atlas == "desikan_killiany":
        roi_names = dk_roi_names(DK_ATLAS_FILE)
    else:
        roi_names = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))

    mean_suvr, n_sub = load_roi_means(cohorts, change, sessions, keep_ids=keep_ids)

    colormap = plt.colormaps[cmap]

    # Default the colorbar to the data range (nan-safe) in both change and mean modes
    if vmin is None:
        vmin = float(np.nanmin(mean_suvr))
    if vmax is None:
        vmax = float(np.nanmax(mean_suvr))

    roi_suvr = dict(zip(roi_names, mean_suvr))

    print(f"  {'Change' if change else 'SUVR'} range: {vmin:.4f} – {vmax:.4f}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    temp_path = output_path / "temp_suvr"
    temp_path.mkdir(parents=True, exist_ok=True)
    yab_cortical_regions = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))

    cortical_wm_excluded = {"L_corpuscallosum", "R_corpuscallosum"}

    cortical_data = {r: roi_suvr[r] for r in yab_cortical_regions if r in roi_suvr}
    print(f"  Cortical ROIs: {len(cortical_data)} mapped.")
    unexpected_missing = [
        r for r in yab_cortical_regions
        if r not in roi_suvr and r not in cortical_wm_excluded
    ]
    if unexpected_missing:
        raise ValueError(
            f"Cortical region name mismatch — {len(unexpected_missing)} regions not found: "
            f"{unexpected_missing[:5]}{'...' if len(unexpected_missing) > 5 else ''}"
        )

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

    for view in views:
        png = temp_path / f"suvr_{view}.png"
        print(f"  Rendering cortical surface ({view})…")
        plotter = yab.plot_cortical(views=[view], **shared_cort_kw)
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

    cbar_ax = fig.add_axes([
        (x_cursor + 0.05)   / fig_w,
        (row_h * 0.05)      / fig_h,
        0.16                / fig_w,
        (row_h * 0.9)       / fig_h,
    ])
    sm = cm.ScalarMappable(cmap=colormap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Annual SUVR\nchange (/year)" if change else "SUVR",
                   fontsize=20, labelpad=18)
    cbar.ax.tick_params(labelsize=18)
    cbar.ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=7))

    fig.text(0.01, (row_h + title_h * 0.45) / fig_h,
             f"{' + '.join(c.upper() for c in cohorts)}  (n = {n_sub})",
             fontsize=30, fontweight="bold", va="center", ha="left")

    cohort_label = "_".join(cohorts)
    suffix   = "change" if change else "suvr"
    out_file = output_path / f"{suffix}_surface_{atlas}_{cohort_label}.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.3)
    print(f"  Saved: {out_file}")
    shutil.rmtree(temp_path)
    return fig


def shared_range(cohorts: list[str], change: bool = False,
                 sessions: list[str] | None = None,
                 keep_ids: set[str] | None = None) -> tuple[float, float]:
    """Combined (vmin, vmax) across cohorts, for a colorbar shared between cohort figures.

    Computes each cohort's mean map separately, then takes the lowest min and
    highest max across cohorts so every cohort figure shares one scale. Reads the
    same data as the figure being plotted, so change and mean SUVR are not mixed.

    Args:
        cohorts (list[str]): List of cohort names to span (e.g., ['adni', 'bacs']).
        change (bool): If True, span annual SUVR change. If False, span mean SUVR.
        sessions (list[str] | None): List of session strings (e.g. ["1"]).
            None includes all. Mean SUVR mode only.
        keep_ids (set[str] | None): Restrict to these subject IDs (final_cohort_ids).
            None keeps all.

    Returns:
        tuple[float, float]: (vmin, vmax) tuple.
    """
    vmins, vmaxs = [], []
    for cohort in cohorts:
        m, _ = load_roi_means([cohort], change, sessions, keep_ids=keep_ids)
        vmins.append(float(np.nanmin(m)))
        vmaxs.append(float(np.nanmax(m)))
    return min(vmins), max(vmaxs)


if __name__ == "__main__":
    keep_ids = final_cohort_ids()   # restrict every figure to the final analysis cohort

    # Take the colorbar limits belonging to the model being plotted
    vmin, vmax = (VMIN_CHANGE, VMAX_CHANGE) if CHANGE else (VMIN, VMAX)

    for atlas in ATLASES:
        # SHARED_SCALE takes the min/max across cohorts
        atlas_vmin, atlas_vmax = vmin, vmax
        if SHARED_SCALE and (vmin is None or vmax is None):
            span_vmin, span_vmax = shared_range(COHORTS, change=CHANGE,
                                                sessions=SESSIONS, keep_ids=keep_ids)
            atlas_vmin = span_vmin if vmin is None else vmin
            atlas_vmax = span_vmax if vmax is None else vmax

        for cohort in COHORTS:
            plot_suvr_surface(
                output_dir=OUTPUT_DIR,
                cohorts=[cohort],
                atlas=atlas,
                sessions=SESSIONS,
                change=CHANGE,
                vmin=atlas_vmin,
                vmax=atlas_vmax,
                cmap=CMAP,
                style="matte",
                keep_ids=keep_ids,
            )

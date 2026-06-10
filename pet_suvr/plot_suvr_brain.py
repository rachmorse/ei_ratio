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
import yabplot as yab
import shutil

# Configure
ATLAS    = "schaefer400"   # Options: "schaefer400", "desikan_killiany"
COHORTS  = ["adni"]             # Options: "adni", "bacs"
SESSIONS = ["1"]                # Session 1 = PET closest to fMRI; 2, 3 = follow-ups
CHANGE   = True                 # True: plot annual SUVR change; False: plot mean SUVR
VMIN     = None                  # Set to None to use data min  (mean SUVR mode)
VMAX     = None                  # Set to None to use data max  (mean SUVR mode)
VMIN_CHANGE = 0                 # Set to None to use data min  (change mode)
VMAX_CHANGE = None            # Set to None to use data max  (change mode)

ROOT = "/home/jagust/rmorse/Desktop/"
SUVR_BASE_DIR = Path(ROOT + "hurst_exponent/data/{atlas}/mni_space/suvr/")
OUTPUT_DIR    = Path(ROOT + "hurst_exponent/figures/")

# For desikan_killiany: petcore FTP CSV directories (one CSV per upload date)
# FTP is the only supported tracer for this path — use schaefer400 for other tracers
PETCORE_FTP_DIRS = {
    "bacs": Path("/home/jagust/petcore/squid_data_aggregator/bacs/csv_tracer_formatted/FTP"),
    "adni": Path("/home/jagust/petcore/squid_data_aggregator/adni/csv_tracer_formatted/TAU"),
}

ATLAS_YABPLOT = {
    "schaefer400":      "schaefer400",
    "desikan_killiany": "aparc",
}


# =============================================================================
# Helpers


def _trim_whitespace(img):
    """Crop whitespace from edges of a rendered brain image."""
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
    """Remove the colorbar and tick labels from the bottom of the image."""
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
    """Determine which cohort a given filepath belongs to."""
    name = Path(filepath).name
    if cohort == "adni":
        return "-S-" in name or "_S_" in name
    elif cohort == "bacs":
        return name.startswith("B")
    return False


# =============================================================================
# Data loaders


def load_and_average_change(suvr_dir, atlas, cohorts):
    """Loads and averages annual SUVR change per ROI from per-subject change CSVs.

    Change CSVs are single-row files produced by compute_suvr_change.py,
    saved as {subject}_{atlas}_suvr_change.csv in the suvr_dir root.

    Args:
        suvr_dir: Root suvr directory containing the change CSVs.
        atlas:    Atlas name (e.g., 'schaefer400', 'desikan_killiany').
        cohorts:  List of cohort names to include.

    Returns:
        1D numpy array of mean annual SUVR change per ROI.
    """
    files = [
        f for f in sorted(Path(suvr_dir).glob(f"*_{atlas}_suvr_change.csv"))
        if any(_matches_cohort(f, c) for c in cohorts)
    ]

    if not files:
        raise FileNotFoundError(
            f"No change CSVs found for cohorts {cohorts} in {suvr_dir}. "
            f"Run compute_suvr_change.py first."
        )

    all_change = [np.loadtxt(f, delimiter=",").flatten() for f in files]
    lengths = {len(c) for c in all_change}
    if len(lengths) > 1:
        raise ValueError(f"Change files have inconsistent ROI counts: {lengths}")

    # Use nanmean — individual change CSVs may have NaN for ROIs where the
    # petcore CSV had missing values at one or more timepoints
    mean_change = np.nanmean(all_change, axis=0)
    print(f"  Averaging annual change across {len(all_change)} subjects ({', '.join(cohorts)}).")
    print(f"  Mean change: {np.nanmean(mean_change):.4f}/yr, range: {np.nanmin(mean_change):.4f}–{np.nanmax(mean_change):.4f}/yr")
    return mean_change


def load_and_average_suvr_schaefer(suvr_dir, atlas, cohorts, sessions=None):
    """Loads and averages SUVR per ROI from per-subject CSVs (Schaefer atlas).

    Each CSV is a single-row file (1 × n_rois) produced by extract_suvr.py.

    Args:
        suvr_dir: Root suvr directory (contains ses-0N subdirectories).
        atlas:    Atlas name (e.g., 'schaefer400').
        cohorts:  List of cohort names to include.
        sessions: List of session strings (e.g. ["1", "2"]). None includes all.

    Returns:
        1D numpy array of mean SUVR per ROI.
    """
    all_files = []
    for ses_dir in sorted(Path(suvr_dir).glob("ses-0*")):
        ses = ses_dir.name.replace("ses-0", "")
        if sessions is not None and ses not in sessions:
            continue
        all_files.extend(sorted(ses_dir.glob(f"*_{atlas}_suvr.csv")))

    files = [f for f in all_files if any(_matches_cohort(f, c) for c in cohorts)]

    if not files:
        raise FileNotFoundError(
            f"No SUVR CSVs found for cohorts {cohorts} in {suvr_dir}"
        )

    all_suvr = [np.loadtxt(f, delimiter=",").flatten() for f in files]
    lengths = {len(s) for s in all_suvr}
    if len(lengths) > 1:
        raise ValueError(f"SUVR files have inconsistent ROI counts: {lengths}")

    mean_suvr = np.mean(all_suvr, axis=0)
    print(f"  Averaging SUVR across {len(all_suvr)} subject-sessions ({', '.join(cohorts)}).")
    print(f"  Mean SUVR: {mean_suvr.mean():.3f}, range: {mean_suvr.min():.3f}–{mean_suvr.max():.3f}")
    return mean_suvr


def _subjects_with_suvr(suvr_dir, atlas, cohorts, sessions=None):
    """Returns the set of subject IDs that have Schaefer SUVR CSVs on disk.

    Used to restrict the DK petcore data to the same subjects so both
    atlases average over the same population.

    Args:
        suvr_dir: Root suvr directory (contains ses-0N subdirectories).
        atlas:    Atlas name (e.g., 'schaefer400').
        cohorts:  List of cohort names to filter by.
        sessions: List of session strings to include. None includes all.

    Returns:
        Set of subject ID strings (e.g., {'B00-001', 'B00-002'}).
    """
    subjects = set()
    for ses_dir in sorted(Path(suvr_dir).glob("ses-0*")):
        ses = ses_dir.name.replace("ses-0", "")
        if sessions is not None and ses not in sessions:
            continue
        for f in ses_dir.glob(f"*_{atlas}_suvr.csv"):
            if any(_matches_cohort(f, c) for c in cohorts):
                # Filename: {subject}_ses-0{n}_{atlas}_suvr.csv
                subject = f.name.split("_ses-")[0]
                subjects.add(subject)
    return subjects


def load_and_average_suvr_dk(cohort, subjects=None):
    """Loads and averages cortical FTP SUVR per DK ROI from petcore aggregated CSVs.

    Reads the most recently dated FTP CSV from the petcore directory,
    filters rows by cohort and optionally by a subject allowlist, and maps
    CTX_LH/CTX_RH columns to yabplot names.

    Args:
        cohort:   Cohort name (e.g., 'bacs').
        subjects: Optional set of subject IDs to restrict to. If provided,
                  only rows whose LBLID is in this set are included — use this
                  to match the same population as the Schaefer SUVR data.

    Returns:
        Tuple of (roi_names, mean_suvr_array) for cortical regions only.
    """
    csv_dir = PETCORE_FTP_DIRS.get(cohort)
    if csv_dir is None or not csv_dir.exists():
        raise FileNotFoundError(
            f"No petcore FTP CSV directory configured for cohort='{cohort}'."
        )

    csvs = sorted(csv_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {csv_dir}")
    csv_path = csvs[-1]
    print(f"  Loading petcore CSV: {csv_path.name}")

    df = pd.read_csv(csv_path)

    subject_col = "PTID" if cohort == "adni" else "LBLID"

    if cohort == "bacs":
        df = df[df["LBLID"].str.startswith("B", na=False)]
    elif cohort == "adni":
        df = df[df["PTID"].str.contains("_S_", na=False)]

    if df.empty:
        raise ValueError(f"No rows matching cohort '{cohort}' in {csv_path.name}")

    print(f"  {len(df)} subject-scans in petcore for cohort '{cohort}'.")

    if subjects is not None:
        df = df[df[subject_col].isin(subjects)]
        print(f"  {len(df)} subject-scans after filtering to matched Schaefer subjects.")

    if df.empty:
        raise ValueError("No rows remain after filtering to matched subjects.")

    # Map CTX_LH/CTX_RH columns to yabplot cortical ROI names
    # CTX_LH_{REGION}_SUVR → L_{region.lower()}
    roi_means = {}
    for col in df.columns:
        if col.startswith("CTX_LH_") and col.endswith("_SUVR"):
            region = col[len("CTX_LH_"):-len("_SUVR")].lower()
            roi_means[f"L_{region}"] = df[col].mean()
        elif col.startswith("CTX_RH_") and col.endswith("_SUVR"):
            region = col[len("CTX_RH_"):-len("_SUVR")].lower()
            roi_means[f"R_{region}"] = df[col].mean()

    mean_suvr = np.array(list(roi_means.values()))
    print(f"  Mean SUVR: {mean_suvr.mean():.3f}, range: {mean_suvr.min():.3f}–{mean_suvr.max():.3f}")

    roi_names = list(roi_means.keys())
    return roi_names, mean_suvr


# =============================================================================
# Plot


def plot_suvr_surface(
    output_dir,
    cohorts,
    atlas="schaefer400",
    sessions=None,
    change=False,
    vmin=None,
    vmax=None,
    cmap="plasma",
    style="matte",
):
    """Plot mean SUVR or annual SUVR change per ROI on the cortical surface.

    Args:
        output_dir: Directory where the output PNG is saved.
        cohorts:    List of cohort names to include.
        atlas:      Atlas identifier ('schaefer400' or 'desikan_killiany').
        sessions:   List of session strings (e.g. ["1"]). None includes all.
        change:     If True, plot annual SUVR change (from compute_suvr_change.py
                    output) instead of mean SUVR.
        vmin/vmax:  Colormap range. Defaults to data min/max.
        cmap:       Matplotlib colormap name.
        style:      yabplot rendering style.

    Returns:
        Matplotlib figure.
    """
    cortical_atlas = ATLAS_YABPLOT[atlas]

    suvr_dir        = Path(str(SUVR_BASE_DIR).format(atlas=atlas))
    change_dir      = suvr_dir / "change"

    # Load data — either mean SUVR or annual change
    if change:
        mean_suvr = load_and_average_change(change_dir, atlas, cohorts)
        if atlas == "desikan_killiany":
            # Infer ROI order from the first change file found
            sample = sorted(change_dir.glob(f"*_{atlas}_suvr_change.csv"))[0]
            n_rois = np.loadtxt(sample, delimiter=",").flatten().shape[0]
            import re as _re
            roi_names = []
            for col in pd.read_csv(sorted(PETCORE_FTP_DIRS["bacs"].glob("*.csv"))[-1], nrows=0).columns:
                if col.startswith("CTX_LH_") and col.endswith("_SUVR"):
                    roi_names.append(f"L_{col[7:-5].lower()}")
                elif col.startswith("CTX_RH_") and col.endswith("_SUVR"):
                    roi_names.append(f"R_{col[7:-5].lower()}")
        else:
            roi_names = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))
    elif atlas == "desikan_killiany":
        # Restrict petcore data to subjects that have Schaefer SUVR files on disk
        schaefer_suvr_dir = Path(str(SUVR_BASE_DIR).format(atlas="schaefer400"))
        matched_subjects  = _subjects_with_suvr(schaefer_suvr_dir, "schaefer400", cohorts, sessions)
        print(f"  {len(matched_subjects)} subjects with Schaefer SUVR data found.")
        roi_names, mean_suvr = load_and_average_suvr_dk(cohorts[0], subjects=matched_subjects)
    else:
        mean_suvr = load_and_average_suvr_schaefer(suvr_dir, atlas, cohorts, sessions)
        roi_names = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))

    colormap = plt.colormaps[cmap]

    if change:
        # Clip negatives to 0 — negative tau change is noise, not biology.
        mean_suvr = np.clip(mean_suvr, 0, None)
        vmin      = 0
        if vmax is None:
            vmax = float(np.nanmax(mean_suvr))
    else:
        if vmin is None:
            vmin = float(mean_suvr.min())
        if vmax is None:
            vmax = float(mean_suvr.max())

    roi_suvr = dict(zip(roi_names, mean_suvr))

    print(f"  {'Change' if change else 'SUVR'} range: {vmin:.4f} – {vmax:.4f}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    temp_path = output_path / "temp_suvr"
    temp_path.mkdir(parents=True, exist_ok=True)
    yab_cortical_regions = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))

    CORTICAL_WM_EXCLUDED = {"L_corpuscallosum", "R_corpuscallosum"}

    cortical_data = {r: roi_suvr[r] for r in yab_cortical_regions if r in roi_suvr}
    print(f"  Cortical ROIs: {len(cortical_data)} mapped.")
    unexpected_missing = [
        r for r in yab_cortical_regions
        if r not in roi_suvr and r not in CORTICAL_WM_EXCLUDED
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

    cbar_ax = fig.add_axes([
        (x_cursor + 0.05) / fig_w,
        0.15,
        (cbar_w * 0.3)   / fig_w,
        0.7,
    ])
    sm = cm.ScalarMappable(cmap=colormap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Annual FTP SUVR change (/yr)" if change else "FTP SUVR", fontsize=10)

    cohort_label = "_".join(cohorts)
    suffix   = "change" if change else "suvr"
    out_file = output_path / f"{suffix}_surface_{atlas}_{cohort_label}.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.1)
    print(f"  Saved: {out_file}")
    shutil.rmtree(temp_path)
    return fig


if __name__ == "__main__":
    plot_suvr_surface(
        output_dir=OUTPUT_DIR,
        cohorts=COHORTS,
        atlas=ATLAS,
        sessions=SESSIONS,
        change=CHANGE,
        vmin=VMIN_CHANGE if CHANGE else VMIN,
        vmax=VMAX_CHANGE if CHANGE else VMAX,
        cmap="RdBu_r",
        style="matte",
    )

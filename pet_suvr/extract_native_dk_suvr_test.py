#!/usr/bin/env python3
"""TEST script to build native-space DK SUVR per-subject CSVs that mirror the
MNI-space files in data/desikan_killiany/mni_space/suvr/, then compute annual
SUVR change in BOTH spaces over the same subjects/sessions and plot each on
the cortical surface, so native-space change can be compared to MNI-space
change. Runs for BACS and ADNI and prints a comparison summary at the end.

Pipeline (per cohort):
  1. extract_native_suvr() — for each existing MNI per-subject DK file, find
     that subject+session's PET scan date (via the same
     get_subjects_with_pet_sessions() extract_suvr.py uses, so session numbers
     line up) and pull that scan's row from the native petcore CSV, written in
     ascending DK-label order (the NiftiLabelsMasker order the MNI files use).
  2. compute_matched_change() — OLS slope of SUVR ~ time per ROI per subject, for
     native AND MNI over the *same* sessions (logic from compute_suvr_change.py).
  3. collect_timepoint_one_suvr() — gather timepoint one SUVR for native AND MNI 
     within the same subjects (the PET scan closest to the fMRI).
  4. plot_surface() — average across subjects and plot each space on the
     surface, for BOTH annual change and session 1 SUVR (logic from
     plot_suvr_brain.py).

Both metrics print a native-vs-MNI summary table at the end.

All outputs go under tmp/native_dk_suvr/:
  ses-0N/<subject>_ses-0N_desikan_killiany_suvr.csv          — per-session native SUVR
  change/<subject>_desikan_killiany_suvr_change.csv          — native annual change
  change_mni/<subject>_desikan_killiany_suvr_change.csv      — MNI annual change (matched in subs and ses)
  change_surface_desikan_killiany_<cohort>_<space>.png       — change surface plot per cohort/space
  suvr_surface_desikan_killiany_<cohort>_<space>.png         — session 1 surface plot per cohort/space
"""

import os
os.environ["VTK_DEFAULT_RENDER_WINDOW_BACKEND"] = "egl"

import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.image import imread
import shutil
import yabplot as yab

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fmri_hurst"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preproc_fmri"))
from find_subjects_to_process import get_subjects_with_pet_sessions
from compute_suvr_change import _compute_annual_change
from plot_hurst_brain import DK_LABEL_NAMES, _trim_whitespace, _crop_colorbar

# Configure
COHORTS        = ["bacs", "adni"]
PLOT           = True        # plot brain surfaces, disable with --no-plot for a fast run
THRESHOLD_DAYS = 180         # must match extract_suvr.py MATCH_THRESHOLD so sessions align
ATLAS_NAME     = "desikan_killiany"
CORTICAL_ATLAS = "aparc"     # yabplot surface atlas name
CHANGE_CMAP    = "coolwarm"    # colormap for annual SUVR change surfaces
TP1_CMAP       = "Spectral_r"   # colormap for timepoint 1 SUVR surfaces

ROOT         = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
ATLAS_FILE   = ROOT / "atlases" / "MNI152_DesikanKilliany_aparc+aseg_1mm.nii"
MNI_SUVR_DIR = ROOT / "data" / "desikan_killiany" / "mni_space" / "suvr"
OUT_DIR      = ROOT / "tmp" / "native_dk_suvr"
CHANGE_DIRS  = {"native": OUT_DIR / "change", "mni": OUT_DIR / "change_mni"}
SUVR_DIRS    = {"native": OUT_DIR, "mni": MNI_SUVR_DIR}

# BACS uses FTP, ADNI uses TAU
PETCORE_DIRS = {
    "bacs": Path("/home/jagust/petcore/squid_data_aggregator/bacs/csv_tracer_formatted/FTP"),
    "adni": Path("/home/jagust/petcore/squid_data_aggregator/adni/csv_tracer_formatted/TAU"),
}
SUBJECT_COL = {"bacs": "LBLID", "adni": "PTID"}


def _cohort_of(subject_or_name):
    """Returns 'bacs'/'adni' for a subject id or filename (BACS starts with B)."""
    name = str(subject_or_name)
    if name.startswith("B"):
        return "bacs"
    if "_S_" in name or "-S-" in name:
        return "adni"
    return None


def _suvr_path(space, subject, ses_num):
    """Returns the path to a SUVR CSV file for a given space, subject, and session.
    
    Args:
        space: The space of the SUVR file (e.g., 'native', 'mni').
        subject: The subject ID.
        ses_num: The session number.

    Returns:
        The path to the SUVR CSV file.
    """
    return SUVR_DIRS[space] / f"ses-0{ses_num}" / f"{subject}_ses-0{ses_num}_{ATLAS_NAME}_suvr.csv"


def dk_label_order():
    """Returns parallel lists (labels, petcore_columns, roi_names) in masker order.
    To resolve different label orders between the native and MNI spaces.
    
    Returns:
        A tuple of three lists: (labels, petcore_columns, roi_names).
    """
    atlas = nib.load(ATLAS_FILE).get_fdata().astype(int)
    present = set(np.unique(atlas).tolist())
    labels, columns, roi_names = [], [], []
    for lab in sorted(present):
        if 1001 <= lab <= 1035:
            hemi, side, offset = "LH", "L", lab - 1000
        elif 2001 <= lab <= 2035:
            hemi, side, offset = "RH", "R", lab - 2000
        else:
            continue
        name = DK_LABEL_NAMES[offset]
        labels.append(lab)
        columns.append(f"CTX_{hemi}_{name.upper()}_SUVR")
        roi_names.append(f"{side}_{name}")

    print(f"  DK label order ({len(labels)} ROIs, showing first 5):")
    for lab, col, roi in zip(labels[:5], columns[:5], roi_names[:5]):
        print(f"    {lab:>5}  {col:<40}  {roi}")

    return labels, columns, roi_names


def load_native_csv(cohort):
    """Loads a cohort's native petcore CSV with a normalized 'SUBJ' id column.
    
    Args:
        cohort: The cohort name (e.g., 'adni', 'bacs').

    Returns:
        A pandas DataFrame with the native petcore data.
    """
    csv_dir = PETCORE_DIRS[cohort]
    csvs = sorted(csv_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSVs in {csv_dir}")
    csv_path = csvs[-1]
    print(f"  Native petcore CSV ({cohort}): {csv_path.name}")
    df = pd.read_csv(csv_path)

    print(f"    Rows in raw CSV: {len(df)}")

    subj = df[SUBJECT_COL[cohort]].astype(str)
    if cohort == "bacs":
        df = df[subj.str.startswith("B", na=False)].copy()
        df["SUBJ"] = df[SUBJECT_COL[cohort]].astype(str)
    else:  # adni
        df = df[subj.str.contains("-S-|_S_", na=False, regex=True)].copy()
        df["SUBJ"] = df[SUBJECT_COL[cohort]].astype(str).str.replace("-", "_", regex=False)

    print(f"    Rows after {cohort} subject filter: {len(df)} "
          f"({df['SUBJ'].nunique()} unique subjects)")

    df["SCANDATE"] = pd.to_datetime(df["SCANDATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    print(f"    Sample SUBJ/SCANDATE: "
          f"{list(df[['SUBJ', 'SCANDATE']].head(3).itertuples(index=False, name=None))}")
    return df


# =============================================================================
# 1. Extract native per-subject SUVR


def extract_native_suvr(cohort, columns):
    """Writes native per-subject DK SUVR CSVs mirroring this cohort's MNI files.
    
    Args:
        cohort:   Cohort name (e.g., 'adni', 'bacs').
        columns:  List of column names to extract from the native CSV.
    
    Returns:
        The number of native per-subject CSVs written.
    """
    df = load_native_csv(cohort)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Native CSV ({cohort}) missing columns: {missing[:5]}...")

    # (subject, ses_num) -> 'YYYY-MM-DD', from the same source extract_suvr.py uses
    ses_date = {}
    for subject, sessions in get_subjects_with_pet_sessions(cohort, THRESHOLD_DAYS):
        for ses_num, pet_date, _pet_path in sessions:
            ses_date[(subject, ses_num)] = pet_date.strftime("%Y-%m-%d")

    native_by_scan = {(r.SUBJ, r.SCANDATE): r for r in df.itertuples(index=False)}

    mni_files = [f for f in sorted(MNI_SUVR_DIR.glob("ses-0*/*_desikan_killiany_suvr.csv"))
                 if _cohort_of(f.name) == cohort]
    print(f"  MNI per-subject DK files ({cohort}): {len(mni_files)}")

    written, no_date, no_scan = 0, [], []
    for mni_path in mni_files:
        subject = mni_path.name.split("_ses-")[0]
        ses_num = int(mni_path.parent.name.replace("ses-0", ""))

        date = ses_date.get((subject, ses_num))
        if date is None:
            no_date.append((subject, ses_num))
            continue
        row = native_by_scan.get((subject, date))
        if row is None:
            no_scan.append((subject, ses_num, date))
            continue

        vec = np.array([getattr(row, c) for c in columns], dtype=float)
        out_subdir = OUT_DIR / f"ses-0{ses_num}"
        out_subdir.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_subdir / mni_path.name, vec.reshape(1, -1), delimiter=",")
        written += 1

    print(f"  Wrote {written} native per-subject CSVs ({cohort}).")
    if no_date:
        print(f"    {len(no_date)} skipped (no matched PET session): {no_date[:3]}")
    if no_scan:
        print(f"    {len(no_scan)} skipped (scan date not in native CSV): {no_scan[:3]}")
    return written


# =============================================================================
# 2. Compute annual change — native and MNI over the SAME sessions


def compute_matched_change(cohort):
    """Computes per-subject annual change for native + MNI over identical sessions.

    A session is included only if a native SUVR file exists for it. This
    makes native vs MNI a like-for-like comparison on the same timepoints.

    Args:
        cohort: Cohort name (e.g., 'adni', 'bacs').

    Returns:
        tuple (changes, followup_years):
          changes        — dict {space: {subject: change_vector}}.
          followup_years — dict {subject: years from baseline to last session}.
    """
    for d in CHANGE_DIRS.values():
        d.mkdir(parents=True, exist_ok=True)

    changes = {"native": {}, "mni": {}}
    followup_years = {}
    for subject, sessions in get_subjects_with_pet_sessions(cohort, THRESHOLD_DAYS):
        baseline_date = sessions[0][1]
        incl = [(s, d) for s, d, _ in sessions if _suvr_path("native", subject, s).exists()]
        if len(incl) < 2:
            continue

        times = np.array([(d - baseline_date).days / 365.25 for _, d in incl])
        followup_years[subject] = float(times.max())
        for space in ("native", "mni"):
            suvr = np.array([np.loadtxt(_suvr_path(space, subject, s), delimiter=",").flatten()
                             for s, _ in incl])
            change = _compute_annual_change(times, suvr)
            np.savetxt(CHANGE_DIRS[space] / f"{subject}_{ATLAS_NAME}_suvr_change.csv",
                       change.reshape(1, -1), delimiter=",")
            changes[space][subject] = change

    print(f"  Computed matched change for {len(changes['native'])} {cohort} subjects "
          f"(>=2 sessions, native+MNI).")
    return changes, followup_years


def average_change(change_dict):
    """Compute nanmean per ROI across subjects.
    
    Args:
        change_dict: A dictionary mapping space names to dictionaries of subject changes.

    Returns:
        A tuple of (mean_vector, n_subjects).
    """
    stack = np.vstack(list(change_dict.values()))
    return np.nanmean(stack, axis=0), len(change_dict)


def collect_timepoint_one_suvr(cohort):
    """Collects session 1 SUVR for native + MNI over matched subjects.

    Session 1 is the PET scan closest to the fMRI date. A subject is included
    only if BOTH the native and MNI session 1 SUVR files exist, so native vs MNI
    is a like-for-like comparison on the same scans.

    Args:
        cohort: Cohort name (e.g., 'adni', 'bacs').

    Returns:
        dict {space: {subject: suvr_vector}}.
    """
    suvr = {"native": {}, "mni": {}}
    for subject, sessions in get_subjects_with_pet_sessions(cohort, THRESHOLD_DAYS):
        ses_num = sessions[0][0]  # session 1 = PET closest to fMRI (timepoint one)
        paths = {sp: _suvr_path(sp, subject, ses_num) for sp in ("native", "mni")}
        if not all(p.exists() for p in paths.values()):
            continue
        for space, path in paths.items():
            suvr[space][subject] = np.loadtxt(path, delimiter=",").flatten()

    print(f"  Collected session 1 SUVR for {len(suvr['native'])} {cohort} subjects "
          f"(native+MNI session 1).")
    return suvr


def summarize_spaces(cohort, data, roi_names, metric, value_label, cmap,
                     clip_for_scale=False, files_native=None, followup_years=None):
    """Averages each space, plots both, and returns native-vs-MNI summary rows.

    Args:
        cohort:         Cohort name.
        data:           {space: {subject: vector}} for 'native' and 'mni'.
        roi_names:      Per-ROI names in CSV order.
        metric:         Short tag for filenames ('change' or 'suvr').
        value_label:    Colorbar label base.
        cmap:           Colormap name.
        clip_for_scale: If True, derive the shared color scale from clipped values.
        files_native:   Optional override for the native 'Files' count.
        followup_years: Optional {subject: follow-up years}; its mean is added to
                        each row as 'followup' (e.g. for the annual change table).

    Returns:
        List of summary row dicts (one per space).
    """
    means = {sp: average_change(data[sp]) for sp in ("native", "mni")}
    mean_followup = (float(np.mean(list(followup_years.values())))
                     if followup_years else None)

    # Shared color scale across spaces so the two brains are visually comparable
    if clip_for_scale:
        vmax = max(float(np.nanmax(np.clip(m, 0, None))) for m, _ in means.values())
        vmin = min(float(np.nanmin(np.clip(m, None, 0))) for m, _ in means.values())
    else:
        vmax = max(float(np.nanmax(m)) for m, _ in means.values())
        vmin = min(float(np.nanmin(m)) for m, _ in means.values())

    # Per-ROI Pearson r between native and MNI mean maps (spatial agreement)
    nat_mean, mni_mean = means["native"][0], means["mni"][0]
    valid = np.isfinite(nat_mean) & np.isfinite(mni_mean)
    r_nat_mni = float(np.corrcoef(nat_mean[valid], mni_mean[valid])[0, 1])

    rows = []
    for space in ("native", "mni"):
        mean_vals, n_subj = means[space]
        if PLOT:
            figure = plot_surface(cohort, space, roi_names, mean_vals,
                                  output_dir=OUT_DIR, metric=metric,
                                  value_label=value_label, cmap=cmap,
                                  vmax=vmax, vmin=vmin).name
        else:
            figure = "(not plotted)"
        rows.append({
            "cohort": cohort, "space": space,
            "files": files_native if (space == "native" and files_native is not None)
                     else len(data[space]),
            "subjects": n_subj,
            "followup": mean_followup,
            "mean": float(np.nanmean(mean_vals)),
            "min": float(np.nanmin(mean_vals)),
            "max": float(np.nanmax(mean_vals)),
            "r": r_nat_mni,
            "figure": figure,
        })
    return rows


# =============================================================================
# 3. Plot the cortical surface change


def plot_surface(cohort, space, roi_names, values, output_dir, metric="change",
                 value_label="Annual SUVR change (/yr)", vmax=None, vmin=None,
                 cmap="RdBu_r", style="matte"):
    """Plot a mean per-ROI map (annual change or session 1 SUVR) on the DK surface.

    Args:
        cohort: Cohort name (e.g., 'adni', 'bacs').
        space: Space name (e.g., 'native', 'mni').
        roi_names: List of ROI names.
        values: Array of per-ROI values to plot.
        output_dir: Directory to save the output.
        metric: Short metric tag used in the filename ('change' or 'suvr').
        value_label: Colorbar label (space/cohort are appended automatically).
        vmax: Maximum value for the colorbar.
        vmin: Minimum value for the colorbar.
        cmap: Colormap to use.
        style: Style for the plot.

    Returns:
        Path to the saved figure.
    """
    if vmin is None:
        vmin = float(np.nanmin(values))
    if vmax is None:
        vmax = float(np.nanmax(values))
    print(f"  [{space}] {metric} range plotted: {vmin:.4f} – {vmax:.4f}")

    roi_change = dict(zip(roi_names, values))
    colormap = plt.colormaps[cmap]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    temp_path = output_path / f"temp_{metric}_{cohort}_{space}"
    temp_path.mkdir(parents=True, exist_ok=True)

    yab_cortical = list(yab.get_atlas_regions(atlas=CORTICAL_ATLAS, category="cortical"))
    CORTICAL_WM_EXCLUDED = {"L_corpuscallosum", "R_corpuscallosum"}
    cortical_data = {r: roi_change[r] for r in yab_cortical if r in roi_change}
    missing = [r for r in yab_cortical if r not in roi_change and r not in CORTICAL_WM_EXCLUDED]
    if missing:
        raise ValueError(f"Region name mismatch — {len(missing)} not found: {missing[:5]}")

    shared_kw = dict(
        data=cortical_data, atlas=CORTICAL_ATLAS, vminmax=[vmin, vmax],
        cmap=colormap, bmesh="midthickness", figsize=(6, 6),
        style=style, display_type="object",
    )

    views = ["left_lateral", "left_medial", "right_medial", "right_lateral"]
    all_arrs = []
    for view in views:
        png = temp_path / f"change_{view}.png"
        plotter = yab.plot_cortical(views=[view], **shared_kw)
        plotter.screenshot(str(png), transparent_background=True, scale=5)
        plotter.close()
        all_arrs.append(_trim_whitespace(_crop_colorbar(imread(str(png)))))

    max_h_px = max(a.shape[0] for a in all_arrs)
    scale = 3.0 / max_h_px
    widths = [a.shape[1] * scale for a in all_arrs]
    heights = [a.shape[0] * scale for a in all_arrs]
    row_h = max(heights)
    gap_in, cbar_w = 0.25, 0.4
    fig_w = sum(widths) + gap_in * (len(all_arrs) - 1) + cbar_w + gap_in

    fig = plt.figure(figsize=(fig_w, row_h))
    x = 0.0
    for arr, w_in, h_in in zip(all_arrs, widths, heights):
        ax = fig.add_axes([x / fig_w, (row_h - h_in) / 2 / row_h, w_in / fig_w, h_in / row_h])
        ax.imshow(arr)
        ax.axis("off")
        x += w_in + gap_in

    cbar_ax = fig.add_axes([(x + 0.05) / fig_w, 0.15, (cbar_w * 0.3) / fig_w, 0.7])
    sm = cm.ScalarMappable(cmap=colormap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax).set_label(
        f"{value_label} — {space} space ({cohort})", fontsize=10)

    out_file = output_path / f"{metric}_surface_{ATLAS_NAME}_{cohort}_{space}.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    shutil.rmtree(temp_path)
    return out_file


def print_summary(rows, title, mean_label, unit="", signed=True):
    """Prints a native-vs-MNI comparison table.

    r(nat,mni) is the per-ROI Pearson correlation between the native and MNI mean
    maps (spatial agreement); it is identical for a cohort's two rows.

    Args:
        rows:       Summary row dicts (cohort, space, files, subjects, mean, min, max, r, figure).
        title:      Table title.
        mean_label: Header for the mean column (e.g. 'Mean change', 'Mean SUVR').
        unit:       Unit suffix appended to the value/range columns (e.g. '/yr').
        signed:     If True, show explicit +/- signs (useful for change values).
    """
    show_followup = any(r.get("followup") is not None for r in rows)
    fu_hdr = f"{'Follow-up':>10} " if show_followup else ""
    hdr = (f"{'Cohort':<7} {'Space':<7} {'Files':>6} {'Subjects':>9} {fu_hdr}{mean_label:>14} "
           f"{'Range':>24} {'r(nat,mni)':>11}  Figure")
    width = len(hdr)
    print("\n" + "=" * width)
    print(title)
    print("=" * width)
    print(hdr)
    print("-" * width)
    for r in rows:
        if signed:
            mean_s = f"{r['mean']:+.4f}{unit}"
            rng = f"[{r['min']:+.4f}, {r['max']:+.4f}]{unit}"
        else:
            mean_s = f"{r['mean']:.4f}{unit}"
            rng = f"[{r['min']:.4f}, {r['max']:.4f}]{unit}"
        fu_s = (f"{r['followup']:>9.2f}y " if show_followup and r.get("followup") is not None
                else (f"{'':>10} " if show_followup else ""))
        print(f"{r['cohort']:<7} {r['space']:<7} {r['files']:>6} {r['subjects']:>9} {fu_s}"
              f"{mean_s:>14} {rng:>24} {r['r']:>11.3f}  {r['figure']}")
    print("=" * width)


def main():
    labels, columns, roi_names = dk_label_order()
    print(f"DK cortical ROIs: {len(labels)} (ascending label order)\n")

    change_summary = []
    tp1_summary = []
    for cohort in COHORTS:
        print(f"##### {cohort.upper()} #####")
        print("=== 1. Extract native per-subject SUVR ===")
        n_native = extract_native_suvr(cohort, columns)
        if n_native == 0:
            print(f"  No native files for {cohort}; skipping.\n")
            continue

        print("=== 2. Compute matched change (native + MNI) ===")
        changes, followup_years = compute_matched_change(cohort)
        if changes["native"]:
            print(f"=== 3. {'Render change surfaces' if PLOT else 'Summarize change (plotting skipped)'} ===")
            change_summary += summarize_spaces(
                cohort, changes, roi_names, metric="change",
                value_label="Annual SUVR change (/yr)", cmap=CHANGE_CMAP,
                clip_for_scale=True, files_native=n_native,
                followup_years=followup_years)
        else:
            print(f"  No {cohort} subjects with >=2 sessions; skipping change plots.")

        print("=== 4. Collect session 1 SUVR (native + MNI) ===")
        tp1 = collect_timepoint_one_suvr(cohort)
        if tp1["native"]:
            print(f"=== 5. {'Render session 1 surfaces' if PLOT else 'Summarize session 1 SUVR (plotting skipped)'} ===")
            tp1_summary += summarize_spaces(
                cohort, tp1, roi_names, metric="suvr",
                value_label="FTP SUVR (timepoint 1)", cmap=TP1_CMAP)
        else:
            print(f"  No {cohort} subjects with session 1 SUVR; skipping SUVR plots.")
        print()

    print_summary(
        change_summary,
        title="Summary — annual DK SUVR change, native vs MNI space (matched subjects/sessions)",
        mean_label="Mean change", unit="/yr", signed=True)
    print_summary(
        tp1_summary,
        title="Summary — session 1 DK SUVR, native vs MNI space (matched subjects, session 1)",
        mean_label="Mean SUVR", unit="", signed=False)


if __name__ == "__main__":
    if "--no-plot" in sys.argv:
        PLOT = False
        print("Plotting disabled (--no-plot): running extract + compute + summary only.\n")
    main()

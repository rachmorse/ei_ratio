"""Manual QC for BOLD-to-T1 coregistration in the native rsfMRI pipeline.

Saves a 3-pane PNG per subject: the coregistered mean BOLD (grey) with two T1
contours -- a green head outline and a red cortical gray-matter surface -- then 
opens it and prompts for a rating. Ratings append to a CSV with already-rated
subjects skipped.

The PNG reports FD and the BBR coregistration min-cost, and flags subjects with
min-cost > 0.5 or FD > 0.5mm in >30% of volumes; flags must be acknowledged
before rating. Rate "borderline" when the 4D series needs a direct look.

Inputs per subject (from run_preproc.py), in <WORK_DIR>/<cohort>/<subject>/struct_1/:
    <subject>_rnu.nii    native T1 (head)     c1/c2<subject>_rnu.nii   gray/white matter
    <COREG_PREFIX[cohort]><subject>_meanFunc_rest.nii                  coregistered mean BOLD

Usage:
    python coreg_qc.py [<subject_id> | bacs | adni] [--render-only]
"""

import argparse
import csv
import subprocess
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy import ndimage

# --- Paths -----------------------------------------------------------------
REPO = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
SUBS_CSV = REPO / "preproc_fmri" / "subjects_to_process.csv"
WORK_DIR = REPO / "data" / "fmri" / "preproc"
OUTPUT_DIR = WORK_DIR / "qc_coreg"               # PNGs land here
RATINGS_CSV = OUTPUT_DIR / "coreg_qc_ratings.csv"

# --- Input file naming -----------------------------------------------------
GM_PREFIX = "c1"                                  # SPM class 1 = gray matter
WM_PREFIX = "c2"                                  # SPM class 2 = white matter
STRUCT_SUFFIX = "_rnu.nii"                        # T1; segmentations share the name
MEANFUNC_SUFFIX = "_meanFunc_rest.nii"
# Coregistered mean func prefix (BACS adds slice-timing 'a', ADNI skips it).
COREG_PREFIX = {"bacs": "craf", "adni": "crf"}
RP_PREFIX = "rp_4D_"             # SPM motion params: rp_4D_<COREG_PREFIX><subject>.txt

# --- Framewise displacement (Power 2012, from SPM rp_*.txt) ----------------
FD_THRESHOLD_MM = 0.5           # per-volume FD treated as high motion
FD_ROTATION_RADIUS_MM = 50.0    # head-sphere radius: rotations (rad) -> mm
FD_FLAG_PCT = 30.0              # % high-motion volumes that turns the label red

# --- BBR coregistration min-cost (logged by run_preproc.py) ----------------
BBR_MINCOST_SUFFIX = "_bbr_mincost.txt"   # <COREG_PREFIX><subject>_bbr_mincost.txt
BBR_MINCOST_FLAG = 0.5          # min-cost above this flags a bad coregistration

# --- Rendering -------------------------------------------------------------
# Two T1-space contours (independent of coreg): red = cortical GM, green = head.
BRAIN_PROB_THRESHOLD = 0.5   # GM+WM probability above which a voxel is brain
GM_PROB_THRESHOLD = 0.5      # GM probability; also picks the most-cortical sagittal slice
# Head = T1 above a fraction of its robust max (consistent across cohorts).
HEAD_ROBUST_MAX_PERCENTILE = 99   # T1 percentile used as the robust max
HEAD_INTENSITY_FRACTION = 0.10    # head threshold = this fraction of the robust max
MASK_SMOOTH_SIGMA = 1.0      # voxels; smooths masks for clean contour lines
CORTEX_CONTOUR_COLOR = "red"
HEAD_CONTOUR_COLOR = "lime"
CONTOUR_WIDTH = 0.8
BOLD_CLIP_PERCENTILES = (2, 98)   # greyscale display window
FIGURE_SIZE = (18, 12)            # inches; 2 rows (contours, overlay) x 3 panes
FIGURE_DPI = 100
# Bottom row: T1 (grey) underlay + coregistered BOLD as a hot overlay.
T1_CLIP_PERCENTILES = (2, 99)       # T1 underlay display window
OVERLAY_BOLD_PERCENTILES = (40, 98) # BOLD overlay window; below low pctile is transparent
OVERLAY_ALPHA = 0.45                # BOLD overlay opacity
PLANE_LABELS = ("sagittal", "coronal", "axial")

# --- Rating ----------------------------------------------------------------
VIEWER_CMD = ("code",)            # opens the PNG (VSCode CLI)
RATINGS_HEADER = ("cohort", "subject", "rating", "comment", "timestamp")
RATING_CHOICES = {"a": "acceptable", "b": "borderline", "u": "unacceptable", "s": "skip"}
BREAK_EVERY = 30                  # pause after this many ratings
N_WORKERS = 4                     # parallel workers for --render-only


def input_paths(subject: str, cohort: str) -> tuple[Path, Path, Path, Path, Path, Path]:
    """Return (mean BOLD, T1, GM, WM, rp motion params, output PNG) paths."""
    struct = WORK_DIR / cohort / subject / "struct_1"
    bold = struct / f"{COREG_PREFIX[cohort]}{subject}{MEANFUNC_SUFFIX}"
    t1 = struct / f"{subject}{STRUCT_SUFFIX}"
    gm = struct / f"{GM_PREFIX}{subject}{STRUCT_SUFFIX}"
    wm = struct / f"{WM_PREFIX}{subject}{STRUCT_SUFFIX}"
    rp = WORK_DIR / cohort / subject / "rest_1" / f"{RP_PREFIX}{COREG_PREFIX[cohort]}{subject}.txt"
    png = OUTPUT_DIR / f"{cohort}_{subject}_coreg_qc.png"
    return bold, t1, gm, wm, rp, png


def framewise_displacement_pct(rp_path: Path) -> float | None:
    """Percent of volumes with FD > FD_THRESHOLD_MM (None if rp unreadable)."""
    if not rp_path.exists():
        return None
    try:
        rp = np.loadtxt(rp_path)
    except Exception:
        return None
    if rp.ndim != 2 or rp.shape[1] < 6:
        return None
    deltas = np.abs(np.diff(rp[:, :6], axis=0))
    deltas[:, 3:] *= FD_ROTATION_RADIUS_MM  # rotations (rad) -> mm
    fd = np.concatenate(([0.0], deltas.sum(axis=1)))  # volume 0 = 0
    return float((fd > FD_THRESHOLD_MM).mean() * 100)


def read_mincost(subject: str, cohort: str) -> float | None:
    """BBR coregistration min-cost for a subject (None if the log is missing)."""
    path = (WORK_DIR / cohort / subject / "struct_1"
            / f"{COREG_PREFIX[cohort]}{subject}{BBR_MINCOST_SUFFIX}")
    if not path.exists():
        return None
    try:
        return float(path.read_text().strip())
    except (ValueError, OSError):
        return None


def flag_reasons(mincost: float | None, fd_pct: float | None) -> list[str]:
    """Reasons this subject is flagged: bad coreg or high motion (empty if clean)."""
    reasons = []
    if mincost is not None and mincost > BBR_MINCOST_FLAG:
        reasons.append(f"BBR min-cost {mincost:.3f} > {BBR_MINCOST_FLAG}")
    if fd_pct is not None and fd_pct > FD_FLAG_PCT:
        reasons.append(f"FD>{FD_THRESHOLD_MM}mm in {fd_pct:.1f}% of volumes (> {FD_FLAG_PCT}%)")
    return reasons


def _largest_blob(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component of a binary mask."""
    labels, n = ndimage.label(mask)
    if n > 1:
        mask = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
    return mask


def cortical_outline_mask(gm_data: np.ndarray, wm_data: np.ndarray) -> np.ndarray:
    """Smooth GM+WM brain mask (on the BOLD grid); contour at 0.5 = cortical line."""
    mask = ndimage.binary_fill_holes((gm_data + wm_data) > BRAIN_PROB_THRESHOLD)
    mask = _largest_blob(mask)
    return ndimage.gaussian_filter(mask.astype(float), MASK_SMOOTH_SIGMA)


def head_outline_mask(t1_data: np.ndarray) -> np.ndarray:
    """Smooth head mask from the T1 (on the BOLD grid); contour at 0.5 = scalp line."""
    robust_max = np.percentile(t1_data[t1_data > 0], HEAD_ROBUST_MAX_PERCENTILE)
    mask = ndimage.binary_fill_holes(t1_data > HEAD_INTENSITY_FRACTION * robust_max)
    mask = _largest_blob(mask)
    return ndimage.gaussian_filter(mask.astype(float), MASK_SMOOTH_SIGMA)


def render_png(subject: str, cohort: str, force: bool = False) -> Path | None:
    """Render the 3-pane QC PNG; return its path, or None if an input is missing.

    Skips rendering if the PNG already exists, unless force is True.
    """
    bold_path, t1_path, gm_path, wm_path, rp_path, png = input_paths(subject, cohort)
    if png.exists() and not force:
        return png
    if not all(p.exists() for p in (bold_path, t1_path, gm_path, wm_path)):
        return None
    fd_pct = framewise_displacement_pct(rp_path)
    mincost = read_mincost(subject, cohort)

    # Canonical RAS so axes 0/1/2 = sagittal/coronal/axial for both cohorts.
    bold = nib.as_closest_canonical(nib.load(str(bold_path)))
    t1_img = nib.as_closest_canonical(nib.load(str(t1_path)))
    # Top row: resample T1 and segmentations onto the BOLD grid for the contours.
    grid = (bold.shape, bold.affine)
    t1 = resample_from_to(t1_img, grid, order=1).get_fdata()
    gm = resample_from_to(nib.load(str(gm_path)), grid, order=1).get_fdata()
    wm = resample_from_to(nib.load(str(wm_path)), grid, order=1).get_fdata()
    bold_data = np.nan_to_num(bold.get_fdata())
    cortex = cortical_outline_mask(np.nan_to_num(gm), np.nan_to_num(wm))
    head = head_outline_mask(np.nan_to_num(t1))

    # Coronal/axial: BOLD centre of mass. Sagittal: most-cortical slice (off-midline).
    brain = bold_data > np.percentile(bold_data, 60)
    _, j, k = (int(round(c)) for c in ndimage.center_of_mass(brain))
    i = int(np.argmax((np.nan_to_num(gm) > GM_PROB_THRESHOLD).sum(axis=(1, 2))))
    vmin, vmax = np.percentile(bold_data, BOLD_CLIP_PERCENTILES)
    planes = (np.index_exp[i], np.index_exp[:, j], np.index_exp[:, :, k])

    # Bottom row: native-res T1 underlay + BOLD resampled onto the T1 grid.
    t1_native = np.nan_to_num(t1_img.get_fdata())
    bold_on_t1 = np.nan_to_num(
        resample_from_to(bold, (t1_img.shape, t1_img.affine), order=1).get_fdata())
    oi, oj, ok = (int(round(c)) for c in ndimage.center_of_mass(
        t1_native > np.percentile(t1_native[t1_native > 0], 50)))
    oplanes = (np.index_exp[oi], np.index_exp[:, oj], np.index_exp[:, :, ok])
    t1_vmin, t1_vmax = np.percentile(t1_native[t1_native > 0], T1_CLIP_PERCENTILES)
    b_lo, b_hi = np.percentile(bold_on_t1[bold_on_t1 > 0], OVERLAY_BOLD_PERCENTILES)
    overlay = np.ma.masked_less(bold_on_t1, b_lo)  # dim BOLD stays transparent

    fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE, facecolor="black")
    for ax, sl, label in zip(axes[0], planes, PLANE_LABELS):
        ax.imshow(np.rot90(bold_data[sl]), cmap="gray", vmin=vmin, vmax=vmax)
        ax.contour(np.rot90(head[sl]), levels=[0.5],
                   colors=HEAD_CONTOUR_COLOR, linewidths=CONTOUR_WIDTH)
        ax.contour(np.rot90(cortex[sl]), levels=[0.5],
                   colors=CORTEX_CONTOUR_COLOR, linewidths=CONTOUR_WIDTH)
        ax.set_title(label, color="white", fontsize=11)
        ax.axis("off")
    for ax, sl in zip(axes[1], oplanes):
        ax.imshow(np.rot90(t1_native[sl]), cmap="gray", vmin=t1_vmin, vmax=t1_vmax)
        ax.imshow(np.rot90(overlay[sl]), cmap="hot", vmin=b_lo, vmax=b_hi,
                  alpha=OVERLAY_ALPHA)
        ax.axis("off")
    fig.suptitle(f"{cohort} {subject}\nTop: BOLD (grey) + T1 head (green) + GM (red)"
                 f"     Bottom: T1 (grey) + BOLD (hot)", color="white", fontsize=13)
    if fd_pct is None:
        fd_text, fd_color = "FD: no motion params (rp file missing)", "grey"
    else:
        fd_text = f"FD > {FD_THRESHOLD_MM}mm in {fd_pct:.1f}% of volumes"
        fd_color = "red" if fd_pct > FD_FLAG_PCT else "lime"
    if mincost is None:
        mc_text, mc_color = "BBR min-cost: not logged", "grey"
    else:
        mc_text = f"BBR min-cost: {mincost:.3f}"
        mc_color = "red" if mincost > BBR_MINCOST_FLAG else "lime"
    fig.text(0.30, 0.925, fd_text, color=fd_color, fontsize=12, ha="center")
    fig.text(0.70, 0.925, mc_text, color=mc_color, fontsize=12, ha="center")

    # Banner across the top for flagged subjects (bad coreg or high motion).
    flags = flag_reasons(mincost, fd_pct)
    if flags:
        fig.text(0.5, 0.985, "⚠ FLAGGED: " + "  |  ".join(flags),
                 color="red", fontsize=14, fontweight="bold", ha="center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png), dpi=FIGURE_DPI, facecolor="black")
    plt.close(fig)
    return png


def load_subjects(selector: str | None) -> pd.DataFrame:
    """Load subjects, optionally filtered by cohort ("bacs"/"adni") or subject ID."""
    df = pd.read_csv(SUBS_CSV)
    if selector in COREG_PREFIX:
        return df[df["cohort"] == selector]
    if selector is not None:
        return df[df["id"] == selector]
    return df


def already_rated() -> set[tuple[str, str]]:
    """Return the (cohort, subject) pairs already present in the ratings CSV."""
    if not RATINGS_CSV.exists():
        return set()
    rated = pd.read_csv(RATINGS_CSV)
    return set(zip(rated["cohort"], rated["subject"]))


def append_rating(cohort: str, subject: str, rating: str, comment: str) -> None:
    """Append one rating row to the CSV, writing the header if new."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not RATINGS_CSV.exists()
    with open(RATINGS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(RATINGS_HEADER)
        writer.writerow([cohort, subject, rating, comment,
                         datetime.now().isoformat(timespec="seconds")])


def acknowledge_flags(flags: list[str]) -> None:
    """Print the flag reasons and block until the user presses 'k' to acknowledge."""
    print("  *** FLAGGED ***")
    for reason in flags:
        print(f"    - {reason}")
    while input("  Press [k] to acknowledge the flag: ").strip().lower() != "k":
        print("  Press [k] to continue.")


def prompt_rating() -> str | None:
    """Prompt until a valid key; return the rating word, or None to quit."""
    keys = "/".join(f"[{k}]{v[1:]}" for k, v in RATING_CHOICES.items())
    while True:
        choice = input(f"Rate {keys} or [q]uit: ").strip().lower()
        if choice == "q":
            return None
        if choice in RATING_CHOICES:
            return RATING_CHOICES[choice]
        print("  Invalid choice, try again.")


def rate_all(df: pd.DataFrame) -> None:
    """Render, open, and rate each unrated subject in turn."""
    rated = already_rated()
    todo = [(r["id"], r["cohort"]) for _, r in df.iterrows()
            if (r["cohort"], r["id"]) not in rated]
    todo.sort(key=lambda sc: list(COREG_PREFIX).index(sc[1]))  # BACS cohort first
    print(f"{len(todo)} subject(s) to rate "
          f"({len(df) - len(todo)} already rated). Ratings -> {RATINGS_CSV}")

    for n, (subject, cohort) in enumerate(todo, start=1):
        png = render_png(subject, cohort)
        if png is None:
            print(f"\n[skip] {cohort} {subject}: missing segmentation or mean func.")
            continue

        print(f"\n#### {cohort} {subject} ({n}/{len(todo)})")
        subprocess.run([*VIEWER_CMD, str(png)])
        rp_path = input_paths(subject, cohort)[4]
        flags = flag_reasons(read_mincost(subject, cohort),
                             framewise_displacement_pct(rp_path))
        if flags:
            acknowledge_flags(flags)
        rating = prompt_rating()
        if rating is None:
            print("Quitting; progress saved.")
            return
        if rating == "borderline":
            print("  Borderline: pull up the 4D series to inspect before finalizing.")
        comment = input("Comment (ENTER to skip): ").strip()
        append_rating(cohort, subject, rating, comment)

        if n % BREAK_EVERY == 0 and n < len(todo):
            input(f"Take a breath; {BREAK_EVERY} rated. Press ENTER to continue.")


def render_only(df: pd.DataFrame) -> None:
    """Render every subject's PNG in parallel, no prompting."""
    jobs = [(r["id"], r["cohort"]) for _, r in df.iterrows()]
    print(f"Rendering {len(jobs)} PNG(s) -> {OUTPUT_DIR}")
    with Pool(N_WORKERS) as pool:
        results = pool.starmap(render_png, jobs)
    missing = [j for j, png in zip(jobs, results) if png is None]
    print(f"Done. {len(jobs) - len(missing)} rendered, {len(missing)} missing inputs.")
    for subject, cohort in missing:
        print(f"  [missing] {cohort} {subject}")


def main() -> None:
    """Parse arguments and run the QC (rating loop, or render-only)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("selector", nargs="?",
                        help="cohort (bacs/adni) or a subject ID; default all")
    parser.add_argument("--render-only", action="store_true",
                        help="write the PNGs without prompting for ratings")
    args = parser.parse_args()

    df = load_subjects(args.selector)
    if df.empty:
        print(f"No subjects match '{args.selector}'.")
        return
    render_only(df) if args.render_only else rate_all(df)


if __name__ == "__main__":
    main()

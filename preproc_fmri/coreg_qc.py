"""Manual QC for BOLD-to-T1 coregistration in the native rsfMRI pipeline.

Saves a 3-pane PNG per subject: the coregistered mean BOLD (grey) with two T1
contours -- a green head outline and a red cortical gray-matter surface -- then 
opens it and prompts for a rating. Ratings append to a CSV with already-rated 
subjects skipped.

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
FIGURE_SIZE = (18, 6)             # inches, wide 3-pane
FIGURE_DPI = 100
PLANE_LABELS = ("sagittal", "coronal", "axial")

# --- Rating ----------------------------------------------------------------
VIEWER_CMD = ("code",)            # opens the PNG (VSCode CLI)
RATINGS_HEADER = ("cohort", "subject", "rating", "comment", "timestamp")
RATING_CHOICES = {"a": "acceptable", "u": "unacceptable", "s": "skip"}
BREAK_EVERY = 30                  # pause after this many ratings
N_WORKERS = 4                     # parallel workers for --render-only


def input_paths(subject: str, cohort: str) -> tuple[Path, Path, Path, Path, Path]:
    """Return (mean BOLD, T1, GM, WM, output PNG) paths for one subject."""
    struct = WORK_DIR / cohort / subject / "struct_1"
    bold = struct / f"{COREG_PREFIX[cohort]}{subject}{MEANFUNC_SUFFIX}"
    t1 = struct / f"{subject}{STRUCT_SUFFIX}"
    gm = struct / f"{GM_PREFIX}{subject}{STRUCT_SUFFIX}"
    wm = struct / f"{WM_PREFIX}{subject}{STRUCT_SUFFIX}"
    png = OUTPUT_DIR / f"{cohort}_{subject}_coreg_qc.png"
    return bold, t1, gm, wm, png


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
    bold_path, t1_path, gm_path, wm_path, png = input_paths(subject, cohort)
    if png.exists() and not force:
        return png
    if not all(p.exists() for p in (bold_path, t1_path, gm_path, wm_path)):
        return None

    # Canonical RAS so axes 0/1/2 = sagittal/coronal/axial for both cohorts.
    bold = nib.as_closest_canonical(nib.load(str(bold_path)))
    # Resample T1 and segmentations onto the BOLD grid for drawing only.
    grid = (bold.shape, bold.affine)
    t1 = resample_from_to(nib.load(str(t1_path)), grid, order=1).get_fdata()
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

    fig, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE, facecolor="black")
    for ax, sl, label in zip(axes, planes, PLANE_LABELS):
        ax.imshow(np.rot90(bold_data[sl]), cmap="gray", vmin=vmin, vmax=vmax)
        ax.contour(np.rot90(head[sl]), levels=[0.5],
                   colors=HEAD_CONTOUR_COLOR, linewidths=CONTOUR_WIDTH)
        ax.contour(np.rot90(cortex[sl]), levels=[0.5],
                   colors=CORTEX_CONTOUR_COLOR, linewidths=CONTOUR_WIDTH)
        ax.set_title(label, color="white", fontsize=11)
        ax.axis("off")
    fig.suptitle(f"{cohort} {subject}   BOLD (grey) + T1 head (green) + "
                 f"gray-matter surface (red)", color="white", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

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
        rating = prompt_rating()
        if rating is None:
            print("Quitting; progress saved.")
            return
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

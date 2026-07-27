"""Manual QC for the aparc+aseg resliced to BOLD in the native rsfMRI pipeline.

Same process as coreg_qc.py but this only rates subjects that passed the upstream 
coreg QC.        

Usage:
    python reslice_qc.py [<subject_id> | bacs | adni] [--render-only]
"""

import argparse
import subprocess
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy import ndimage

# Import constants and funcs from qc_common.py
from qc_common import (BOLD_CLIP_PERCENTILES, BREAK_EVERY, COREG_PREFIX,
                       FIGURE_DPI, FIGURE_SIZE, MEANFUNC_SUFFIX, N_WORKERS,
                       PLANE_LABELS, REPO, VIEWER_CMD, WORK_DIR, already_rated,
                       append_rating, axial_index, load_subjects, prompt_rating)

# Paths
OUTPUT_DIR = WORK_DIR / "qc_reslice"
RATINGS_CSV = OUTPUT_DIR / "reslice_qc_ratings.csv"
LUT_PATH = REPO / "preproc_fmri" / "utilities" / "FreeSurferColorLUT.txt"
COREG_RATINGS_CSV = WORK_DIR / "qc_coreg" / "coreg_qc_ratings.csv"
COREG_ACCEPTABLE = "acceptable"

# Input file naming
RESLICED_PREFIX = "reslicedtorest_"
APARC_SUFFIX = "_raparc+aseg.nii"            

# Rendering
CORTEX_LABEL_RANGE = (1000, 3000)   # FreeSurfer cortical parcellation label range
OUTLINE_COLOR = "red"               # single colour for the top-row region outlines
OUTLINE_WIDTH = 0.4                 # line width of the top-row region outlines
FILL_ALPHA = 0.35                   # aparc colour-fill opacity (bottom row)


def input_paths(subject: str, cohort: str) -> tuple[Path, Path, Path]:
    """Build the per-subject input and output paths.

    Args:
        subject (str): Subject ID.
        cohort (str): Subject cohort.

    Returns:
        tuple[Path, Path, Path]: Paths to (resliced aparc+aseg, mean BOLD, output PNG).
    """
    struct = WORK_DIR / cohort / subject / "struct_1"
    aparc = struct / f"{RESLICED_PREFIX}{subject}{APARC_SUFFIX}"
    bold = struct / f"{COREG_PREFIX[cohort]}{subject}{MEANFUNC_SUFFIX}"
    png = OUTPUT_DIR / f"{cohort}_{subject}_reslice_qc.png"
    return aparc, bold, png


def load_lut(path: Path) -> tuple[ListedColormap, BoundaryNorm]:
    """Build a discrete colormap and norm from a FreeSurfer LUT.

    Args:
        path (Path): Path to the FreeSurfer color LUT file.

    Returns:
        tuple[ListedColormap, BoundaryNorm]: A (colormap, norm) pair mapping label values to colors.
    """
    colors: dict[int, tuple[float, float, float]] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        idx, r, g, b = int(parts[0]), *(int(parts[i]) for i in (2, 3, 4))
        colors[idx] = (r / 255, g / 255, b / 255)
    n = max(colors) + 1
    rgba = np.zeros((n, 4))
    for idx, (r, g, b) in colors.items():
        rgba[idx] = (r, g, b, 0.0 if idx == 0 else 1.0)
    cmap = ListedColormap(rgba)
    norm = BoundaryNorm(np.arange(-0.5, n + 0.5), cmap.N)
    return cmap, norm


def cortex_mask(aparc: np.ndarray) -> np.ndarray:
    """Mask the cortical parcellation labels, used for slice selection.

    Args:
        aparc (np.ndarray): Integer aparc+aseg label volume.

    Returns:
        np.ndarray: Boolean mask of voxels in the cortical label range.
    """
    lo, hi = CORTEX_LABEL_RANGE
    return (aparc >= lo) & (aparc < hi)


def draw_outlines(ax, slice2d: np.ndarray) -> None:
    """Draw thin single-colour contour lines around every region in a slice.

    Args:
        ax: Matplotlib axes to draw on.
        slice2d (np.ndarray): 2D slice of integer region labels.
    """
    for lbl in np.unique(slice2d):
        if lbl == 0:
            continue
        ax.contour(slice2d == lbl, levels=[0.5], colors=OUTLINE_COLOR,
                   linewidths=OUTLINE_WIDTH)


def render_png(subject: str, cohort: str, force: bool = False) -> Path | None:
    """Render the subject's reslice QC PNG.

    Skips rendering if the PNG already exists, unless force is True.

    Args:
        subject (str): Subject ID.
        cohort (str): Subject cohort.
        force (bool): Re-render even if the PNG already exists.

    Returns:
        Path | None: Path to the PNG, or None if a required input is missing.
    """
    aparc_path, bold_path, png = input_paths(subject, cohort)
    if png.exists() and not force:
        return png
    if not all(p.exists() for p in (aparc_path, bold_path)):
        return None

    cmap, norm = load_lut(LUT_PATH)

    aparc_img = nib.as_closest_canonical(nib.load(str(aparc_path)))
    bold = nib.as_closest_canonical(nib.load(str(bold_path)))

    # Resliced aparc already shares the BOLD grid, so no resampling is needed.
    aparc = np.rint(np.nan_to_num(aparc_img.get_fdata())).astype(int)
    bold_data = np.nan_to_num(bold.get_fdata())

    # Sagittal = most-cortical slice, coronal = brain centre of mass,
    # axial = AXIAL_SLICE_FRACTION up the brain extent (ventricle level)
    cortex = cortex_mask(aparc)
    brain = aparc > 0
    _, j, _ = (int(round(c)) for c in ndimage.center_of_mass(brain))
    k = axial_index(brain)
    i = int(np.argmax(cortex.sum(axis=(1, 2))))
    planes = (np.index_exp[i], np.index_exp[:, j], np.index_exp[:, :, k])

    b_vmin, b_vmax = np.percentile(bold_data, BOLD_CLIP_PERCENTILES)
    overlay = np.ma.masked_less_equal(aparc, 0)

    # Both rows underlay the same BOLD slices: top draws region outlines, bottom
    # the translucent colour fill
    fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE, facecolor="black")
    for ax, sl, label in zip(axes[0], planes, PLANE_LABELS):
        ax.imshow(np.rot90(bold_data[sl]), cmap="gray", vmin=b_vmin, vmax=b_vmax)
        draw_outlines(ax, np.rot90(aparc[sl]))
        ax.set_title(label, color="white", fontsize=11)
        ax.axis("off")
    for ax, sl in zip(axes[1], planes):
        ax.imshow(np.rot90(bold_data[sl]), cmap="gray", vmin=b_vmin, vmax=b_vmax)
        ax.imshow(np.rot90(overlay[sl]), cmap=cmap, norm=norm, alpha=FILL_ALPHA,
                  interpolation="nearest")
        ax.axis("off")
    fig.suptitle(f"{cohort} {subject}\nTop: BOLD (grey) + aparc+aseg outline"
                 f"     Bottom: BOLD (grey) + aparc+aseg (colour fill)",
                 color="white", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png), dpi=FIGURE_DPI, facecolor="black")
    plt.close(fig)
    return png


def coreg_acceptable() -> set[tuple[str, str]]:
    """Find subjects that passed the upstream coreg QC.

    Returns:
        set[tuple[str, str]]: The (cohort, subject) pairs rated "acceptable" in the coreg ratings CSV
            (empty if the file is missing).
    """
    if not COREG_RATINGS_CSV.exists():
        return set()
    df = pd.read_csv(COREG_RATINGS_CSV)
    ok = df[df["rating"] == COREG_ACCEPTABLE]
    return set(zip(ok["cohort"], ok["subject"]))


def rate_all(df: pd.DataFrame) -> None:
    """Render, open, and rate each unrated, coreg-acceptable subject in turn.

    Args:
        df (pd.DataFrame): Subjects to consider for rating.
    """
    rated = already_rated(RATINGS_CSV)
    acceptable = coreg_acceptable()
    todo = [(r["id"], r["cohort"]) for _, r in df.iterrows()
            if (r["cohort"], r["id"]) not in rated
            and (r["cohort"], r["id"]) in acceptable]
    todo.sort(key=lambda sc: list(COREG_PREFIX).index(sc[1]))  # BACS cohort first
    print(f"{len(todo)} coreg-acceptable subject(s) to rate. Ratings -> {RATINGS_CSV}")

    for n, (subject, cohort) in enumerate(todo, start=1):
        png = render_png(subject, cohort)
        if png is None:
            print(f"\n[skip] {cohort} {subject}: missing aparc or mean func.")
            continue

        print(f"\n#### {cohort} {subject} ({n}/{len(todo)})")
        subprocess.run([*VIEWER_CMD, str(png)])
        rating = prompt_rating()
        if rating is None:
            print("Quitting; progress saved.")
            return
        if rating == "borderline":
            print("  Borderline: pull up the volumes to inspect before finalizing.")
        comment = input("Comment (ENTER to skip): ").strip()
        append_rating(RATINGS_CSV, cohort, subject, rating, comment)

        if n % BREAK_EVERY == 0 and n < len(todo):
            input(f"Take a breath; {BREAK_EVERY} rated. Press ENTER to continue.")


def render_only(df: pd.DataFrame) -> None:
    """Render each coreg-acceptable subject's PNG in parallel, without prompting.

    Args:
        df (pd.DataFrame): Subjects to render.
    """
    acceptable = coreg_acceptable()
    jobs = [(r["id"], r["cohort"]) for _, r in df.iterrows()
            if (r["cohort"], r["id"]) in acceptable]
    print(f"Rendering {len(jobs)} coreg-acceptable PNG(s) -> {OUTPUT_DIR}")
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

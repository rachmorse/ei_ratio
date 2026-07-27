"""Manual QC for the Schaefer-400 atlas warped into native rsfMRI space.

Only subjects rated "acceptable" in the upstream reslice QC (reslice_qc.py) are rated.

Usage:
    python schaefer_fmri_qc.py [<subject_id> | bacs | adni] [--render-only]
"""

import argparse
import subprocess
import sys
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

# Reuse the shared QC constants/helpers 
sys.path.insert(0, str(Path(__file__).parent.parent / "preproc_fmri"))
from qc_common import (BOLD_CLIP_PERCENTILES, BREAK_EVERY, COREG_PREFIX,
                       FIGURE_DPI, FIGURE_SIZE, MEANFUNC_SUFFIX, N_WORKERS,
                       PLANE_LABELS, REPO, VIEWER_CMD, WORK_DIR, already_rated,
                       append_rating, axial_index, load_subjects, prompt_rating)
from coreg_qc import acknowledge_flags

# Paths
ATLAS_ROOT = REPO / "data" / "schaefer400" / "t1_masks"
OUTPUT_DIR = WORK_DIR / "qc_schaefer_fmri"
RATINGS_CSV = OUTPUT_DIR / "schaefer_fmri_qc_ratings.csv"
RESLICE_RATINGS_CSV = WORK_DIR / "qc_reslice" / "reslice_qc_ratings.csv"
RESLICE_ACCEPTABLE = "acceptable"

# Input file naming
ATLAS = "schaefer400"
SES = "ses-01"                               # fMRI Schaefer masks are single-session
N_PARCELS = 400                              # Schaefer-400
DK_PREFIX = "reslicedtorest_"
DK_SUFFIX = "_raparc+aseg.nii"

# Rendering
DK_CORTEX_RANGE = (1000, 3000)   # FreeSurfer cortical label range (DK ribbon reference)
COVERAGE_COLOR = "red"           # outline of the whole Schaefer coverage (top row)
COVERAGE_WIDTH = 0.8
DK_OUTLINE_COLOR = "cyan"        # trusted DK cortical-ribbon boundary (both rows)
DK_OUTLINE_WIDTH = 0.8
FILL_ALPHA = 0.45                # Schaefer colour-fill opacity (bottom row)
OVERLAP_FLAG_MIN = 0.95          # flag if Schaefer-on-DK-cortex overlap below this


def input_paths(subject: str, cohort: str) -> tuple[Path, Path, Path, Path]:
    """Build the per-subject input and output paths.

    Args:
        subject (str): Subject ID.
        cohort (str): Subject cohort.

    Returns:
        tuple[Path, Path, Path, Path]: Paths to (fMRI-space Schaefer atlas, mean BOLD, DK reslice, output PNG).
    """
    atlas = (ATLAS_ROOT / cohort / SES / subject
             / f"{subject}_{SES}_{ATLAS}_fmrispace.nii.gz")
    struct = WORK_DIR / cohort / subject / "struct_1"
    bold = struct / f"{COREG_PREFIX[cohort]}{subject}{MEANFUNC_SUFFIX}"
    dk = struct / f"{DK_PREFIX}{subject}{DK_SUFFIX}"
    png = OUTPUT_DIR / f"{cohort}_{subject}_schaefer_fmri_qc.png"
    return atlas, bold, dk, png


def parcel_cmap(n_parcels: int) -> tuple[ListedColormap, BoundaryNorm]:
    """Build a discrete colormap mapping each Schaefer label to a distinct colour.

    Colours are sampled across a wide colormap and shuffled with a fixed seed so 
    neighbouring parcels are visually distinct while the mapping stays reproducible 
    across runs.

    Args:
        n_parcels (int): Number of parcels (highest label value).

    Returns:
        tuple[ListedColormap, BoundaryNorm]: A (colormap, norm) pair mapping label values to colours.
    """
    n_colors = n_parcels + 1  # indices 0..n_parcels
    rgba = np.zeros((n_colors, 4))
    parcel_rgba = plt.get_cmap("gist_ncar")(np.linspace(0.0, 1.0, n_parcels))
    np.random.default_rng(0).shuffle(parcel_rgba)
    rgba[1:] = parcel_rgba
    rgba[1:, 3] = 1.0  # opaque parcels, transparent background
    cmap = ListedColormap(rgba)
    norm = BoundaryNorm(np.arange(-0.5, n_colors + 0.5), cmap.N)
    return cmap, norm


def draw_mask_outline(ax, mask2d: np.ndarray, color: str, width: float) -> None:
    """Draw a contour around the True region of a boolean mask slice.

    Args:
        ax: Matplotlib axes to draw on.
        mask2d (np.ndarray): 2D boolean mask.
        color (str): Contour colour.
        width (float): Contour line width.
    """
    if mask2d.any():
        ax.contour(mask2d, levels=[0.5], colors=color, linewidths=width)


def schaefer_dk_overlap(subject: str, cohort: str) -> float | None:
    """Fraction of Schaefer voxels that land inside the DK cortical ribbon.

    Args:
        subject (str): Subject ID.
        cohort (str): Subject cohort.

    Returns:
        float | None: Overlap fraction, or None if the atlas or DK reslice is missing.
    """
    atlas_path, _, dk_path, _ = input_paths(subject, cohort)
    if not (atlas_path.exists() and dk_path.exists()):
        return None
    atlas_mask = nib.as_closest_canonical(nib.load(str(atlas_path))).get_fdata() > 0
    dk = nib.as_closest_canonical(nib.load(str(dk_path))).get_fdata()
    lo, hi = DK_CORTEX_RANGE
    cortex = (dk >= lo) & (dk < hi)
    return float((atlas_mask & cortex).sum() / atlas_mask.sum()) if atlas_mask.any() else 0.0


def render_png(subject: str, cohort: str, force: bool = False) -> Path | None:
    """Render the subject's fMRI Schaefer QC PNG.

    Skips rendering if the PNG already exists, unless force is True.

    Args:
        subject (str): Subject ID.
        cohort (str): Subject cohort.
        force (bool): Re-render even if the PNG already exists.

    Returns:
        Path | None: Path to the PNG, or None if a required input is missing.
    """
    atlas_path, bold_path, dk_path, png = input_paths(subject, cohort)
    if png.exists() and not force:
        return png
    if not all(p.exists() for p in (atlas_path, bold_path)):
        return None

    cmap, norm = parcel_cmap(N_PARCELS)

    atlas_img = nib.as_closest_canonical(nib.load(str(atlas_path)))
    bold = nib.as_closest_canonical(nib.load(str(bold_path)))

    atlas = np.rint(np.nan_to_num(atlas_img.get_fdata())).astype(int)
    bold_data = np.nan_to_num(bold.get_fdata())

    dk_cortex = None
    if dk_path.exists():
        dk = nib.as_closest_canonical(nib.load(str(dk_path)))
        dk_data = np.rint(np.nan_to_num(dk.get_fdata())).astype(int)
        lo, hi = DK_CORTEX_RANGE
        dk_cortex = (dk_data >= lo) & (dk_data < hi)

    # Sagittal = most-parcellated slice, coronal = cortex centre of mass,
    # axial = up the cortex extent (qc_common.axial_index)
    cortex = atlas > 0
    _, j, _ = (int(round(c)) for c in ndimage.center_of_mass(cortex))
    k = axial_index(cortex)
    i = int(np.argmax(cortex.sum(axis=(1, 2))))
    planes = (np.index_exp[i], np.index_exp[:, j], np.index_exp[:, :, k])

    b_vmin, b_vmax = np.percentile(bold_data, BOLD_CLIP_PERCENTILES)
    overlay = np.ma.masked_less_equal(atlas, 0)
    coverage = atlas > 0

    # Top row: BOLD with the Schaefer coverage outline (red) against the trusted DK
    # cortical-ribbon outline (cyan) 
    # Bottom row: BOLD with the per-parcel Schaefer colour fill (cyan ribbon kept)
    fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE, facecolor="black")
    for ax, sl, label in zip(axes[0], planes, PLANE_LABELS):
        ax.imshow(np.rot90(bold_data[sl]), cmap="gray", vmin=b_vmin, vmax=b_vmax)
        if dk_cortex is not None:
            draw_mask_outline(ax, np.rot90(dk_cortex[sl]), DK_OUTLINE_COLOR, DK_OUTLINE_WIDTH)
        draw_mask_outline(ax, np.rot90(coverage[sl]), COVERAGE_COLOR, COVERAGE_WIDTH)
        ax.set_title(label, color="white", fontsize=11)
        ax.axis("off")
    for ax, sl in zip(axes[1], planes):
        ax.imshow(np.rot90(bold_data[sl]), cmap="gray", vmin=b_vmin, vmax=b_vmax)
        ax.imshow(np.rot90(overlay[sl]), cmap=cmap, norm=norm, alpha=FILL_ALPHA,
                  interpolation="nearest")
        if dk_cortex is not None:
            draw_mask_outline(ax, np.rot90(dk_cortex[sl]), DK_OUTLINE_COLOR, DK_OUTLINE_WIDTH)
        ax.axis("off")
    fig.suptitle(f"{cohort} {subject}\nTop: BOLD (grey) + Schaefer coverage (red) vs "
                 f"DK cortical ribbon (cyan)     Bottom: BOLD (grey) + Schaefer (colour fill)",
                 color="white", fontsize=13)

    # Report the Schaefer-on-cortex overlap, with a banner when it falls below the flag
    overlap = schaefer_dk_overlap(subject, cohort)
    if overlap is None:
        ov_text, ov_color = "Schaefer-on-cortex overlap: no DK reslice", "grey"
    else:
        ov_text = f"Schaefer-on-cortex overlap: {overlap:.3f}"
        ov_color = "red" if overlap < OVERLAP_FLAG_MIN else "lime"
    fig.text(0.5, 0.92, ov_text, color=ov_color, fontsize=12, ha="center")
    if overlap is not None and overlap < OVERLAP_FLAG_MIN:
        fig.text(0.5, 0.985, f"⚠ FLAGGED: overlap {overlap:.3f} < {OVERLAP_FLAG_MIN}",
                 color="red", fontsize=14, fontweight="bold", ha="center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png), dpi=FIGURE_DPI, facecolor="black")
    plt.close(fig)
    return png


def reslice_acceptable() -> set[tuple[str, str]]:
    """Find subjects that passed the upstream aparc+aseg reslice QC.

    Returns:
        set[tuple[str, str]]: The (cohort, subject) pairs rated "acceptable" in the reslice ratings CSV
            (empty if the file is missing).
    """
    if not RESLICE_RATINGS_CSV.exists():
        return set()
    df = pd.read_csv(RESLICE_RATINGS_CSV)
    ok = df[df["rating"] == RESLICE_ACCEPTABLE]
    return set(zip(ok["cohort"], ok["subject"]))


def rate_all(df: pd.DataFrame) -> None:
    """Render, open, and rate each unrated, reslice-acceptable subject in turn.

    Args:
        df (pd.DataFrame): Subjects to consider for rating.
    """
    rated = already_rated(RATINGS_CSV)
    acceptable = reslice_acceptable()
    todo = [(r["id"], r["cohort"]) for _, r in df.iterrows()
            if (r["cohort"], r["id"]) not in rated
            and (r["cohort"], r["id"]) in acceptable]
    todo.sort(key=lambda sc: list(COREG_PREFIX).index(sc[1]))  # BACS cohort first
    print(f"{len(todo)} reslice-acceptable subject(s) to rate. Ratings -> {RATINGS_CSV}")

    for n, (subject, cohort) in enumerate(todo, start=1):
        png = render_png(subject, cohort)
        if png is None:
            print(f"\n[skip] {cohort} {subject}: missing Schaefer atlas or mean func.")
            continue

        print(f"\n#### {cohort} {subject} ({n}/{len(todo)})")
        subprocess.run([*VIEWER_CMD, str(png)])
        overlap = schaefer_dk_overlap(subject, cohort)
        if overlap is not None and overlap < OVERLAP_FLAG_MIN:
            acknowledge_flags([f"Schaefer-on-cortex overlap {overlap:.3f} < {OVERLAP_FLAG_MIN}"])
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
    """Render each reslice-acceptable subject's PNG in parallel, without prompting.

    Args:
        df (pd.DataFrame): Subjects to render.
    """
    acceptable = reslice_acceptable()
    jobs = [(r["id"], r["cohort"]) for _, r in df.iterrows()
            if (r["cohort"], r["id"]) in acceptable]
    print(f"Rendering {len(jobs)} reslice-acceptable PNG(s) -> {OUTPUT_DIR}")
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

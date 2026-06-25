"""Shared constants and helpers for the native rsfMRI QC scripts.

coreg_qc.py (BOLD-to-T1 coregistration) and reslice_qc.py (aparc+aseg resliced to
BOLD) both render a per-subject PNG, open it, and collect a rating into a CSV.
This module holds the pieces they both use.
"""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Paths
REPO = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
SUBS_CSV = REPO / "preproc_fmri" / "subjects_to_process.csv"
WORK_DIR = REPO / "data" / "fmri" / "preproc"

# Input file naming
MEANFUNC_SUFFIX = "_meanFunc_rest.nii"
# Coregistered mean func prefix (BACS adds slice-timing 'a', ADNI skips it).
COREG_PREFIX = {"bacs": "craf", "adni": "crf"}

# Rendering
AXIAL_SLICE_FRACTION = 0.55       # axial slice this far up the brain's z-extent
BOLD_CLIP_PERCENTILES = (2, 98)   # BOLD greyscale display window
FIGURE_SIZE = (18, 12)            # inches; 2 rows x 3 panes
FIGURE_DPI = 100
PLANE_LABELS = ("sagittal", "coronal", "axial")

# Rating
VIEWER_CMD = ("code",)            # opens the PNG (VSCode)
RATINGS_HEADER = ("cohort", "subject", "rating", "comment", "timestamp")
RATING_CHOICES = {"a": "acceptable", "b": "borderline", "u": "unacceptable", "s": "skip"}
BREAK_EVERY = 50                  # pause after this many ratings
N_WORKERS = 8                     # parallel workers for --render-only


def axial_index(brain_mask: np.ndarray) -> int:
    """Pick the axial (z) slice AXIAL_SLICE_FRACTION up the brain's extent.

    Args:
        brain_mask: Boolean mask of brain voxels.

    Returns:
        Axial slice index, at roughly ventricle level.
    """
    zs = np.where(brain_mask.any(axis=(0, 1)))[0]
    return int(round(zs[0] + AXIAL_SLICE_FRACTION * (zs[-1] - zs[0])))


def load_subjects(selector: str | None) -> pd.DataFrame:
    """Load the subjects table, optionally filtered.

    Args:
        selector: A cohort ("bacs"/"adni"), a subject ID, or None for all.

    Returns:
        Matching rows from the subjects CSV.
    """
    df = pd.read_csv(SUBS_CSV)
    if selector in COREG_PREFIX:
        return df[df["cohort"] == selector]
    if selector is not None:
        return df[df["id"] == selector]
    return df


def already_rated(ratings_csv: Path) -> set[tuple[str, str]]:
    """Find subjects that already have a rating.

    Args:
        ratings_csv: Path to the ratings CSV.

    Returns:
        The (cohort, subject) pairs present in the CSV (empty if it is missing).
    """
    if not ratings_csv.exists():
        return set()
    rated = pd.read_csv(ratings_csv)
    return set(zip(rated["cohort"], rated["subject"]))


def append_rating(ratings_csv: Path, cohort: str, subject: str,
                  rating: str, comment: str) -> None:
    """Append one rating row to the CSV, writing the header if the file is new.

    Args:
        ratings_csv: Path to the ratings CSV.
        cohort: Subject cohort.
        subject: Subject ID.
        rating: Rating word (e.g. "acceptable").
        comment: Free-text note, may be empty.
    """
    ratings_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not ratings_csv.exists()
    with open(ratings_csv, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(RATINGS_HEADER)
        writer.writerow([cohort, subject, rating, comment,
                         datetime.now().isoformat(timespec="seconds")])


def prompt_rating() -> str | None:
    """Prompt for a rating, repeating until a valid key is entered.

    Returns:
        The rating word, or None if the user chose to quit.
    """
    keys = "/".join(f"[{k}]{v[1:]}" for k, v in RATING_CHOICES.items())
    while True:
        choice = input(f"Rate {keys} or [q]uit: ").strip().lower()
        if choice == "q":
            return None
        if choice in RATING_CHOICES:
            return RATING_CHOICES[choice]
        print("  Invalid choice, try again.")

"""Shared constants and helpers for the native rsfMRI QC and exclusion scripts."""

import csv
import logging
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import COHORTS, PREPROC_DIR, SUBJECTS_CSV
from shared.log_utils import summary_entry, summary_text

# Rendering
AXIAL_SLICE_FRACTION = 0.55  # axial slice this far up the brain's z-extent
BOLD_CLIP_PERCENTILES = (2, 98)  # BOLD greyscale display window
FIGURE_SIZE = (18, 12)  # inches: 2 rows x 3 panes
FIGURE_DPI = 100
PLANE_LABELS = ("sagittal", "coronal", "axial")

# Rating
VIEWER_CMD = ("code",)  # opens the PNG (VSCode)
RATINGS_HEADER = ("cohort", "subject", "rating", "comment", "timestamp")
RATING_CHOICES = {"a": "acceptable", "b": "borderline", "u": "unacceptable", "s": "skip"}
BREAK_EVERY = 50  # pause after this many ratings
N_WORKERS = 8  # parallel workers for --render-only

logger = logging.getLogger(__name__)


def axial_index(brain_mask: np.ndarray) -> int:
    """Pick the axial (z) slice AXIAL_SLICE_FRACTION up the brain's extent.

    Args:
        brain_mask: Boolean mask of brain voxels.

    Returns:
        Axial slice index, at roughly ventricle level.
    """
    zs = np.where(brain_mask.any(axis=(0, 1)))[0]
    return round(zs[0] + AXIAL_SLICE_FRACTION * (zs[-1] - zs[0]))


def load_subjects(selector: str | None) -> pd.DataFrame:
    """Load the subjects table, optionally filtered.

    Args:
        selector: A cohort ("bacs" or "adni"), a subject ID, or None for all.

    Returns:
        Matching rows from the subjects CSV.
    """
    df = pd.read_csv(SUBJECTS_CSV)
    if selector in COHORTS:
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


def append_rating(ratings_csv: Path, cohort: str, subject: str, rating: str, comment: str) -> None:
    """Append one rating row to the CSV, writing the header if the file is new.

    Args:
        ratings_csv: Path to the ratings CSV.
        cohort: Subject cohort.
        subject: Subject ID.
        rating: Rating word (e.g., "acceptable").
        comment: Free-text note, may be empty.
    """
    ratings_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not ratings_csv.exists()
    with open(ratings_csv, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(RATINGS_HEADER)
        writer.writerow([cohort, subject, rating, comment, datetime.now().isoformat(timespec="seconds")])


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


def rate_subjects(
    todo: list[tuple[str, str]],
    render_png: Callable[[str, str], Path | None],
    ratings_csv: Path,
    borderline_note: str,
    check_flags: Callable[[str, str], None] | None = None,
) -> None:
    """Render, open, and rate each subject in turn.

    Args:
        todo: (subject, cohort) pairs to rate, in order.
        render_png: Renders a subject's PNG and returns its path, or None if an input is missing.
        ratings_csv: Path to the ratings CSV.
        borderline_note: What to check before finalizing a borderline rating.
        check_flags: Shows a subject's QC flags before the rating if given.
    """
    for n, (subject, cohort) in enumerate(todo, start=1):
        png = render_png(subject, cohort)
        if png is None:
            logger.warning(f"{subject}: missing inputs, no {cohort} PNG rendered")
            continue

        print(f"\n#### {cohort} {subject} ({n}/{len(todo)})")
        subprocess.run([*VIEWER_CMD, str(png)], check=False)
        if check_flags is not None:
            check_flags(subject, cohort)
        rating = prompt_rating()
        if rating is None:
            print("Quitting. Progress saved.")
            return
        if rating == "borderline":
            print(f"  Borderline: {borderline_note}")
        comment = input("Comment (ENTER to skip): ").strip()
        append_rating(ratings_csv, cohort, subject, rating, comment)

        if n % BREAK_EVERY == 0 and n < len(todo):
            input(f"Take a breath. {BREAK_EVERY} rated. Press ENTER to continue.")


def render_subjects(script: str, jobs: list[tuple[str, str]], render_png: Callable[[str, str], Path | None]) -> None:
    """Render each subject's PNG in parallel, without prompting, and print the summary.

    Args:
        script: Path to the script rendering the PNGs (usually __file__).
        jobs: (subject, cohort) pairs to render.
        render_png: Renders a subject's PNG and returns its path, or None if an input is missing.
    """
    with Pool(N_WORKERS) as pool:
        results = pool.starmap(render_png, jobs)

    entries: list[dict[str, Any]] = []
    for cohort in dict.fromkeys(cohort for _subject, cohort in jobs):
        cohort_results = [(subject, png) for (subject, c), png in zip(jobs, results) if c == cohort]
        missing = [subject for subject, png in cohort_results if png is None]
        for subject in missing:
            logger.warning(f"{subject}: missing inputs, no {cohort} PNG rendered")
        entries.append(summary_entry(script, cohort, None, len(cohort_results) - len(missing), missing))
    print(summary_text(entries, None))


def move_to_excluded(subjects: list[tuple[str, str, str]], excluded_dir: Path, apply: bool) -> None:
    """Print the plan and optionally move each subject's preproc folder into excluded_dir.

    Subjects whose destination already exists or whose source folder is missing
    are skipped. This lets the script be re-run.

    Args:
        subjects: (cohort, subject, note) triples to quarantine. The note is printed after the source folder.
        excluded_dir: Folder that keeps the <cohort>/<subject> layout of PREPROC_DIR.
        apply: Move the folders if True. Only print the plan if False.
    """
    moved = skipped = 0
    for cohort, subject, note in subjects:
        src, dst = PREPROC_DIR / cohort / subject, excluded_dir / cohort / subject
        if dst.exists():
            print(f"  [skip] already excluded: {dst.relative_to(PREPROC_DIR)}")
            skipped += 1
            continue
        if not src.exists():
            print(f"  [skip] source missing: {src.relative_to(PREPROC_DIR)}")
            skipped += 1
            continue
        print(
            f"  {'[move]' if apply else '[plan]'} {src.relative_to(PREPROC_DIR)} "
            f"{note}-> {excluded_dir.name}/{dst.relative_to(excluded_dir)}"
        )
        if apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved += 1

    if apply:
        print(f"\nDone. {moved} moved, {skipped} skipped.")
    else:
        print(f"\nDry run: nothing moved ({skipped} would be skipped). Re-run with --apply to move.")

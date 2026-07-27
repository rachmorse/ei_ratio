"""Move subjects rated "unacceptable" in coreg QC.

Reads the coreg QC ratings CSV and moves each unacceptable subject's preproc
folder into a sibling excluded_coreg/ directory, keeping the <cohort>/<subject>
layout. 

Runs as a dry run by default and changes nothing. Pass --apply to move.
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

# Paths 
REPO = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
WORK_DIR = REPO / "data" / "fmri" / "preproc"
RATINGS_CSV = WORK_DIR / "qc_coreg" / "coreg_qc_ratings.csv"
EXCLUDED_DIR = WORK_DIR / "excluded_coreg"

UNACCEPTABLE = "unacceptable"


def unacceptable_subjects() -> list[tuple[str, str]]:
    """Find the subjects rated unacceptable in the ratings CSV.

    Returns:
        list[tuple[str, str]]: The (cohort, subject) pairs with an "unacceptable" rating.
    """
    df = pd.read_csv(RATINGS_CSV)
    bad = df[df["rating"] == UNACCEPTABLE]
    return list(zip(bad["cohort"], bad["subject"]))


def plan_moves(pairs: list[tuple[str, str]]) -> list[tuple[Path, Path]]:
    """Build the source/destination folder pairs for a set of subjects.

    Args:
        pairs (list[tuple[str, str]]): The (cohort, subject) pairs to quarantine.

    Returns:
        list[tuple[Path, Path]]: One (source, destination) folder pair per subject, mapping the
            preproc folder to its place under excluded_coreg/.
    """
    return [(WORK_DIR / cohort / subject, EXCLUDED_DIR / cohort / subject)
            for cohort, subject in pairs]


def exclude(apply: bool) -> None:
    """Print the plan and optionally carry it out.

    Subjects whose destination already exists or whose source folder is missing
    are skipped.

    Args:
        apply (bool): If True, move the folders; if False, only print the plan.
    """
    pairs = unacceptable_subjects()
    print(f"{len(pairs)} unacceptable subject(s) in {RATINGS_CSV.name}.")

    moved = skipped = 0
    for src, dst in plan_moves(pairs):
        if dst.exists():
            print(f"  [skip] already excluded: {dst.relative_to(WORK_DIR)}")
            skipped += 1
            continue
        if not src.exists():
            print(f"  [skip] source missing: {src.relative_to(WORK_DIR)}")
            skipped += 1
            continue
        print(f"  {'[move]' if apply else '[plan]'} {src.relative_to(WORK_DIR)} "
              f"-> excluded_coreg/{dst.relative_to(EXCLUDED_DIR)}")
        if apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved += 1

    if apply:
        print(f"\nDone. {moved} moved, {skipped} skipped.")
    else:
        print(f"\nDry run: nothing moved ({skipped} would be skipped). "
              f"Re-run with --apply to move.")


def main() -> None:
    """Parse arguments and run the quarantine (dry run unless --apply)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true",
                        help="actually move the folders (default: dry run)")
    args = parser.parse_args()
    exclude(args.apply)


if __name__ == "__main__":
    main()

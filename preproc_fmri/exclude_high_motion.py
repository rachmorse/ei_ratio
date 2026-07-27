"""Move subjects with high in scanner motion out of the preproc set.

Computes each subject's mean framewise displacement from the SPM
realignment parameters and moves anyone above the threshold into 
excluded_fwd/, keeping the <cohort>/<subject> layout.

Runs as a dry run by default and changes nothing. Pass --apply to move.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

# Paths
REPO = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
WORK_DIR = REPO / "data" / "fmri" / "preproc"
EXCLUDED_DIR = WORK_DIR / "excluded_fwd"

COHORTS = ("adni", "bacs")
RP_GLOB = "*/rest_*/rp_*.txt"      # SPM realignment params, per subject/session

MEAN_FD_THRESHOLD = 0.5            # mm for exclusion
ROTATION_RADIUS = 50.0             # default


def mean_fd(rp_file: Path) -> float:
    """Compute mean framewise displacement from one realignment file.

    Args:
        rp_file (Path): Path to an SPM rp_*.txt file (6 columns: 3 mm, 3 radians).

    Returns:
        float: The mean FD across frames, in millimetres.
    """
    rp = np.loadtxt(rp_file)[:, :6].astype(float)
    rp[:, 3:6] *= ROTATION_RADIUS
    fd = np.abs(np.diff(rp, axis=0)).sum(axis=1)
    return float(fd.mean())


def high_motion_subjects() -> list[tuple[str, str, float]]:
    """Find subjects whose mean FD exceeds the threshold.

    Returns:
        list[tuple[str, str, float]]: The (cohort, subject, mean_fd) triples above MEAN_FD_THRESHOLD.
    """
    flagged = []
    for cohort in COHORTS:
        for rp_file in sorted((WORK_DIR / cohort).glob(RP_GLOB)):
            subject = rp_file.relative_to(WORK_DIR / cohort).parts[0]
            fd = mean_fd(rp_file)
            if fd > MEAN_FD_THRESHOLD:
                flagged.append((cohort, subject, fd))
    return flagged


def plan_moves(triples: list[tuple[str, str, float]]) -> list[tuple[Path, Path]]:
    """Build the source/destination folder pairs for a set of subjects.

    Args:
        triples (list[tuple[str, str, float]]): The (cohort, subject, mean_fd) triples to quarantine.

    Returns:
        list[tuple[Path, Path]]: One (source, destination) folder pair per subject, mapping the
            preproc folder to its place under excluded_fwd/.
    """
    return [(WORK_DIR / cohort / subject, EXCLUDED_DIR / cohort / subject)
            for cohort, subject, _ in triples]


def exclude(apply: bool) -> None:
    """Print the plan and optionally carry it out.

    Subjects whose destination already exists or whose source folder is missing
    are skipped, so the script can be re-run.

    Args:
        apply (bool): If True, move the folders; if False, only print the plan.
    """
    triples = high_motion_subjects()
    print(f"{len(triples)} subject(s) with mean FD > {MEAN_FD_THRESHOLD} mm.")

    moved = skipped = 0
    for (src, dst), (cohort, subject, fd) in zip(plan_moves(triples), triples):
        if dst.exists():
            print(f"  [skip] already excluded: {dst.relative_to(WORK_DIR)}")
            skipped += 1
            continue
        if not src.exists():
            print(f"  [skip] source missing: {src.relative_to(WORK_DIR)}")
            skipped += 1
            continue
        print(f"  {'[move]' if apply else '[plan]'} {src.relative_to(WORK_DIR)} "
              f"(FD={fd:.3f}) -> excluded_fwd/{dst.relative_to(EXCLUDED_DIR)}")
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

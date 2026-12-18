"""Move subjects with high in scanner motion out (above MEAN_FD_THRESHOLD)
into excluded_fwd/.

Runs as a dry run by default. Pass --apply to move.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qc_common import move_to_excluded

from config import COHORTS, EXCLUDED_FD_DIR, MEAN_FD_THRESHOLD, MOTION_PARAMS, PREPROC_DIR
from shared.fmri_preproc import COREG_PREFIX
from shared.log_utils import run_log_path, setup_logging

# Configure
DEBUG = False  # Show debug messages

ROTATION_RADIUS = 50.0  # mm, head-sphere radius that turns rotations (radians) into mm


def framewise_displacement(rp_file: Path) -> np.ndarray:
    """Compute the framewise displacement of each frame from one realignment file.

    Args:
        rp_file: Path to an SPM rp_*.txt file (6 columns: 3 mm, 3 radians).

    Returns:
        The FD of each frame after the first, in millimetres.
    """
    rp = np.loadtxt(rp_file)[:, :6].astype(float)
    rp[:, 3:6] *= ROTATION_RADIUS
    return np.abs(np.diff(rp, axis=0)).sum(axis=1)


def mean_fd(rp_file: Path) -> float:
    """Compute mean framewise displacement from one realignment file.

    Args:
        rp_file: Path to an SPM rp_*.txt file (6 columns: 3 mm, 3 radians).

    Returns:
        The mean FD across frames, in millimetres.
    """
    return float(framewise_displacement(rp_file).mean())


def high_motion_subjects() -> list[tuple[str, str, float]]:
    """Find subjects whose mean FD exceeds the threshold.

    Returns:
        The (cohort, subject, mean_fd) triples above MEAN_FD_THRESHOLD.
    """
    flagged = []
    for cohort in COHORTS:
        pattern = MOTION_PARAMS.format(cohort=cohort, subject="*", coreg=COREG_PREFIX[cohort])
        for rp_file in sorted(PREPROC_DIR.glob(pattern)):
            subject = rp_file.parents[1].name
            fd = mean_fd(rp_file)
            if fd > MEAN_FD_THRESHOLD:
                flagged.append((cohort, subject, fd))
    return flagged


def main() -> None:
    """Parse arguments and run the quarantine (dry run unless --apply)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="actually move the folders (default: dry run)")
    args = parser.parse_args()
    setup_logging(run_log_path(__file__, "exclude_high_motion", None), DEBUG)

    triples = high_motion_subjects()
    print(f"{len(triples)} subject(s) with mean FD > {MEAN_FD_THRESHOLD} mm.")
    move_to_excluded(
        [(cohort, subject, f"(FD={fd:.3f}) ") for cohort, subject, fd in triples], EXCLUDED_FD_DIR, args.apply
    )


if __name__ == "__main__":
    main()

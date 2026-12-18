"""Move subjects rated "unacceptable" in coreg QC into
excluded_coreg/.

Runs as a dry run by default and changes nothing. Pass --apply to move.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qc_common import move_to_excluded

from config import COREG_RATINGS_CSV, EXCLUDED_COREG_DIR
from shared.log_utils import run_log_path, setup_logging

# Configure
DEBUG = False  # Show debug messages

UNACCEPTABLE = "unacceptable"


def unacceptable_subjects() -> list[tuple[str, str]]:
    """Find the subjects rated unacceptable in the ratings CSV.

    Returns:
        The (cohort, subject) pairs with an "unacceptable" rating.
    """
    df = pd.read_csv(COREG_RATINGS_CSV)
    bad = df[df["rating"] == UNACCEPTABLE]
    return list(zip(bad["cohort"], bad["subject"]))


def main() -> None:
    """Parse arguments and run the quarantine (dry run unless --apply)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="actually move the folders (default: dry run)")
    args = parser.parse_args()
    setup_logging(run_log_path(__file__, "exclude_unacceptable", None), DEBUG)

    pairs = unacceptable_subjects()
    print(f"{len(pairs)} unacceptable subject(s) in {COREG_RATINGS_CSV.name}.")
    move_to_excluded([(cohort, subject, "") for cohort, subject in pairs], EXCLUDED_COREG_DIR, args.apply)


if __name__ == "__main__":
    main()

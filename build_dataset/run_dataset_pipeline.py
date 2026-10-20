"""Runs the compiled dataset and every script that adds columns onto it, in order.

Each step rewrites data/compiled_dataset.csv, so rerunning compile_dataset.py
alone drops everything the later steps added.

Pass step names to run part of the chain, e.g.
    python run_dataset_pipeline.py add_mmse pet_qc_flags apply_qc_exclusions
"""

import subprocess
import sys
import time
from pathlib import Path

# Configure
STEP_DIR = Path(__file__).resolve().parent

# Each step depends on the columns the earlier ones wrote so the order matters
STEPS = [
    STEP_DIR / "compile_dataset.py",      # builds the dataset
    STEP_DIR / "meta_temporal_roi.py",    # adds meta temporal H and SUVR
    STEP_DIR / "add_mmse.py",             # adds MMSE and its slope
    STEP_DIR / "pet_qc_flags.py",         # flags the scans to exclude
    STEP_DIR / "apply_qc_exclusions.py",  # drops them and refits change
    STEP_DIR / "harmonize_combat.py",     # runs ComBat on fMRI data
]


def run_step(script: Path) -> float:
    """Runs one step, exiting the pipeline if it fails.

    Args:
        script (Path): Script to run.

    Returns:
        float: Elapsed minutes.
    """
    print(f"\n========== {script.stem} ==========", flush=True)
    start  = time.time()
    result = subprocess.run([sys.executable, str(script)], check=False, cwd=script.parent)
    if result.returncode != 0:
        sys.exit(f"\nERROR: {script.stem} failed (exit {result.returncode}). Stopping.")
    return (time.time() - start) / 60


def main(names: list) -> None:
    """Runs the named steps or the whole pipeline if none are named.

    Args:
        names (list): Step names without the .py suffix.
    """
    steps = [s for s in STEPS if s.stem in names] if names else STEPS

    unknown = set(names) - {s.stem for s in STEPS}
    if unknown:
        sys.exit(f"Unknown step(s): {', '.join(unknown)}. "
                 f"Available: {', '.join(s.stem for s in STEPS)}")

    print("-------------------------")
    print(f"Compiled dataset pipeline: {', '.join(s.stem for s in steps)}")
    print("-------------------------")

    times = [run_step(s) for s in steps]

    print(f"\nPipeline done in {sum(times):.1f} min")
    for step, minutes in zip(steps, times, strict=True):
        print(f"  {step.stem:<20} {minutes:>6.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])

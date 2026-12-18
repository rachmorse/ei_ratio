"""Run native-space CONN denoising for one subject.

Per subject the steps are:
    0. Skip if the output already exists (unless --force) or inputs aren't ready.
    1. Read the manifest row and confirm all native inputs exist.
    2. Unzip the s8 functional into scratch, because CONN and SPM cannot read
       gz NIfTI.
    3. Run CONN Setup (ART) plus Denoising via MATLAB.
    4. Gzip the denoised 4D into the subject's rest_1 as ds8<base>.nii.gz.
    5. Delete the scratch project unless --keep is passed.

Run one subject with:
    python conn_setup/run_conn_denoise.py B00-001

    --all runs every manifest row in this one process.
    --jobs allows parallel processing with single-threaded MATLAB:
    python conn_setup/run_conn_denoise.py --all --jobs 5
"""

import argparse
import fcntl
import getpass
import gzip
import hashlib
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CONN_MANIFEST, CONN_PATH, LOG_ROOT, MATLAB, PREPROC_DIR, SPM_PATH
from shared.log_utils import run_log_path, setup_logging, summary_entry, summary_text

# Configure
DEBUG = False  # Show debug messages

CONN_SETUP = Path(__file__).resolve().parent  # holds conn_denoise_subject.m
MATLAB_LOG_DIR = LOG_ROOT / "conn_setup"  # MATLAB output of each subject
DOC_FILE = PREPROC_DIR / "conn_denoise_dataset_description.json"

INPUT_COLS = ["functional", "unsmoothed", "structural", "grey", "white", "csf", "motion"]

# Result of one subject: (subject, status, message)
Result = tuple[str, str, str]
FAILED_STATUSES = ("failed",)
LOG_LEVELS = {"skipped": logging.WARNING, "failed": logging.ERROR}

logger = logging.getLogger(__name__)


def load_row(subject: str) -> pd.Series:
    """Return the manifest row for a subject ID.

    Args:
        subject: Subject ID to look up.

    Returns:
        The matching manifest row.

    Raises:
        SystemExit: If no row matches.
    """
    df = read_manifest()
    matches = df[df["subject"] == subject]
    if matches.empty:
        sys.exit(f"Subject {subject} not in manifest")
    return matches.iloc[0]


def read_manifest() -> pd.DataFrame:
    """Read the CONN manifest.

    Returns:
        One row per subject.

    Raises:
        SystemExit: If the manifest is missing.
    """
    if not CONN_MANIFEST.exists():
        sys.exit(f"Manifest not found: {CONN_MANIFEST}. Run build_denoise_manifest.py first.")
    return pd.read_csv(CONN_MANIFEST)


def missing_inputs(row: pd.Series) -> list[str]:
    """Return the subject's input files that don't exist (empty if all present).

    Args:
        row: Manifest row.

    Returns:
        Paths of missing inputs.
    """
    return [row[col] for col in INPUT_COLS if not Path(row[col]).exists()]


def _gunzip(src: str, dest_dir: Path) -> Path:
    """Unzip a .nii.gz into dest_dir because CONN and SPM cannot read gzip.

    Args:
        src: Path to a gzipped NIfTI.
        dest_dir: Directory to write the unzipped .nii into.

    Returns:
        The unzipped .nii file.
    """
    out = dest_dir / Path(src).name[:-3]  # drop .gz
    with gzip.open(src, "rb") as fi, open(out, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    return out


@contextmanager
def _locked(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive lock to make concurrent --jobs workers update the doc one at a time."""
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def write_dataset_description(facts: dict[str, Any], subject: str) -> None:
    """Write a BIDS compliant dataset-description for the CONN run.

    Args:
        facts: CONN-side facts (parameters) read back from conn_denoise_subject.m.
        subject: Subject ID that just completed, appended to SubjectsProcessed.
    """
    # Render CONN's numeric option codes as words to make the JSON explain itself
    voxelres = {3: "same as functionals (native grid)"}
    voxelmask = {2: "subject-specific implicit mask"}
    detrend = {0: "none", 1: "linear", 2: "quadratic", 3: "cubic"}
    order = {1: "regression then filtering", 2: "simultaneous"}

    def _regressor(dim: str, deriv: int) -> str:
        if str(dim).lower() == "inf":
            base = "all outlier scans"
        else:
            base = f"{dim} component" + ("" if str(dim) == "1" else "s")
        return base + (" + first derivative" if deriv else "")

    # One readable entry per confound instead of three parallel arrays
    confound_regressors = {
        name: _regressor(dim, d)
        for name, dim, d in zip(facts.get("confounds", []), facts.get("dimensions", []), facts.get("derivatives", []))
    }
    # aCompCor source check, tissue masks only
    aco_source = {
        name: ("unsmoothed dataset" if ds == 1 else "smoothed primary")
        for name, ds in zip(facts.get("roi_names", []), facts.get("roi_dataset", []))
        if name.strip() in ("Grey Matter", "White Matter", "CSF")
    }

    config = {
        "PipelineName": "hurst_exponent/conn_setup/run_conn_denoise.py",
        "Software": {
            "CONN": facts.get("conn_version", "unknown"),
            "SPM": facts.get("spm_version", "unknown"),
            "MATLAB": facts.get("matlab_version", "unknown"),
        },
        "ARTthresholds": {"global_signal_SD": facts["art_thresholds"][0], "motion_mm": facts["art_thresholds"][1]},
        "VoxelResolution": voxelres.get(facts.get("voxelresolution"), facts.get("voxelresolution")),
        "VoxelMask": voxelmask.get(facts.get("voxelmask"), facts.get("voxelmask")),
        "Denoising": {
            "confound_regressors": confound_regressors,
            "detrending": detrend.get(facts.get("detrending"), facts.get("detrending")),
            "filter": f"high-pass {facts.get('highpass_hz')} Hz (no low-pass)",
            "order": order.get(facts.get("regbp"), facts.get("regbp")),
        },
        "aCompCor": {
            "tissue_source": aco_source,
            "note": "WM/CSF noise components extracted from the unsmoothed data",
        },
    }
    signature = hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    DOC_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _locked(DOC_FILE.with_suffix(".lock")):
        doc = None
        if DOC_FILE.exists():
            try:
                doc = json.loads(DOC_FILE.read_text())
            except (OSError, ValueError):
                doc = None
        # Config changed since the existing doc: archive it and start fresh
        if doc is not None and doc.get("ConfigSignature") != signature:
            DOC_FILE.replace(DOC_FILE.with_name(f"{DOC_FILE.stem}_{doc.get('RunDate', 'archived')}.json"))
            doc = None
        if doc is None:
            doc = {
                "Name": f"Native CONN denoising {now}",
                "BIDSVersion": "1.10.1",
                "ConfigSignature": signature,
                "RunOnMachine": socket.gethostname(),
                "RunByUser": getpass.getuser(),
                "RunDate": now,
                "PipelineDescription": config,
                "SubjectsProcessed": [],
            }

        if subject not in doc["SubjectsProcessed"]:
            doc["SubjectsProcessed"] = sorted(doc["SubjectsProcessed"] + [subject])
        doc["LastUpdated"] = now

        tmp = DOC_FILE.with_name(f"{DOC_FILE.name}.{os.getpid()}.tmp")  # unique per task
        tmp.write_text(json.dumps(doc, indent=2))
        tmp.replace(DOC_FILE)  # atomic. A reader never sees a partial file
    print(f"Recorded {subject} in {DOC_FILE.name}")


def run_subject(row: pd.Series, scratch_base: Path, keep: bool) -> Path:
    """Build, run, and remove one CONN denoising project.

    Args:
        row: Manifest row with input paths, RT (TR), and output path.
        scratch_base: Base directory for the local scratch project.
        keep: Leave the scratch project in place for debugging if True.

    Returns:
        The written ds8 denoised 4D in the subject's rest_1 folder.

    Raises:
        RuntimeError: If MATLAB fails or no denoised output is produced.
    """
    subject = row["subject"]
    out_ds8 = Path(row["out_ds8"])
    MATLAB_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = MATLAB_LOG_DIR / f"conn_denoise_{subject}.log"

    proj_dir = Path(tempfile.mkdtemp(prefix=f"conn_{subject}_", dir=scratch_base))
    try:
        # Unzip the s8 functional into scratch
        local_func = _gunzip(row["functional"], proj_dir)
        local_unsmoothed = _gunzip(row["unsmoothed"], proj_dir)

        # MATLAB records the denoised NIfTI path here to let us gzip it directly
        pathfile = proj_dir / "denoised_nii.txt"
        doc_file = proj_dir / "conn_doc.json"
        params = {
            "spm_path": str(SPM_PATH),
            "conn_path": str(CONN_PATH),
            "project_file": str(proj_dir / f"conn_{subject}.mat"),
            "rt": float(row["rt"]),
            "functional": str(local_func),
            "unsmoothed": str(local_unsmoothed),
            "structural": row["structural"],
            "grey": row["grey"],
            "white": row["white"],
            "csf": row["csf"],
            "motion": row["motion"],
            "out_pathfile": str(pathfile),
            "doc_pathfile": str(doc_file),
        }
        json_path = proj_dir / "params.json"
        json_path.write_text(json.dumps(params, indent=2))

        call = f"addpath('{CONN_SETUP}'); conn_denoise_subject('{json_path}')"
        args = [MATLAB, "-nodisplay", "-nosplash", "-singleCompThread", "-batch", call]
        # CONN renders QC figures. Force headless Qt to keep MATLAB from crashing on
        # nodes without a display
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
        env.pop("DISPLAY", None)
        print(f"=== {subject} ({row['cohort']}) running CONN denoise ===")
        with open(log_path, "w") as log:
            result = subprocess.run(args, check=False, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode != 0 or not pathfile.exists():
            raise RuntimeError(f"MATLAB failed (see {log_path})")

        denoised_nii = Path(pathfile.read_text().strip())
        if not denoised_nii.exists():
            raise RuntimeError(f"denoised NIfTI not found at {denoised_nii}")

        # Record the settings before saving the ds8. A failure here leaves no ds8 for a rerun to skip
        write_dataset_description(json.loads(doc_file.read_text()), subject)

        # Stream-gzip the denoised 4D into rest_1 as ds8<base>.nii.gz
        out_ds8.parent.mkdir(parents=True, exist_ok=True)
        with open(denoised_nii, "rb") as fi, gzip.open(out_ds8, "wb") as fo:
            shutil.copyfileobj(fi, fo)

        print(f"=== {subject} done -> {out_ds8} ===")
        return out_ds8
    finally:
        # Remove CONN's eroded aCompCor tissue masks left in struct_1
        for col in ("grey", "white", "csf"):
            mask = Path(row[col])
            mask.with_name("e" + mask.name).unlink(missing_ok=True)
        if keep:
            print(f"Kept scratch project at {proj_dir}")
        else:
            shutil.rmtree(proj_dir, ignore_errors=True)


def process_row(row: pd.Series, scratch_base: Path, keep: bool, force: bool) -> Result:
    """Denoise one manifest row (one subject), skipping if already done or inputs aren't ready.

    Runs in a worker thread with --jobs. Errors are returned in the message for the main thread to log.

    Args:
        row: Manifest row to process.
        scratch_base: Base directory for the local scratch project.
        keep: Leave the scratch project in place for debugging if True.
        force: Re-denoise even if the output already exists.

    Returns:
        (subject, status, message). Status is "done", "already_done", "skipped", or "failed".
    """
    subject = row["subject"]
    if not force and Path(row["out_ds8"]).exists():
        print(f"=== {subject} already done -> {Path(row['out_ds8']).name} ===")
        return (subject, "already_done", row["out_ds8"])
    missing = missing_inputs(row)
    if missing:
        # Not ready. Skip cleanly instead of failing
        joined = "\n  ".join(missing)
        return (subject, "skipped", f"inputs not ready:\n  {joined}")
    try:
        out_ds8 = run_subject(row, scratch_base, keep)
    except (OSError, RuntimeError, ValueError) as e:
        # In batch mode one bad subject will not abort the rest
        return (subject, "failed", f"CONN denoising failed: {e}\n{traceback.format_exc()}")
    return (subject, "done", str(out_ds8))


def main() -> None:
    """Parse arguments, denoise the selected subject(s), and print the summary of successful and failed subjects."""
    ap = argparse.ArgumentParser(description="Native CONN denoising")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("subject", nargs="?", help="Subject ID from the manifest")
    group.add_argument("--all", action="store_true", help="Process every row in the manifest")
    ap.add_argument("--jobs", type=int, default=1, help="Subjects to denoise concurrently with --all (default 1)")
    ap.add_argument("--scratch", default=tempfile.gettempdir(), help="Base dir for the local scratch project")
    ap.add_argument("--keep", action="store_true", help="Leave the scratch project in place for debugging")
    ap.add_argument("--force", action="store_true", help="Re-denoise even if the output already exists")
    a = ap.parse_args()
    setup_logging(run_log_path(__file__, "run_conn_denoise", None, a.subject), DEBUG)

    scratch_base = Path(a.scratch)
    scratch_base.mkdir(parents=True, exist_ok=True)
    started = datetime.now()

    rows = [row for _, row in read_manifest().iterrows()] if a.all else [load_row(a.subject)]
    print(f"Processing {len(rows)} subjects, {a.jobs} at a time")
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = [pool.submit(process_row, row, scratch_base, a.keep, a.force) for row in rows]
        results = [fut.result() for fut in as_completed(futures)]

    # Log the warnings and errors returned by process_row
    for subject, status, message in results:
        if status in LOG_LEVELS:
            logger.log(LOG_LEVELS[status], f"{subject}: {message}")

    counts = {status: sum(r[1] == status for r in results) for status in ("done", "already_done", "skipped", "failed")}
    print(
        f"done this run={counts['done']} already done={counts['already_done']} "
        f"skipped={counts['skipped']} failed={counts['failed']}"
    )

    entries: list[dict[str, Any]] = []
    cohort_of = {row["subject"]: row["cohort"] for row in rows}
    for cohort in dict.fromkeys(cohort_of.values()):
        cohort_results = [r for r in results if cohort_of[r[0]] == cohort]
        failed = [subject for subject, status, _msg in cohort_results if status in FAILED_STATUSES]
        entries.append(summary_entry(__file__, cohort, None, len(cohort_results) - len(failed), failed))
    print(summary_text(entries, None))
    print(f"Elapsed: {datetime.now() - started}")


if __name__ == "__main__":
    main()

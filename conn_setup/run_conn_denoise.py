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

The optional --index form selects a manifest row by position, for the Slurm
job array:
    python conn_setup/run_conn_denoise.py --index 0

Without Slurm, --all runs every manifest row in this one process, with --jobs
subjects denoised concurrently (each subject is single-threaded MATLAB):
    python conn_setup/run_conn_denoise.py --all --jobs 5
"""

import argparse
import fcntl
import getpass
import gzip
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO       = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
CONN_SETUP = REPO / "conn_setup"
MANIFEST   = CONN_SETUP / "conn_denoise_manifest.csv"
LOG_DIR    = CONN_SETUP / "logs"
DOC_FILE   = REPO / "data" / "fmri" / "preproc" / "conn_denoise_dataset_description.json"

SPM_PATH   = "/home/jagust/ziontzja/matlab/spm12"
CONN_PATH  = "/home/jagust/ziontzja/matlab/conn"
MATLAB     = "matlab"

INPUT_COLS = ["functional", "unsmoothed", "structural", "grey", "white", "csf", "motion"]


def load_row(subject: str = None, index: int = None) -> pd.Series:
    """Return the manifest row for a subject ID or row index.

    Args:
        subject (str): Subject ID to look up, or None.
        index (int): Manifest row position to look up, or None.

    Returns:
        pd.Series: The matching manifest row.

    Raises:
        SystemExit: If the manifest is missing or no row matches.
    """
    if not MANIFEST.exists():
        sys.exit(f"Manifest not found: {MANIFEST}. Run build_denoise_manifest.py first.")
    df = pd.read_csv(MANIFEST)
    if index is not None:
        if not 0 <= index < len(df):
            print(f"--index {index} out of range (0..{len(df) - 1}); nothing to do")
            sys.exit(0)   # array wider than manifest: skip, don't fail the task
        return df.iloc[index]
    matches = df[df["subject"] == subject]
    if matches.empty:
        sys.exit(f"Subject {subject} not in manifest")
    return matches.iloc[0]


def missing_inputs(row: pd.Series) -> list:
    """Return the subject's input files that don't exist (empty if all present).

    Args:
        row (pd.Series): Manifest row.

    Returns:
        list: Paths of missing inputs.
    """
    return [row[col] for col in INPUT_COLS if not Path(row[col]).exists()]


def _gunzip(src: str, dest_dir: Path) -> Path:
    """Unzip a .nii.gz into dest_dir, because CONN and SPM cannot read gzip.

    Args:
        src (str): Path to a gzipped NIfTI.
        dest_dir (Path): Directory to write the unzipped .nii into.

    Returns:
        Path: The unzipped .nii file.
    """
    out = dest_dir / Path(src).name[:-3]   # drop .gz
    with gzip.open(src, "rb") as fi, open(out, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    return out


@contextmanager
def _locked(lock_path: Path):
    """Hold an exclusive lock so concurrent array tasks update the doc serially."""
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def write_dataset_description(facts: dict, subject: str) -> None:
    """Write a BIDS compliant dataset-description for the CONN run.

    Args:
        facts (dict): CONN-side facts (parameters) read back from conn_denoise_subject.m.
        subject (str): Subject ID that just completed, appended to SubjectsProcessed.
    """
    # Render CONN's numeric option codes as words so the JSON explains itself.
    voxelres  = {3: "same as functionals (native grid)"}
    voxelmask = {2: "subject-specific implicit mask"}
    detrend   = {0: "none", 1: "linear", 2: "quadratic", 3: "cubic"}
    order     = {1: "regression then filtering", 2: "simultaneous"}

    def _regressor(dim, deriv):
        if str(dim).lower() == "inf":
            base = "all outlier scans"
        else:
            base = f"{dim} component" + ("" if str(dim) == "1" else "s")
        return base + (" + first derivative" if deriv else "")

    # One readable entry per confound instead of three parallel arrays.
    confound_regressors = {
        name: _regressor(dim, d)
        for name, dim, d in zip(facts.get("confounds", []),
                                facts.get("dimensions", []),
                                facts.get("derivatives", []))
    }
    # aCompCor source check, tissue masks only.
    aco_source = {
        name: ("unsmoothed dataset" if ds == 1 else "smoothed primary")
        for name, ds in zip(facts.get("roi_names", []), facts.get("roi_dataset", []))
        if name.strip() in ("Grey Matter", "White Matter", "CSF")
    }

    config = {
        "PipelineName":    "hurst_exponent/conn_setup/run_conn_denoise.py",
        "Software": {
            "CONN":   facts.get("conn_version", "unknown"),
            "SPM":    facts.get("spm_version", "unknown"),
            "MATLAB": facts.get("matlab_version", "unknown"),
        },
        "ARTthresholds":   {"global_signal_SD": facts["art_thresholds"][0],
                            "motion_mm":        facts["art_thresholds"][1]},
        "VoxelResolution": voxelres.get(facts.get("voxelresolution"), facts.get("voxelresolution")),
        "VoxelMask":       voxelmask.get(facts.get("voxelmask"), facts.get("voxelmask")),
        "Denoising": {
            "confound_regressors": confound_regressors,
            "detrending": detrend.get(facts.get("detrending"), facts.get("detrending")),
            "filter":     f"high-pass {facts.get('highpass_hz')} Hz (no low-pass)",
            "order":      order.get(facts.get("regbp"), facts.get("regbp")),
        },
        "aCompCor": {
            "tissue_source": aco_source,
            "note":          "WM/CSF noise components extracted from the unsmoothed data",
        },
    }
    signature = hashlib.sha1(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:8]
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    DOC_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _locked(DOC_FILE.with_suffix(".lock")):
        doc = None
        if DOC_FILE.exists():
            try:
                doc = json.loads(DOC_FILE.read_text())
            except Exception:
                doc = None
        # Config changed since the existing doc: archive it and start fresh.
        if doc is not None and doc.get("ConfigSignature") != signature:
            DOC_FILE.replace(DOC_FILE.with_name(
                f"{DOC_FILE.stem}_{doc.get('RunDate', 'archived')}.json"))
            doc = None
        if doc is None:
            doc = {
                "Name":            f"Native CONN denoising {now}",
                "BIDSVersion":     "1.10.1",
                "ConfigSignature": signature,
                "RunOnMachine":    socket.gethostname(),
                "RunByUser":       getpass.getuser(),
                "RunDate":         now,
                "PipelineDescription": config,
                "SubjectsProcessed": [],
            }

        if subject not in doc["SubjectsProcessed"]:
            doc["SubjectsProcessed"] = sorted(doc["SubjectsProcessed"] + [subject])
        doc["LastUpdated"] = now

        tmp = DOC_FILE.with_name(f"{DOC_FILE.name}.{os.getpid()}.tmp")  # unique per task
        tmp.write_text(json.dumps(doc, indent=2))
        tmp.replace(DOC_FILE)   # atomic, so a reader never sees a partial file
    print(f"Recorded {subject} in {DOC_FILE.name}")


def run_subject(row: pd.Series, scratch_base: Path, keep: bool) -> Path:
    """Build, run, and remove one CONN denoising project.

    Args:
        row (pd.Series): Manifest row with input paths, RT, and output path.
        scratch_base (Path): Base directory for the node-local scratch project.
        keep (bool): If True, leave the scratch project in place for debugging.

    Returns:
        Path: The written ds8 denoised 4D in the subject's rest_1 folder.

    Raises:
        RuntimeError: If MATLAB fails or no denoised output is produced.
    """
    subject = row["subject"]
    out_ds8 = Path(row["out_ds8"])
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"conn_denoise_{subject}.log"

    proj_dir = Path(tempfile.mkdtemp(prefix=f"conn_{subject}_", dir=scratch_base))
    try:
        # Unzip the s8 functional into scratch
        local_func = _gunzip(row["functional"], proj_dir)
        local_unsmoothed = _gunzip(row["unsmoothed"], proj_dir)

        # MATLAB records the denoised NIfTI path here, so we gzip it directly
        pathfile = proj_dir / "denoised_nii.txt"
        doc_file = proj_dir / "conn_doc.json"
        params = {
            "spm_path":     SPM_PATH,
            "conn_path":    CONN_PATH,
            "project_file": str(proj_dir / f"conn_{subject}.mat"),
            "rt":           float(row["rt"]),
            "functional":   str(local_func),
            "unsmoothed":   str(local_unsmoothed),
            "structural":   row["structural"],
            "grey":         row["grey"],
            "white":        row["white"],
            "csf":          row["csf"],
            "motion":       row["motion"],
            "out_pathfile": str(pathfile),
            "doc_pathfile": str(doc_file),
        }
        json_path = proj_dir / "params.json"
        json_path.write_text(json.dumps(params, indent=2))

        call = (f"addpath('{CONN_SETUP}'); conn_denoise_subject('{json_path}')")
        args = [MATLAB, "-nodisplay", "-nosplash", "-singleCompThread", "-batch", call]
        # CONN renders QC figures; force headless Qt so MATLAB doesn't crash on
        # nodes without a display.
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
        env.pop("DISPLAY", None)
        print(f"=== {subject} ({row['cohort']}) running CONN denoise ===")
        with open(log_path, "w") as log:
            result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode != 0 or not pathfile.exists():
            raise RuntimeError(f"{subject}: MATLAB failed, see {log_path}")

        denoised_nii = Path(pathfile.read_text().strip())
        if not denoised_nii.exists():
            raise RuntimeError(f"{subject}: denoised NIfTI not found at {denoised_nii}")

        # Stream-gzip the denoised 4D into rest_1 as ds8<base>.nii.gz.
        out_ds8.parent.mkdir(parents=True, exist_ok=True)
        with open(denoised_nii, "rb") as fi, gzip.open(out_ds8, "wb") as fo:
            shutil.copyfileobj(fi, fo)

        if doc_file.exists():
            try:
                write_dataset_description(json.loads(doc_file.read_text()), subject)
            except Exception as e:
                print(f"WARNING: dataset description not written: {e}")

        print(f"=== {subject} done -> {out_ds8} ===")
        return out_ds8
    finally:
        # Remove CONN's eroded aCompCor tissue masks left in struct_1.
        for col in ("grey", "white", "csf"):
            mask = Path(row[col])
            mask.with_name("e" + mask.name).unlink(missing_ok=True)
        if keep:
            print(f"Kept scratch project at {proj_dir}")
        else:
            shutil.rmtree(proj_dir, ignore_errors=True)


def process_row(row: pd.Series, scratch_base: Path, keep: bool, force: bool) -> str:
    """Denoise one manifest row, skipping if already done or inputs aren't ready.

    Args:
        row (pd.Series): Manifest row to process.
        scratch_base (Path): Base directory for the node-local scratch project.
        keep (bool): If True, leave the scratch project in place for debugging.
        force (bool): Re-denoise even if the output already exists.

    Returns:
        str: One of "done", "skipped", or "failed".
    """
    subject = row["subject"]
    if not force and Path(row["out_ds8"]).exists():
        print(f"=== {subject} already done -> {Path(row['out_ds8']).name} ===")
        return "skipped"
    missing = missing_inputs(row)
    if missing:
        # Not ready, skip cleanly, don't fail.
        joined = "\n  ".join(missing)
        print(f"=== {subject} skipped: inputs not ready ===\n  {joined}")
        return "skipped"
    try:
        run_subject(row, scratch_base, keep)
        return "done"
    except Exception as e:
        # In batch mode one bad subject must not abort the rest.
        print(f"=== {subject} FAILED: {e} ===")
        return "failed"


def main() -> None:
    """Parse arguments and denoise the selected subject(s)."""
    ap = argparse.ArgumentParser(description="Native CONN denoising")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("subject", nargs="?", help="Subject ID from the manifest")
    group.add_argument("--index", type=int, help="Manifest row position (for job arrays)")
    group.add_argument("--all", action="store_true",
                       help="Process every row in the manifest (replaces the Slurm array)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="Subjects to denoise concurrently with --all (default 1)")
    ap.add_argument("--scratch", default=tempfile.gettempdir(),
                    help="Base dir for the node-local scratch project")
    ap.add_argument("--keep", action="store_true",
                    help="Leave the scratch project in place for debugging")
    ap.add_argument("--force", action="store_true",
                    help="Re-denoise even if the output already exists")
    a = ap.parse_args()

    scratch_base = Path(a.scratch)
    scratch_base.mkdir(parents=True, exist_ok=True)
    started = datetime.now()

    if a.all:
        df = pd.read_csv(MANIFEST) if MANIFEST.exists() else None
        if df is None:
            sys.exit(f"Manifest not found: {MANIFEST}. Run build_denoise_manifest.py first.")
        rows = [df.iloc[i] for i in range(len(df))]
        print(f"Processing {len(rows)} subjects, {a.jobs} at a time")
        counts = {"done": 0, "skipped": 0, "failed": 0}
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            futures = {pool.submit(process_row, row, scratch_base, a.keep, a.force): row
                       for row in rows}
            for fut in as_completed(futures):
                counts[fut.result()] += 1
        print(f"Done={counts['done']} skipped={counts['skipped']} failed={counts['failed']}")
    else:
        row = load_row(subject=a.subject, index=a.index)
        process_row(row, scratch_base, a.keep, a.force)

    print(f"Elapsed: {datetime.now() - started}")


if __name__ == "__main__":
    main()

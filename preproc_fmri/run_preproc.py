"""Native-space rsfMRI preprocessing for BACS and ADNI. Runs the SPM
steps for every subject. Smoothing is run separately with smooth_fmri.py.

Pipeline steps (run in order per subject. Step 1 is BACS-only):
    1. Slice-time correction - align all slices to a common acquisition time.
    2. Realign               - motion-correct the EPI frames to each other.
    3. Coregister to T1      - align the EPI to the subject's native T1.
    4. Make 4D               - merge the corrected frames into one 4D NIfTI.
    5. Segment T1            - tissue-segment the T1 with SPM priors.
    6. Reslice aparc+aseg    - resample the aparc+aseg parcellation to BOLD space.

EPI prefix key:
    f<subject>_NNNN  raw EPI frame (DICOM->NIfTI for BACS, extracted for ADNI)
    a...             slice-time corrected   (SPM 'a', BACS only)
    r...             realigned              (SPM 'r')
    c...             coregistered to T1     (renamed 'c')
  BACS:  f -> af -> raf -> craf      ADNI (no STC):  f -> rf -> crf

Output key (other files written into struct_1/ and rest_1/):
    c1<T1>.nii                       gray matter probability map  (SPM tissue class 1)
    c2<T1>.nii                       white matter probability map (SPM tissue class 2)
    c3<T1>.nii                       CSF probability map          (SPM tissue class 3)
    <craf|crf><subject>_meanFunc_rest.nii
                                     mean of the realigned EPI frames
    rp_*.txt                         SPM realign motion params, one row per frame.
                                     Can be used for FWD.

Run all subjects with:
    python run_preproc.py
Run a single subject with:
    python run_preproc.py <subject_id>
Run one whole cohort with:
    python run_preproc.py adni      # or bacs
"""

import getpass
import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import traceback
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.filebasedimages import ImageFileError
from nibabel.funcs import four_to_three

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    BACS_SLICE_TIMES,
    BBR_MINCOST,
    COREG_PREFIX,
    EXCLUDED_COREG_DIR,
    EXCLUDED_FD_DIR,
    FSLDIR,
    LUT_PATH,
    MATLAB,
    MEAN_FUNC,
    MOTION_PARAMS,
    PREPROC_BOLD,
    PREPROC_DIR,
    REPO_ROOT,
    RESLICED_ATLAS,
    SPM_PATH,
    SUBJECTS_CSV,
    T1,
    TISSUE_MAP,
)
from shared.fmri_preproc import ACQUISITION, preproc_path
from shared.log_utils import run_log_path, setup_logging, summary_entry, summary_text

# BBR coregistration step in Python, replaces the SPM coregister_to_t1.m call
# SPM NMI was not working well in ADNI with high percentage failing manual QC
sys.path.insert(0, str(Path(__file__).resolve().parent / "pipeline_scripts"))
from coregister_to_t1_bbr import REALIGN_MEAN, coregister_to_t1_bbr
from find_subjects_to_process import bacs_rest_runs

# Configure
MULTI = True
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))  # allow override from SLURM submit script
DEBUG = False  # Show debug messages

# True lets MATLAB use all cores (pair with N_WORKERS=1). False keeps it single-threaded
MATLAB_MULTITHREAD = False

PIPELINE = REPO_ROOT / "preproc_fmri" / "pipeline_scripts"  # the preproc steps
UTILS = REPO_ROOT / "preproc_fmri" / "utilities"  # dirr and SetOriginToCenter_spm12
TPM_PATH = SPM_PATH / "tpm" / "TPM.nii"  # SPM tissue priors

RAW_PREFIX = "f"  # harmonized raw EPI prefix for both cohorts (frames: f<subject>_NNNN)
RAW_FRAME = RAW_PREFIX + "{subject}_{i:04d}.nii"  # one raw EPI frame in the rest folder
# Copy of the recon aparc+aseg, deleted once it is resliced to the BOLD
STAGED_ATLAS = "{cohort}/{subject}/struct_1/{subject}_raparc+aseg.nii"

# Result of one subject: (subject, status, message)
Result = tuple[str, str, str]
FAILED_STATUSES = ("failed",)

# Make FSL tools visible to the MATLAB system() calls
os.environ["FSLDIR"] = str(FSLDIR)
os.environ["FSLOUTPUTTYPE"] = "NIFTI_GZ"
os.environ["PATH"] = f"{FSLDIR}/bin:" + os.environ.get("PATH", "")

logger = logging.getLogger(__name__)


def matlab_call(call: str) -> None:
    """Run one MATLAB pipeline step through ``matlab -batch``.

    Adds SPM, pipeline_scripts, and utilities to the path before the call.

    Args:
        call: MATLAB function call (e.g., "realign('/x',300,'af')").

    Raises:
        RuntimeError: If MATLAB exits non-zero.
    """
    cmd = f"addpath('{SPM_PATH}'); addpath('{PIPELINE}'); addpath('{UTILS}'); " + call
    args = [MATLAB, "-nodisplay", "-nosplash"]
    if not MATLAB_MULTITHREAD:
        args.append("-singleCompThread")
    args += ["-batch", cmd]
    if subprocess.run(args, check=False).returncode != 0:
        raise RuntimeError(f"MATLAB step failed: {call}")


def _write_frames_from_3d(src_files: list[Path], rest_dir: Path, subject: str) -> None:
    """Copy sorted 3D EPIs into rest_dir as harmonized f<subject>_NNNN.nii.
    Specifically to harmonize ADNI data.

    Args:
        src_files: EPI frames in temporal order.
        rest_dir: Destination rest folder.
        subject: Subject ID.
    """
    for i, f in enumerate(src_files, 1):
        shutil.copy(f, rest_dir / RAW_FRAME.format(subject=subject, i=i))


def _write_frames_from_4d(four_d: Path, rest_dir: Path, subject: str) -> None:
    """Split a 4D NIfTI into harmonized f<subject>_NNNN.nii frames.
    Specifically to harmonize BACS data.

    Args:
        four_d: 4D EPI (e.g., from dcm2niix).
        rest_dir: Destination rest folder.
        subject: Subject ID.
    """
    for i, vol in enumerate(four_to_three(nib.load(str(four_d))), 1):
        nib.save(vol, rest_dir / RAW_FRAME.format(subject=subject, i=i))


def _pick_bacs_tgz(session_dir: Path) -> Path:
    """Pick the keep-last baseline SAG resting tarball in a BACS arda session.
    Follows the logic of the lab's BACS_rsdata.py.

    Args:
        session_dir: arda MRI session folder.

    Returns:
        The chosen .tgz (highest-numbered SAG baseline run).
    """
    cands = bacs_rest_runs(session_dir)
    if not cands:
        raise FileNotFoundError(f"no baseline SAG resting tgz in {session_dir}")
    return max(cands, key=lambda f: int(re.search(r"_(\d+)\.tgz$", f.name).group(1)))


def stage_raw(row: pd.Series, rest_dir: Path) -> None:
    """Stage raw EPI frames into rest_dir as f<subject>_NNNN.nii.

    Branches on the ``source`` column:
      jacob      untar ADNI<SID>_all.tgz  -> rename ADNI_*.nii frames
      adni3fmri  copy func/tmp/ADNI_*.nii -> rename frames
      arda       pick baseline SAG tgz -> dcm2niix -> split the 4D into frames

    Args:
        row: Subject row from SUBJECTS_CSV.
        rest_dir: Destination rest folder.
    """
    subject, source = row["id"], row["source"]
    src = Path(row["source_path"])

    if source == "jacob":
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(src) as tar:
                tar.extractall(tmp)
            _write_frames_from_3d(sorted(Path(tmp).rglob("ADNI_*_I*.nii")), rest_dir, subject)

    elif source == "adni3fmri":
        _write_frames_from_3d(sorted(src.glob("ADNI_*_I*.nii")), rest_dir, subject)

    elif source == "arda":
        tgz = _pick_bacs_tgz(src)
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(tgz) as tar:
                tar.extractall(tmp)
            # -d 9 because some BACS tarballs nest DICOMs deeper than dcm2niix's default 5
            subprocess.run(["dcm2niix", "-o", tmp, "-f", "raw4d", "-z", "n", "-d", "9", tmp], check=True)
            four_d = next(Path(tmp).glob("raw4d*.nii"), None)
            if four_d is None:
                raise FileNotFoundError(f"dcm2niix wrote no raw4d*.nii from {tgz}")
            _write_frames_from_4d(four_d, rest_dir, subject)

    else:
        raise ValueError(f"unknown source: {source}")


def stage_struct(row: pd.Series, t1_file: Path, aparc_file: Path) -> None:
    """Copy the precomputed FS 7.1 native T1 and parcellation into the struct folder.

    Args:
        row: Subject row from SUBJECTS_CSV (has recon_path).
        t1_file: Destination of the T1.
        aparc_file: Destination of the aparc+aseg.
    """
    recon = Path(row["recon_path"])
    shutil.copy(recon / "rnu.nii", t1_file)
    shutil.copy(recon / "raparc+aseg.nii", aparc_file)


def is_excluded(row: pd.Series) -> bool:
    """True if the subject is quarantined (failed coreg QC or high motion).

    Skips the subject to prevent a rerun from recreating a duplicate in the main tree.
    """
    cohort, subject = row["cohort"], row["id"]
    return (EXCLUDED_COREG_DIR / cohort / subject).exists() or (EXCLUDED_FD_DIR / cohort / subject).exists()


def is_done(row: pd.Series) -> bool:
    """True only if a subject is fully and cleanly processed. False wipes
    the subject and reruns them. Subs need:
      - final 4D BOLD with the expected number of volumes
      - resliced aseg+aparc parcellation on 4D grid with expected labels
      - realignment params (rp_4D_*.txt) with one row per volume
      - T1 segmentation (c1/c2/c3)
      - completed cleanup (staged aparc copy deleted, no leftover EPI frames)
    """
    subject, cohort = row["id"], row["cohort"]
    n_vols = ACQUISITION[cohort]["n_vols"]
    four_d = preproc_path(PREPROC_BOLD, cohort, subject)
    resliced = preproc_path(RESLICED_ATLAS, cohort, subject)
    rp = preproc_path(MOTION_PARAMS, cohort, subject)
    rest_dir = four_d.parent

    if not (four_d.exists() and resliced.exists() and rp.exists()):
        return False
    if preproc_path(STAGED_ATLAS, cohort, subject).exists():
        return False  # staged aparc copy still present: cleanup didn't run
    if any(rest_dir.glob(f"*{subject}_[0-9][0-9][0-9][0-9].nii")):
        return False  # leftover EPI frames: a step crashed before cleanup
    if not all(preproc_path(TISSUE_MAP, cohort, subject, tissue=i).exists() for i in (1, 2, 3)):
        return False  # missing GM/WM/CSF segmentation
    try:
        bold = nib.load(str(four_d))
        if bold.ndim != 4 or bold.shape[3] != n_vols:
            return False  # 4D missing volumes
        aparc = nib.load(str(resliced))
        if aparc.shape != bold.shape[:3] or not np.allclose(aparc.affine, bold.affine, atol=1e-3):
            return False  # aparc not on the BOLD grid
        with open(rp) as f:
            if sum(1 for line in f if line.strip()) != n_vols:
                return False  # motion params wrong length
    except (OSError, ImageFileError) as e:
        logger.warning(f"{subject}: could not read the outputs, reprocessing: {e}")
        return False
    return True


def process_subject(row: pd.Series) -> Result:
    """Stage inputs and run the native SPM pipeline for one subject.

    Runs in a worker process when MULTI is True. Errors are returned in the message for the main process to log.

    Args:
        row: Subject row from SUBJECTS_CSV (id, cohort, source, paths).

    Returns:
        (subject, status, message). Status is "ok" or "failed".
    """
    subject, cohort = row["id"], row["cohort"]
    acq = ACQUISITION[cohort]
    print(f"\n=== {subject} ({cohort}) ===")

    t1_file = preproc_path(T1, cohort, subject)
    mean_func = preproc_path(MEAN_FUNC, cohort, subject)
    four_d = preproc_path(PREPROC_BOLD, cohort, subject)
    struct_dir, rest_dir = t1_file.parent, four_d.parent
    aparc_file = preproc_path(STAGED_ATLAS, cohort, subject)

    # Each step adds one letter to the front of the prefix
    coreg_prefix = COREG_PREFIX[cohort]  # coregister renames to 'c<x>'
    coreg_in = coreg_prefix[1:]  # SPM realign prepends 'r'
    realign_in = coreg_in[1:]  # STC (BACS) prepends 'a' to the raw prefix

    try:
        # Not done: wipe partial state and rebuild
        subj_dir = struct_dir.parent
        if subj_dir.exists():
            shutil.rmtree(subj_dir)
        rest_dir.mkdir(parents=True, exist_ok=True)
        struct_dir.mkdir(parents=True, exist_ok=True)

        stage_raw(row, rest_dir)
        stage_struct(row, t1_file, aparc_file)

        if acq["do_stc"]:
            matlab_call(
                f"stc_multiband('{rest_dir}','{BACS_SLICE_TIMES}',"
                f"{acq['n_slices']},{acq['tr']},{acq['n_vols']},'{RAW_PREFIX}')"
            )

        matlab_call(f"realign('{rest_dir}',{acq['n_vols']},'{realign_in}')")

        # Coregister to T1 with BBR
        recon_path = Path(row["recon_path"])
        # adni3fmri frames have a subject-specific z-axis slice reversal. BBR tries
        # both orientations and keeps the better one
        mincost = coregister_to_t1_bbr(
            rest_dir,
            mean_func,
            subject,
            t1_file,
            recon_path,
            acq["n_vols"],
            coreg_in,
            check_flip=row["source"] == "adni3fmri",
        )
        # Log the BBR min-cost per subject for QC threshold calibration
        if not math.isnan(mincost):
            preproc_path(BBR_MINCOST, cohort, subject).write_text(f"{mincost:.6f}\n")
        matlab_call(f"make_4d('{rest_dir}','{subject}','{coreg_prefix}',{acq['n_vols']},'{RAW_PREFIX}')")
        matlab_call(f"segment_t1('{t1_file}','{TPM_PATH}')")
        matlab_call(f"reslice_aparcaseg('{struct_dir}','{subject}','{mean_func}','{aparc_file}','{LUT_PATH}')")

        # Only count as success if the final outputs exist and cleanup ran
        if not _cleanup(row, realign_in):
            raise RuntimeError(f"incomplete: missing {four_d.name} or {aparc_file.name} (cleanup skipped)")
    except (OSError, RuntimeError, ValueError, ImageFileError, subprocess.CalledProcessError, tarfile.TarError) as e:
        return (subject, "failed", f"preprocessing failed: {e}\n{traceback.format_exc()}")

    print(f"=== {subject} done (native 4D: {four_d.name}) ===")
    return (subject, "ok", four_d.name)


def _cleanup(row: pd.Series, realign_in: str) -> bool:
    """Delete intermediates. Removes: T1-space aparc+aseg copy, the realign
    mean (meanFunc supersedes it), and the make_4d frame archives (raw f-frames).

    Args:
        row: Subject row from SUBJECTS_CSV.
        realign_in: Realign input prefix ('af' BACS, 'f' ADNI).

    Returns:
        True if the final outputs exist and intermediates were deleted.
            False if the run is incomplete (cleanup skipped to let a rerun resume).
    """
    subject, cohort = row["id"], row["cohort"]
    resliced = preproc_path(RESLICED_ATLAS, cohort, subject)
    four_d = preproc_path(PREPROC_BOLD, cohort, subject)
    rest_dir = four_d.parent
    if not (resliced.exists() and four_d.exists()):
        return False  # incomplete run: keep everything to let a rerun resume

    dead = [
        preproc_path(STAGED_ATLAS, cohort, subject),
        *rest_dir.glob(REALIGN_MEAN.format(prefix=realign_in, subject=subject)),
        rest_dir / f"{RAW_PREFIX}{subject}_all.tgz",  # raw frame archive (re-stageable)
        rest_dir / f"{COREG_PREFIX[cohort]}{subject}_all.tgz",  # coreg frame archive
    ]
    for f in dead:
        f.unlink(missing_ok=True)
    return True


def _spm_version() -> str:
    """SPM version from its Contents.m, or 'unknown'."""
    try:
        with open(SPM_PATH / "Contents.m") as f:
            for line in f:
                if "Version" in line and "SPM" in line:
                    return line.strip().lstrip("% ").strip()
    except OSError:
        pass
    return "unknown"


def _fsl_version() -> str:
    """FSL version from $FSLDIR/etc/fslversion, or 'unknown'."""
    try:
        return (FSLDIR / "etc" / "fslversion").read_text().strip()
    except OSError:
        return "unknown"


def _freesurfer_version(df: pd.DataFrame) -> str:
    """FreeSurfer version from a subject's recon build-stamp.txt, or 'unknown'."""
    for recon in df.get("recon_path", []):
        try:
            text = (Path(recon) / "scripts" / "build-stamp.txt").read_text().strip()
            if text:
                return text
        except OSError:
            continue
    return "unknown"


def _cmd_version(cmd: list[str]) -> str:
    """First output line of a --version-style command, or 'unknown'."""
    try:
        out = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    for line in (out.stdout + out.stderr).splitlines():
        if line.strip():
            return line.strip()
    return "unknown"


def write_dataset_description(df: pd.DataFrame, output_dir: Path) -> None:
    """Write a timestamped JSON into the parent preproc folder that
    records what was run, by whom, and on what.

    Args:
        df: Subjects processed this run.
        output_dir: Parent preproc folder (PREPROC_DIR).
    """
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    try:  # pipeline code version
        commit = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    try:
        user = getpass.getuser()
    except OSError:
        user = "unknown"

    description = {
        "Name": f"Native rsfMRI preproc {now}",
        "BIDSVersion": "1.10.1",
        "PipelineDescription": {
            "Name": "hurst_exponent/preproc_fmri/run_preproc.py",
            "Version": "1.0",
            "GitCommit": commit,
            "RunOnMachine": socket.gethostname(),
            "RunByUser": user,
            "RunDate": now,
            "Software": [
                {"Name": "FreeSurfer", "Version": _freesurfer_version(df)},
                {"Name": "SPM", "Version": _spm_version()},
                {"Name": "FSL", "Version": _fsl_version()},
                {"Name": "dcm2niix", "Version": _cmd_version(["dcm2niix", "--version"])},
                {
                    "Name": "MATLAB",
                    "Version": _cmd_version([MATLAB, "-nodisplay", "-nosplash", "-batch", "fprintf('%s', version)"]),
                },
            ],
            "CohortParams": ACQUISITION,
            "SubjectsProcessed": df["id"].tolist(),
        },
    }

    out_file = output_dir / f"preproc_dataset_description_{now}.json"
    try:
        out_file.write_text(json.dumps(description, indent=2))
        print(f"Wrote dataset description: {out_file}")
    except OSError:
        logger.exception(f"could not write {out_file.name}")


def main() -> None:
    """Run preprocessing for all subjects in SUBJECTS_CSV (or one cohort or subject from argv)."""
    selector = sys.argv[1] if len(sys.argv) > 1 else None
    setup_logging(run_log_path(__file__, "run_preproc", None, selector), DEBUG)

    df = pd.read_csv(SUBJECTS_CSV)
    if selector in ACQUISITION:  # filter a whole cohort (e.g., "adni" or "bacs")
        df = df[df["cohort"] == selector]
    elif selector is not None:  # otherwise treat the arg as a single subject id
        df = df[df["id"] == selector]
    PREPROC_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-filter done and excluded subjects to make the count reflect what will actually run
    all_rows = [row for _, row in df.iterrows()]
    excluded = [row for row in all_rows if is_excluded(row)]
    rows = [row for row in all_rows if not is_done(row) and not is_excluded(row)]
    done = len(all_rows) - len(rows) - len(excluded)
    print(
        f"Subjects: {len(all_rows)} total | {done} already done | "
        f"{len(excluded)} excluded (coreg QC or motion) | {len(rows)} to process  |  PREPROC_DIR: {PREPROC_DIR}"
    )

    # Remove leftover outputs of excluded subjects that are already in excluded_coreg/ or excluded_fwd/
    for row in excluded:
        leftover = PREPROC_DIR / row["cohort"] / row["id"]
        if leftover.exists():
            shutil.rmtree(leftover)

    if MULTI:
        with Pool(N_WORKERS) as pool:
            results = pool.map(process_subject, rows)
    else:
        results = [process_subject(row) for row in rows]

    # Log the errors returned by process_subject
    for subject, status, message in results:
        if status in FAILED_STATUSES:
            logger.error(f"{subject}: {message}")

    ok_ids = [subject for subject, status, _msg in results if status == "ok"]
    if rows:
        write_dataset_description(df[df["id"].isin(ok_ids)], PREPROC_DIR)

    entries: list[dict[str, Any]] = []
    cohort_of = {row["id"]: row["cohort"] for row in rows}
    for cohort in dict.fromkeys(cohort_of.values()):
        cohort_results = [r for r in results if cohort_of[r[0]] == cohort]
        failed = [subject for subject, status, _msg in cohort_results if status in FAILED_STATUSES]
        entries.append(summary_entry(__file__, cohort, None, len(cohort_results) - len(failed), failed))
    print(summary_text(entries, None))


if __name__ == "__main__":
    main()

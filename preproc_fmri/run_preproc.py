"""Native-space rsfMRI preprocessing for BACS + ADNI: runs the SPM .m
steps for every subject. Smoothing is run separately with smooth_fmri.py.

Pipeline steps (run in order per subject; step 1 is BACS-only):
    1. Slice-time correction - align all slices to a common acquisition time.
    2. Realign               - motion-correct the EPI frames to each other.
    3. Coregister to T1      - align the EPI to the subject's native T1.
    4. Make 4D               - merge the corrected frames into one 4D NIfTI.
    5. Segment T1            - tissue-segment the T1 with SPM priors.
    6. Reslice aparc+aseg    - resample the aparc+aseg parcellation to BOLD space.

EPI prefix key:
    f<subject>_NNNN  raw EPI frame (DICOM->NIfTI for BACS, extracted for ADNI)
    a...             slice-time corrected   (SPM 'a'; BACS only)
    r...             realigned              (SPM 'r')
    c...             coregistered to T1     (renamed 'c')
  BACS:  f -> af -> raf -> craf      ADNI (no STC):  f -> rf -> crf

Output key (other files written into struct_1/ and rest_1/):
    c1<T1>.nii                       gray matter probability map  (SPM tissue class 1)
    c2<T1>.nii                       white matter probability map (SPM tissue class 2)
    c3<T1>.nii                       CSF probability map          (SPM tissue class 3)
    <craf|crf><subject>_meanFunc_rest.nii
                                     mean of the realigned EPI frames; the reference
                                     image coregistration aligns to the T1 and the grid
                                     the parcellation is resliced onto.
    rp_*.txt                         SPM realign motion params, one row per frame:
                                     3 translations (mm: x,y,z) + 3 rotations (rad:
                                     pitch,roll,yaw). Can be used for FWD. 

Run all subjects with:
    python run_preproc.py
Run a single subject with:
    python run_preproc.py <subject_id>
Run one whole cohort with:
    python run_preproc.py adni      # or: bacs
"""

import getpass
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
from nibabel.funcs import four_to_three

import numpy as np
import pandas as pd

# BBR coregistration step in Python, replaces the SPM coregister_to_t1.m call
sys.path.insert(0, str(Path(__file__).parent / "pipeline_scripts"))
from coregister_to_t1_bbr import coregister_to_t1_bbr

# Configure
REPO     = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
SUBS_CSV = Path(__file__).parent / "subjects_to_process.csv"
WORK_DIR = REPO / "data" / "fmri" / "preproc"
EXCLUDED_DIR = WORK_DIR / "excluded_coreg"             # coreg-QC failures quarantined here
EXCLUDED_FWD_DIR = WORK_DIR / "excluded_fwd"           # high-motion (mean FD) failures quarantined here
PIPELINE = REPO / "preproc_fmri" / "pipeline_scripts"  # the .m steps
UTILS    = REPO / "preproc_fmri" / "utilities"         # dirr, SetOrigin, spm_mean_tool, LUT

SPM_PATH = Path("/home/jagust/ziontzja/matlab/spm12")
TPM_PATH = SPM_PATH / "tpm" / "TPM.nii"                # SPM tissue priors for segment
LUT_PATH = UTILS / "FreeSurferColorLUT.txt"
FSLDIR   = Path("/usr/local/fsl-6.0.7.7")              # fslmerge (make_4d), fslreorient2std (stc)
MATLAB   = "matlab"

RAW_PREFIX = "f"   # harmonized raw EPI prefix for both cohorts (frames: f<subject>_NNNN)

MULTI     = True
N_WORKERS = int(os.environ.get("N_WORKERS", 3))   # allow override from SLURM submit script

# True lets MATLAB use all cores (pair with N_WORKERS=1). False keeps it single-threaded.
MATLAB_MULTITHREAD = False

# BACS slice times (ms), .mat holds variable `slice_time`. ADNI skips STC (low TR).
BACS_SLICE_TIMES = Path(
    "/home/jagust/rs_fMRI/scripts/subfunctions/Dicoms_for_STC/slicetimes_from_Dicom.mat"
)

# Per-cohort acquisition params 
COHORTS = {
    "bacs": dict(tr=1.067, n_slices=60, n_vols=300, do_stc=True),
    "adni": dict(tr=0.607, n_slices=64, n_vols=976, do_stc=False),
}

# BACS resting baseline SAG run, matches BACS_rsdata.py (excludes _post and rest2)
BACS_REST_RE = re.compile(
    r"mb_bold_mb4_2p6mmiso_SAG(_pre)?(_rest)?1?_\d+\.tgz$", re.IGNORECASE
)

# Make FSL tools visible to the MATLAB system() calls
os.environ["FSLDIR"] = str(FSLDIR)
os.environ["FSLOUTPUTTYPE"] = "NIFTI_GZ"
os.environ["PATH"] = f"{FSLDIR}/bin:" + os.environ.get("PATH", "")


def matlab_call(call: str) -> None:
    """Run one MATLAB pipeline step through ``matlab -batch``.

    Adds SPM, pipeline_scripts, and utilities to the path before the call.

    Args:
        call (str): MATLAB function call, e.g. "realign('/x',300,'af')".

    Raises:
        RuntimeError: If MATLAB exits non-zero.
    """
    cmd = f"addpath('{SPM_PATH}'); addpath('{PIPELINE}'); addpath('{UTILS}'); " + call
    args = [MATLAB, "-nodisplay", "-nosplash"]
    if not MATLAB_MULTITHREAD:
        args.append("-singleCompThread")
    args += ["-batch", cmd]
    if subprocess.run(args).returncode != 0:
        raise RuntimeError(f"MATLAB step failed: {call}")


def _write_frames_from_3d(src_files: list, rest_dir: Path, subject: str) -> None:
    """Copy sorted 3D EPIs into rest_dir as harmonized f<subject>_NNNN.nii.
    Specifically to harmonize ADNI data. 

    Args:
        src_files (list[Path]): EPI frames in temporal order.
        rest_dir (Path): Destination rest folder.
        subject (str): Subject ID.
    """
    for i, f in enumerate(src_files, 1):
        shutil.copy(f, rest_dir / f"{RAW_PREFIX}{subject}_{i:04d}.nii")


def _write_frames_from_4d(four_d: Path, rest_dir: Path, subject: str) -> None:
    """Split a 4D NIfTI into harmonized f<subject>_NNNN.nii frames.
    Specifically to harmonize BACS data. 

    Args:
        four_d (Path): 4D EPI (e.g. from dcm2niix).
        rest_dir (Path): Destination rest folder.
        subject (str): Subject ID.
    """
    for i, vol in enumerate(four_to_three(nib.load(str(four_d))), 1):
        nib.save(vol, rest_dir / f"{RAW_PREFIX}{subject}_{i:04d}.nii")


def _pick_bacs_tgz(session_dir: Path) -> Path:
    """Pick the keep-last baseline SAG resting tarball in a BACS arda session.
    Follows /home/jagust/ziontzja/restingstate_dataorg/code/BACS_rsdata.py logic. 

    Args:
        session_dir (Path): arda MRI session folder.

    Returns:
        Path: The chosen .tgz (highest-numbered SAG baseline run).
    """
    cands = [f for f in session_dir.iterdir()
             if BACS_REST_RE.search(f.name) and "sbref" not in f.name.lower()]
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
        row (pd.Series): Subject row from SUBS_CSV.
        rest_dir (Path): Destination rest folder.
    """
    subject, source = row["id"], row["source"]
    src = Path(row["source_path"])

    if source == "jacob":
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(src) as tar:
                tar.extractall(tmp)
            _write_frames_from_3d(sorted(Path(tmp).rglob("ADNI_*_I*.nii")),
                                  rest_dir, subject)

    elif source == "adni3fmri":
        _write_frames_from_3d(sorted(src.glob("ADNI_*_I*.nii")), rest_dir, subject)

    elif source == "arda":
        tgz = _pick_bacs_tgz(src)
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(tgz) as tar:
                tar.extractall(tmp)
            # -d 9 because some BACS tarballs nest DICOMs deeper than dcm2niix's default 5.
            subprocess.run(["dcm2niix", "-o", tmp, "-f", "raw4d", "-z", "n", "-d", "9", tmp],
                           check=True)
            four_d = next(Path(tmp).glob("raw4d*.nii"))
            _write_frames_from_4d(four_d, rest_dir, subject)

    else:
        raise ValueError(f"unknown source: {source}")


def stage_struct(row: pd.Series, struct_dir: Path) -> None:
    """Copy the precomputed FS 7.1 native T1 + parcellation into struct_dir:

    Args:
        row (pd.Series): Subject row from SUBS_CSV (has recon_path).
        struct_dir (Path): Destination struct folder.
    """
    subject = row["id"]
    recon = Path(row["recon_path"])
    shutil.copy(recon / "rnu.nii",         struct_dir / f"{subject}_rnu.nii")
    shutil.copy(recon / "raparc+aseg.nii", struct_dir / f"{subject}_raparc+aseg.nii")


def is_excluded(row: pd.Series) -> bool:
    """True if the subject is quarantined (failed coreg QC or high motion).
    Skip sub so a rerun doesn't recreate a duplicate in the main tree."""
    cohort, subject = row["cohort"], row["id"]
    return ((EXCLUDED_DIR / cohort / subject).exists() or
            (EXCLUDED_FWD_DIR / cohort / subject).exists())


def is_done(row: pd.Series) -> bool:
    """True only if a subject is fully and cleanly processed. False wipes
    the subject and reruns it. Subs need:
      - final 4D BOLD with the expected number of volumes
      - resliced aseg+aparc parcellation on 4D grid with expected labels
      - realignment params (rp_4D_*.txt) with one row per volume
      - T1 segmentation (c1/c2/c3)
      - completed cleanup (staged aparc copy deleted, no leftover EPI frames)
    """
    subject, cohort = row["id"], row["cohort"]
    p = COHORTS[cohort]
    rest_dir   = WORK_DIR / cohort / subject / "rest_1"
    struct_dir = WORK_DIR / cohort / subject / "struct_1"
    coreg_prefix = "cr" + ("a" + RAW_PREFIX if p["do_stc"] else RAW_PREFIX)
    four_d   = rest_dir / f"4D_{coreg_prefix}{subject}.nii.gz"
    resliced = struct_dir / f"reslicedtorest_{subject}_raparc+aseg.nii"
    rp       = rest_dir / f"rp_4D_{coreg_prefix}{subject}.txt"

    if not (four_d.exists() and resliced.exists() and rp.exists()):
        return False
    if (struct_dir / f"{subject}_raparc+aseg.nii").exists():
        return False  # staged aparc copy still present: cleanup didn't run
    if any(rest_dir.glob(f"*{subject}_[0-9][0-9][0-9][0-9].nii")):
        return False  # leftover EPI frames: a step crashed before cleanup
    if not all((struct_dir / f"c{i}{subject}_rnu.nii").exists() for i in (1, 2, 3)):
        return False  # missing GM/WM/CSF segmentation
    try:
        bold = nib.load(str(four_d))
        if bold.ndim != 4 or bold.shape[3] != p["n_vols"]:
            return False  # 4D missing volumes
        aparc = nib.load(str(resliced))
        if aparc.shape != bold.shape[:3] or not np.allclose(aparc.affine, bold.affine, atol=1e-3):
            return False  # aparc not on the BOLD grid
        if sum(1 for line in open(rp) if line.strip()) != p["n_vols"]:
            return False  # motion params wrong length
    except Exception:
        return False
    return True


def process_subject(row: pd.Series) -> tuple:
    """Stage inputs and run the native SPM pipeline for one subject.

    Catches any error so one bad subject doesn't abort the whole run; the
    outcome is returned for the end-of-run summary in main().

    Args:
        row (pd.Series): Subject row from SUBS_CSV (id, cohort, source, paths).

    Returns:
        tuple: (subject, cohort, status, message); status is "ok" or "failed".
    """
    subject, cohort = row["id"], row["cohort"]
    p = COHORTS[cohort]
    print(f"\n=== {subject} ({cohort}) ===")

    rest_dir   = WORK_DIR / cohort / subject / "rest_1"
    struct_dir = WORK_DIR / cohort / subject / "struct_1"
    coreg_prefix = "cr" + ("a" + RAW_PREFIX if p["do_stc"] else RAW_PREFIX)

    # Safety net for reruns
    if is_excluded(row):
        reason = "excluded_coreg" if (EXCLUDED_DIR / cohort / subject).exists() else "excluded_fwd"
        print(f"=== {subject} excluded ({reason}), skipping ===")
        return (subject, cohort, "ok", reason)
    if is_done(row):
        print(f"=== {subject} already done, skipping ===")
        return (subject, cohort, "ok", f"4D_{coreg_prefix}{subject}.nii.gz")

    try:
        # Not done: wipe partial state and rebuild
        subj_dir = WORK_DIR / cohort / subject
        if subj_dir.exists():
            shutil.rmtree(subj_dir)
        rest_dir.mkdir(parents=True, exist_ok=True)
        struct_dir.mkdir(parents=True, exist_ok=True)

        stage_raw(row, rest_dir)
        t1_file    = struct_dir / f"{subject}_rnu.nii"
        aparc_file = struct_dir / f"{subject}_raparc+aseg.nii"
        stage_struct(row, struct_dir)

        # STC (BACS) prepends 'a', so the realign input prefix differs by cohort
        if p["do_stc"]:
            matlab_call(f"stc_multiband('{rest_dir}','{BACS_SLICE_TIMES}',"
                        f"{p['n_slices']},{p['tr']},{p['n_vols']},'{RAW_PREFIX}')")
            realign_in = "a" + RAW_PREFIX
        else:
            realign_in = RAW_PREFIX

        coreg_in     = "r" + realign_in       # SPM realign prepends 'r'
        coreg_prefix = "c" + coreg_in         # coregister renames to 'c<x>'
        mean_func    = struct_dir / f"{coreg_prefix}{subject}_meanFunc_rest.nii"

        matlab_call(f"realign('{rest_dir}',{p['n_vols']},'{realign_in}')")

        # Coregister to T1 with BBR
        recon_path = Path(row["recon_path"])
        # adni3fmri frames have a subject-specific z-axis slice reversal so let BBR
        # try both orientations and keep the better one 
        mincost = coregister_to_t1_bbr(rest_dir, struct_dir, subject, t1_file,
                                       recon_path, p["n_vols"], coreg_in,
                                       check_flip=row["source"] == "adni3fmri")
        # Log the BBR min-cost per subject for QC threshold calibration
        if mincost == mincost:  
            (struct_dir / f"{coreg_prefix}{subject}_bbr_mincost.txt").write_text(
                f"{mincost:.6f}\n")
        matlab_call(f"make_4d('{rest_dir}','{subject}','{coreg_prefix}',"
                    f"{p['n_vols']},'{RAW_PREFIX}')")
        matlab_call(f"segment_t1('{t1_file}','{TPM_PATH}')")
        matlab_call(f"reslice_aparcaseg('{struct_dir}','{subject}',"
                    f"'{mean_func}','{aparc_file}','{LUT_PATH}')")

        # Only count as success if the final outputs exist and cleanup ran.
        if not _cleanup(rest_dir, struct_dir, subject, realign_in, coreg_prefix):
            raise RuntimeError(
                f"incomplete: missing 4D_{coreg_prefix}{subject}.nii.gz or "
                f"reslicedtorest_{subject}_raparc+aseg.nii (cleanup skipped)"
            )
    except Exception as e:
        print(f"=== {subject} FAILED: {e!s} ===")
        return (subject, cohort, "failed", str(e))

    print(f"=== {subject} done (native 4D: 4D_{coreg_prefix}{subject}.nii.gz) ===")
    return (subject, cohort, "ok", f"4D_{coreg_prefix}{subject}.nii.gz")


def _cleanup(rest_dir: Path, struct_dir: Path, subject: str,
             realign_in: str, coreg_prefix: str) -> bool:
    """Delete intermediates. Removes: T1-space aparc+aseg copy, the realign
    mean (meanFunc supersedes it), and the make_4d frame archives (raw f-frames).

    Args:
        rest_dir (Path): Subject rest folder.
        struct_dir (Path): Subject struct folder.
        subject (str): Subject ID.
        realign_in (str): Realign input prefix ('af' BACS, 'f' ADNI).
        coreg_prefix (str): Coregistered prefix ('craf'/'crf').

    Returns:
        bool: True if the final outputs exist and intermediates were deleted;
            False if the run is incomplete (cleanup skipped so a rerun resumes).
    """
    resliced = struct_dir / f"reslicedtorest_{subject}_raparc+aseg.nii"
    four_d   = rest_dir / f"4D_{coreg_prefix}{subject}.nii.gz"
    if not (resliced.exists() and four_d.exists()):
        return False  # incomplete run: keep everything so a rerun can resume

    dead = [
        struct_dir / f"{subject}_raparc+aseg.nii",
        *rest_dir.glob(f"mean{realign_in}{subject}_*.nii"),
        rest_dir / f"{RAW_PREFIX}{subject}_all.tgz",      # raw frame archive (re-stageable)
        rest_dir / f"{coreg_prefix}{subject}_all.tgz",    # coreg frame archive (== the 4D)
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
    except Exception:
        pass
    return "unknown"


def _fsl_version() -> str:
    """FSL version from $FSLDIR/etc/fslversion, or 'unknown'."""
    try:
        return (FSLDIR / "etc" / "fslversion").read_text().strip()
    except Exception:
        return "unknown"


def _freesurfer_version(df: pd.DataFrame) -> str:
    """FreeSurfer version from a subject's recon build-stamp.txt, or 'unknown'."""
    for recon in df.get("recon_path", []):
        try:
            text = (Path(recon) / "scripts" / "build-stamp.txt").read_text().strip()
            if text:
                return text
        except Exception:
            continue
    return "unknown"


def _cmd_version(cmd: list) -> str:
    """First output line of a --version-style command, or 'unknown'."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        for line in (out.stdout + out.stderr).splitlines():
            if line.strip():
                return line.strip()
    except Exception:
        pass
    return "unknown"


def write_dataset_description(df: pd.DataFrame, output_dir: Path) -> None:
    """Write a timestamped JSON into the parent preproc folder, 
    recording what was run, by whom, and on what.

    Args:
        df (pd.DataFrame): Subjects processed this run.
        output_dir (Path): Parent preproc folder (WORK_DIR).
    """
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    try:  # pipeline code version
        commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        commit = "unknown"
    try:
        user = getpass.getuser()
    except Exception:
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
                {"Name": "SPM",      "Version": _spm_version()},
                {"Name": "FSL",      "Version": _fsl_version()},
                {"Name": "dcm2niix", "Version": _cmd_version(["dcm2niix", "--version"])},
                {"Name": "MATLAB",   "Version": _cmd_version(
                    [MATLAB, "-nodisplay", "-nosplash", "-batch", "fprintf('%s', version)"])},
            ],
            "CohortParams": COHORTS,
            "SubjectsProcessed": df["id"].tolist(),
        },
    }

    out_file = output_dir / f"preproc_dataset_description_{now}.json"
    try:
        out_file.write_text(json.dumps(description, indent=2))
        print(f"Wrote dataset description: {out_file}")
    except Exception as e:
        print(f"Error writing {out_file.name}: {e}")


def main() -> None:
    """Run preprocessing for all subjects in SUBS_CSV (or one id from argv)."""
    df = pd.read_csv(SUBS_CSV)
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg in COHORTS:           # filter a whole cohort, e.g. "adni" or "bacs"
            df = df[df["cohort"] == arg]
        else:                        # otherwise treat the arg as a single subject id
            df = df[df["id"] == arg]
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-filter done + excluded subjects so the count reflects what will actually run
    all_rows = [row for _, row in df.iterrows()]
    excluded = [row for row in all_rows if is_excluded(row)]
    rows     = [row for row in all_rows if not is_done(row) and not is_excluded(row)]
    done     = len(all_rows) - len(rows) - len(excluded)
    print(f"Subjects: {len(all_rows)} total | {done} already done | "
          f"{len(excluded)} excluded (coreg QC) | {len(rows)} to process  |  WORK_DIR: {WORK_DIR}")

    # Remove any files for excluded subjects, for if they have leftover outputs while already being in excluded_coreg/
    for row in excluded:
        leftover = WORK_DIR / row["cohort"] / row["id"]
        if leftover.exists():
            shutil.rmtree(leftover)

    if MULTI:
        with Pool(N_WORKERS) as pool:
            results = pool.map(process_subject, rows)
    else:
        results = [process_subject(row) for row in rows]

    ok_ids = [r[0] for r in results if r[2] == "ok"]
    if rows:
        write_dataset_description(df[df["id"].isin(ok_ids)], WORK_DIR)

    # Summarise outcomes so silent failures are visible, exit non-zero if any
    failures = [r for r in results if r[2] != "ok"]
    n_ok = len(results) - len(failures)
    print(f"\n{n_ok} subject(s) succeeded, {len(failures)} failed.")
    if failures:
        print("Failed subjects:")
        for subject, cohort, _status, message in failures:
            print(f"  {subject} ({cohort}): {message}")
        sys.exit(1)


if __name__ == "__main__":
    main()

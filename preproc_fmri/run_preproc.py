import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd

# Configure
REPO     = Path("/home/jagust/rmorse/Desktop/hurst_exponent")
SUBS_CSV = REPO / "data" / "subjects_to_preprocess.csv"
WORK_DIR = REPO / "data" / "fmri" / "preproc"          
PIPELINE = REPO / "preproc_fmri" / "pipeline_scripts"  # the .m steps
UTILS    = REPO / "preproc_fmri" / "utilities"         # dirr, SetOrigin, spm_mean_tool, LUT

SPM_PATH = Path("/home/jagust/ziontzja/matlab/spm12")
TPM_PATH = SPM_PATH / "tpm" / "TPM.nii"                # SPM tissue priors for segment
LUT_PATH = UTILS / "FreeSurferColorLUT.txt"
MATLAB   = "matlab"

# BACS slice times (ms); .mat holds variable `slice_time`. ADNI skips STC because of low TR.
BACS_SLICE_TIMES = Path(
    "/home/jagust/rs_fMRI/scripts/subfunctions/Dicoms_for_STC/slicetimes_from_Dicom.mat"
)

# Per-cohort acquisition params
COHORTS = {
    "bacs": dict(tr=1.067, n_slices=60, n_vols=300, raw_prefix="f",    do_stc=True),
    "adni": dict(tr=0.607, n_slices=64, n_vols=976, raw_prefix="ADNI", do_stc=False),
}


def matlab_call(call: str) -> None:
    """Run one MATLAB pipeline step through ``matlab -batch``.

    Adds SPM, pipeline_scripts, and utilities to the path before the call.

    Args:
        call (str): MATLAB function call.

    Raises:
        RuntimeError: If MATLAB exits non-zero.
    """
    cmd = f"addpath('{SPM_PATH}'); addpath('{PIPELINE}'); addpath('{UTILS}'); " + call
    if subprocess.run([MATLAB, "-nodisplay", "-nosplash", "-batch", cmd]).returncode != 0:
        raise RuntimeError(f"MATLAB step failed: {call}")


def stage_raw(row: pd.Series, rest_dir: Path) -> None:
    """Extract raw EPI frames into rest_dir as ``<raw_prefix>*.nii``.

    Branches on the ``source`` column from build_subject_list:
      jacob      untar ADNI<SID>_all.tgz       -> ADNI*.nii
      adni3fmri  copy func/tmp/ADNI_*_I*.nii   -> ADNI*.nii
      arda       untar the SAG resting tgz     -> f*.nii (BACS)

    Args:
        row (pd.Series): Subject row from SUBS_CSV.
        rest_dir (Path): Destination rest folder.
    """
    source = row["source"]
    src = Path(row["source_path"])

    if source == "jacob":
        with tarfile.open(src) as tar:
            for m in tar.getmembers():
                if m.isfile() and m.name.endswith(".nii"):
                    m.name = Path(m.name).name  # flatten any internal dirs
                    tar.extract(m, rest_dir)

    elif source == "adni3fmri":
        for f in sorted(src.glob("ADNI_*_I*.nii")):
            shutil.copy(f, rest_dir / f.name)

    elif source == "arda":
        tgz = next((f for f in src.iterdir()
                    if BACS_REST_RE.search(f.name) and "sbref" not in f.name.lower()),
                   None)
        if tgz is None:
            raise FileNotFoundError(f"no SAG resting tgz in {src}")
        with tarfile.open(tgz) as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            if any(m.name.lower().endswith((".dcm", ".ima")) for m in members):
                raise NotImplementedError(
                    f"{tgz.name} holds DICOMs; add dcm2niix conversion -> f*.nii")
            for m in members:
                if m.name.endswith(".nii"):
                    m.name = Path(m.name).name  # flatten; assumes frames named f*
                    tar.extract(m, rest_dir)

    else:
        raise ValueError(f"unknown source: {source}")


def stage_struct(row: pd.Series, struct_dir: Path) -> None:
    """Copy the precomputed FS 7.1 native T1 + parcellation into struct_dir.

    Both files already exist in the recon dir (no conversion needed):
      rnu.nii          -> <subject>_rnu.nii          (native T1; coreg/segment input)
      raparc+aseg.nii  -> <subject>_raparc+aseg.nii  (aligned to rnu; resliced to
                          functional space later by reslice_aparcaseg)

    Args:
        row (pd.Series): Subject row from SUBS_CSV (has recon_path).
        struct_dir (Path): Destination struct folder.
    """
    subject = row["id"]
    recon = Path(row["recon_path"])
    shutil.copy(recon / "rnu.nii",         struct_dir / f"{subject}_rnu.nii")
    shutil.copy(recon / "raparc+aseg.nii", struct_dir / f"{subject}_raparc+aseg.nii")


def process_subject(row: pd.Series) -> None:
    """Stage inputs and run the native SPM pipeline for one subject.

    Args:
        row (pd.Series): Subject row from SUBS_CSV (id, cohort, source_path, ...).
    """
    subject, cohort = row["id"], row["cohort"]
    p = COHORTS[cohort]
    print(f"\n=== {subject} ({cohort}) ===")

    rest_dir   = WORK_DIR / cohort / subject / "rest_1"
    struct_dir = WORK_DIR / cohort / subject / "struct_1"
    rest_dir.mkdir(parents=True, exist_ok=True)
    struct_dir.mkdir(parents=True, exist_ok=True)

    # Stage inputs (skip if already present)
    if not list(rest_dir.glob(f"{p['raw_prefix']}*.nii")):
        stage_raw(row, rest_dir)
    t1_file    = struct_dir / f"{subject}_rnu.nii"
    aparc_file = struct_dir / f"{subject}_raparc+aseg.nii"
    if not t1_file.exists():
        stage_struct(row, struct_dir)

    # STC (BACS) prepends 'a', so the realign input prefix differs by cohort
    if p["do_stc"]:
        matlab_call(f"stc_multiband('{rest_dir}','{BACS_SLICE_TIMES}',"
                    f"{p['n_slices']},{p['tr']},{p['n_vols']},'{p['raw_prefix']}')")
        realign_in = "a" + p["raw_prefix"]
    else:
        realign_in = p["raw_prefix"]

    coreg_in     = "r" + realign_in       # SPM realign prepends 'r'
    coreg_prefix = "c" + coreg_in         # coregister renames to 'c<x>'
    mean_func    = struct_dir / f"{coreg_prefix}{subject}_meanFunc_rest.nii"

    matlab_call(f"realign('{rest_dir}',{p['n_vols']},'{realign_in}')")
    matlab_call(f"coregister_to_t1('{rest_dir}','{struct_dir}','{subject}',"
                f"'{t1_file}',{p['n_vols']},'{coreg_in}')")
    matlab_call(f"make_4d('{rest_dir}','{subject}','{coreg_prefix}',{p['n_vols']},'{p['raw_prefix']}')")
    matlab_call(f"segment_t1('{t1_file}','{TPM_PATH}')")
    matlab_call(f"reslice_aparcaseg('{struct_dir}','{subject}',"
                f"'{mean_func}','{aparc_file}','{LUT_PATH}')")
    print(f"=== {subject} done (native 4D: 4D_{coreg_prefix}{subject}.nii) ===")


def main() -> None:
    """Run preprocessing for all subjects in SUBS_CSV (or one id from argv)."""
    df = pd.read_csv(SUBS_CSV)
    if len(sys.argv) > 1:
        df = df[df["id"] == sys.argv[1]]
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Subjects: {len(df)}  |  WORK_DIR: {WORK_DIR}")
    for _, row in df.iterrows():
        process_subject(row)


if __name__ == "__main__":
    main()

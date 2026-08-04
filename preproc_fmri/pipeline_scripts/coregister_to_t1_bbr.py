"""BBR coregistration of realigned EPIs to native T1.

Steps:
    1. bbregister  - register the realign mean EPI to FreeSurfer conformed
                     space (orig.mgz), giving the EPI -> conformed transform.
    2. mri_coreg   - register conformed (orig.mgz) to the reoriented T1 (rnu),
                     bridging the two intra-subject spaces.
    3. Compose     - concatenate the two LTAs into one EPI -> rnu voxel
                     transform (mri_concatenate_lta).
    4. Rewrite     - apply that transform to each EPI header and rename
                     r<x> -> cr<x>, estimate-only (voxel data untouched, EPIs
                     stay on their native grid for make_4d.m).
    5. Mean func   - write the mean of the coregistered frames into struct_dir.

Command-line args (positional):
    rest_dir    subject rest folder holding the realigned EPIs
    struct_dir  subject struct folder for the mean functional output
    subject     subject ID used in the mean-functional filename
    t1_file     native T1 (<subject>_rnu.nii) used as the rnu reference grid
    recon_path  FreeSurfer recon dir for this subject (SUBJECTS_DIR/<fs_subject>)
    n_epis      expected EPI count used as a sanity check
    in_prefix   realigned EPI prefix ('raf' for BACS, 'rf' for ADNI)
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

FSLDIR          = Path("/usr/local/fsl-6.0.7.7")
FREESURFER_HOME = Path("/usr/local/freesurfer_x86_64-7.1.1")

# For some reason,BBR commands were no longer installed so run them in the 7.1.1 image
FS_IMAGE   = FREESURFER_HOME / "freesurfer-7.1.1-rocky8.sif"
FS_LICENSE = FREESURFER_HOME / "license.txt"


def _fs_env() -> dict:
    """Build an environment with FreeSurfer and FSL on PATH.

    Returns:
        dict: a copy of os.environ with FREESURFER_HOME, FSLDIR,
            FSLOUTPUTTYPE and PATH set for the FS and FSL tools.
    """
    env = os.environ.copy()
    env["FREESURFER_HOME"] = str(FREESURFER_HOME)
    env["FSLDIR"] = str(FSLDIR)
    env["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    env["PATH"] = f"{FREESURFER_HOME}/bin:{FSLDIR}/bin:" + env.get("PATH", "")
    return env


def _containerize(cmd: list, env: dict) -> list:
    """Wrap a FreeSurfer command so it runs inside the 7.1.1 image.

    Binds /home/jagust read-only since these commands read the EPI and the
    recon but write only to the /tmp work dir.

    Args:
        cmd (list): the FreeSurfer command and arguments.
        env (dict): the environment, read for SUBJECTS_DIR.

    Returns:
        list: the apptainer argv that runs cmd inside the image.
    """
    args = ["apptainer", "exec", "--cleanenv",
            "--bind", f"{FS_LICENSE}:/opt/freesurfer/license.txt:ro",
            "--bind", "/home/jagust:/home/jagust:ro",
            "--bind", "/tmp:/tmp",
            "--env", "FREESURFER_HOME=/opt/freesurfer"]
    if env.get("SUBJECTS_DIR"):
        args += ["--env", f"SUBJECTS_DIR={env['SUBJECTS_DIR']}"]
    return args + [str(FS_IMAGE), "bash", "-lc",
                   'source /opt/freesurfer/SetUpFreeSurfer.sh >/dev/null; exec "$@"',
                   "bash"] + [str(c) for c in cmd]


def _run(cmd: list, env: dict, log: Path, timeout: int = 3600) -> None:
    """Run a command, log its output, and echo the output on failure.

    Args:
        cmd (list): the command and arguments to run.
        env (dict): the environment to run the command in.
        log (Path): the log file that the command output is appended to.
        timeout (int): seconds before a hung command is killed (turns a stuck
            FreeSurfer/FSL call into a clean failure instead of a hang).

    Raises:
        RuntimeError: if the command exits non-zero or exceeds the timeout.
    """
    cmd_str = " ".join(str(c) for c in cmd)
    print(f"  $ {cmd_str}", flush=True)
    try:
        proc = subprocess.run(_containerize(cmd, env), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        with open(log, "a") as fh:
            fh.write(f"\n$ {cmd_str}\nTIMEOUT after {timeout}s\n{e.output or ''}")
        raise RuntimeError(f"command timed out after {timeout}s (see {log}): {cmd_str}")
    with open(log, "a") as fh:
        fh.write(f"\n$ {cmd_str}\n{proc.stdout}")
    if proc.returncode:
        print(f"  COMMAND FAILED ({cmd_str}):\n{proc.stdout}", flush=True)
        raise RuntimeError(f"command failed (see {log}): {cmd_str}")


def _parse_lta_vox2vox(lta_file: Path) -> np.ndarray:
    """Read the 4x4 matrix from the LTA file and uses it to 
    transform voxels from the EPI space to the rnu space.

    Args:
        lta_file (Path): the LTA file to parse.

    Returns:
        np.ndarray: the 4x4 voxel-to-voxel matrix.

    Raises:
        ValueError: if the LTA is malformed or not type 0 (LINEAR_VOX_TO_VOX),
            so the caller never silently mixes up RAS and voxel conventions.
    """
    lines = lta_file.read_text().splitlines()
    ttype = next((int(l.split("=")[1].split("#")[0])
                  for l in lines if l.startswith("type")), None)
    if ttype is None:
        raise ValueError(f"{lta_file}: malformed LTA, no 'type' line found")
    if ttype != 0:
        raise ValueError(f"{lta_file}: expected VOX2VOX (type 0), got type {ttype}")
    i = next((k for k, l in enumerate(lines) if l.strip() == "1 4 4"), None)
    if i is None or i + 4 >= len(lines):
        raise ValueError(f"{lta_file}: malformed LTA, no 4x4 matrix found")
    return np.array([[float(x) for x in lines[i + 1 + r].split()[:4]] for r in range(4)])


def _bbregister_to_rnu(mov: Path, t1_file: Path, recon_path: Path,
                       work: Path, log: Path, env: dict) -> tuple[np.ndarray, float]:
    """Estimate the EPI to rnu rigid transform via bbregister and a bridge.

    bbregister gives the EPI to conformed transform, mri_coreg gives the
    conformed to rnu transform, and the two are composed into a single
    EPI to rnu voxel-to-voxel transform.

    Args:
        mov (Path): the realign mean EPI, or a fallback mean.
        t1_file (Path): the native T1 (rnu) used as the reference grid.
        recon_path (Path): the FreeSurfer recon dir for this subject.
        work (Path): a temporary working directory for intermediate files.
        log (Path): the log file that command output is appended to.
        env (dict): the environment with FreeSurfer and FSL on PATH.

    Returns:
        tuple[np.ndarray, float]: the 4x4 voxel-to-voxel EPI to rnu matrix
            and the bbregister min-cost.
    """
    subjects_dir, fs_subject = str(recon_path.parent), recon_path.name
    env = {**env, "SUBJECTS_DIR": subjects_dir}
    orig = recon_path / "mri" / "orig.mgz"

    func2orig = work / "func2orig.lta"    # EPI -> conformed (bbregister)
    orig2rnu  = work / "orig2rnu.lta"     # conformed -> rnu (intra-subject bridge)
    func2rnu  = work / "func2rnu.lta"     # EPI -> rnu (composed, VOX2VOX)

    _run(["bbregister", "--s", fs_subject, "--mov", str(mov),
          "--bold", "--init-coreg", "--reg", str(func2orig),
          "--o", str(work / "mov_in_orig.nii")], env, log)
    _run(["mri_coreg", "--mov", str(orig), "--ref", str(t1_file),
          "--reg", str(orig2rnu)], env, log)
    # -out_type 0 forces VOX2VOX, the default varies by FreeSurfer version
    _run(["mri_concatenate_lta", "-out_type", "0",
          str(func2orig), str(orig2rnu), str(func2rnu)], env, log)

    # bbregister writes <reg>.mincost, older versions use <stem>.dat.mincost
    mincost_file = Path(f"{func2orig}.mincost")
    if not mincost_file.exists():
        mincost_file = func2orig.with_suffix(".dat.mincost")
    if not mincost_file.exists():
        raise RuntimeError(f"bbregister min-cost file not found near {func2orig}")
    mincost = float(mincost_file.read_text().split()[0])
    return _parse_lta_vox2vox(func2rnu), mincost


def coregister_to_t1_bbr(rest_dir: str | Path, struct_dir: str | Path, subject: str,
                         t1_file: str | Path, recon_path: str | Path, n_epis: int,
                         in_prefix: str, check_flip: bool = False) -> float:
    """Coregister realigned EPIs to the native T1 with BBR.

    Args:
        rest_dir (str | Path): subject rest folder holding the realigned EPIs.
        struct_dir (str | Path): subject struct folder for the mean functional output.
        subject (str): subject ID used in the mean-functional filename.
        t1_file (str | Path): native T1 (<subject>_rnu.nii) used as the rnu reference grid.
        recon_path (str | Path): FreeSurfer recon dir for this subject.
        n_epis (int): expected EPI count used as a sanity check.
        in_prefix (str): realigned EPI prefix ('raf' for BACS, 'rf' for ADNI).
        check_flip (bool): if True, also register the z-flipped mean EPI and keep
            whichever orientation gives the lower BBR min-cost, reversing the
            EPI slice order when the flip wins. Used for the adni3fmri source,
            whose frames are sometimes reversed.

    Returns:
        float: the bbregister min-cost for QC and threshold calibration.

    Raises:
        RuntimeError: if the realigned or coregistered EPI count does not
            match n_epis.
    """
    rest_dir, struct_dir = Path(rest_dir), Path(struct_dir)
    t1_file, recon_path = Path(t1_file), Path(recon_path)
    n_epis = int(n_epis)
    out_prefix = "c" + in_prefix

    # Skip if already coregistered
    if list(rest_dir.glob(f"{out_prefix}*.nii")):
        print("Coreg already done")
        return float("nan")

    # Check for the correct number of realigned EPIs before coregistration
    epis = sorted(rest_dir.glob(f"{in_prefix}*.nii"))
    if len(epis) != n_epis:
        raise RuntimeError(f"{len(epis)}: wrong EPI count, expected {n_epis}")

    # bbregister source: the realign mean 
    realign_in = in_prefix[1:] if in_prefix.startswith("r") else in_prefix
    means = sorted(rest_dir.glob(f"mean{realign_in}{subject}_*.nii"))
    if not means:
        raise RuntimeError(
            f"no realign mean (mean{realign_in}{subject}_*.nii) in {rest_dir}; "
            "realign did not complete")
    mov = means[0]

    env = _fs_env()
    rnu = nib.load(str(t1_file))
    flip_z = False
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        log = struct_dir / f"{out_prefix}{subject}_bbregister.log"
        vox2vox, mincost = _bbregister_to_rnu(mov, t1_file, recon_path, work, log, env)
        if check_flip:
            # Because of an issue with some ADNI subs images being z-flipped, run 
            # this process on the original and a z-flipped mean EPI, and keep the 
            # lower-cost orientation. 
            m = nib.load(str(mov))
            flipped = nib.Nifti1Image(
                np.asanyarray(m.dataobj)[:, :, ::-1].copy(), m.affine, m.header)
            mov_flip = work / f"mean_zflip_{subject}.nii"
            nib.save(flipped, mov_flip)
            log_f = struct_dir / f"{out_prefix}{subject}_bbregister_zflip.log"
            vox2vox_f, mincost_f = _bbregister_to_rnu(
                mov_flip, t1_file, recon_path, work, log_f, env)
            print(f"  flip check: min-cost {mincost:.4f} (as-is) vs "
                  f"{mincost_f:.4f} (z-flip)")
            if mincost_f < mincost:
                (struct_dir / f"{out_prefix}{subject}_zflip_applied.txt").write_text(
                    f"z-flip applied: min-cost {mincost_f:.6f} < {mincost:.6f} (as-is)\n")
                flip_z, vox2vox, mincost = True, vox2vox_f, mincost_f

    # New EPI affine: maps EPI voxels to rnu voxels, then rnu voxels to mm
    new_affine = rnu.affine @ vox2vox

    # Write the new affine into each header and rename r<x> -> cr<x>. When the
    # z-flip won, reverse each frame's slice order to match the flipped reg
    for f in epis:
        img = nib.load(str(f))
        data = np.asanyarray(img.dataobj)
        if flip_z:
            data = data[:, :, ::-1].copy()
        out = nib.Nifti1Image(data, new_affine, img.header)
        out.set_sform(new_affine, code=1)
        out.set_qform(new_affine, code=1)
        nib.save(out, rest_dir / (out_prefix + f.name[len(in_prefix):]))
        f.unlink()

    # Mean functional in struct_dir (mean of the coregistered frames)
    coreg = sorted(rest_dir.glob(f"{out_prefix}*.nii"))
    if len(coreg) != n_epis:
        raise RuntimeError(f"{len(coreg)}: wrong EPI count after rename, expected {n_epis}")
    acc = None
    for f in coreg:
        d = np.asanyarray(nib.load(str(f)).dataobj, dtype=np.float64)
        acc = d if acc is None else acc + d
    mean_func = struct_dir / f"{out_prefix}{subject}_meanFunc_rest.nii"
    mean_data = (acc / len(coreg)).astype(np.float32)
    mean_img = nib.Nifti1Image(mean_data, new_affine, nib.load(str(coreg[0])).header)
    mean_img.set_data_dtype(np.float32)
    nib.save(mean_img, mean_func)

    print(f"BBR coreg done: min-cost {mincost:.4f}  ->  {mean_func.name}")
    return mincost


if __name__ == "__main__":
    if len(sys.argv) != 8:
        sys.exit(__doc__)
    rest_dir, struct_dir, subject, t1_file, recon_path, n_epis, in_prefix = sys.argv[1:]
    coregister_to_t1_bbr(rest_dir, struct_dir, subject, t1_file, recon_path,
                         int(n_epis), in_prefix)

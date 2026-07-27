import os
import subprocess
import sys
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img
from scipy.ndimage import distance_transform_edt

# Pull the subs to process logic 
sys.path.insert(0, str(Path(__file__).parent.parent / "preproc_fmri"))
from find_subjects_to_process import get_subjects_with_pet_sessions


# Configure
SPACE           = "both"                # "pet", "fmri", or "both" (which masks to build)
COHORTS         = ["bacs", "adni"]
ATLAS           = "schaefer400"
MULTI           = True
N_JOBS          = 20
MATCH_THRESHOLD = 180                   # days: max allowed gap between fMRI and PET (PET branch)
TEST_SUBJECT    = None                  # Set to a subject ID to run on one test subject only. None to run all

# For QC - the minimum fraction of Schaefer voxels that must fall inside the
# raparc+aseg cortical ribbon. Below this, the registration is flagged as suspect
QC_CORTEX_FRAC_MIN = 0.95

ROOT = Path("/home/jagust/rmorse/Desktop/hurst_exponent")

# fsaverage Schaefer 400 annotation files
ANNOT_FILES = {
    "lh": ROOT / "atlases" / "lh.Schaefer2018_400Parcels_7Networks_order.annot",
    "rh": ROOT / "atlases" / "rh.Schaefer2018_400Parcels_7Networks_order.annot",
}

FREESURFER_HOME = "/usr/local/freesurfer_x86_64-7.1.1"

# Grab the fMRI preproc data and subs
SUBS_CSV     = ROOT / "preproc_fmri" / "subjects_to_process.csv"
PREPROC_ROOT = ROOT / "data" / "fmri" / "preproc"

# Coreg QC ratings. "unacceptable" subjects are dropped from processing
RATINGS_CSV  = PREPROC_ROOT / "qc_coreg" / "coreg_qc_ratings.csv"
# High-motion (mean FD) subjects are also dropped from processing
EXCLUDED_FWD_DIR = PREPROC_ROOT / "excluded_fwd"

# SPM coregistered-functional prefix per cohort (BACS has slice-time correction -> 'a')
COREG_PREFIX = {"bacs": "craf", "adni": "crf"}


class SessionArgs(NamedTuple):
    subject: str
    ses_num: int
    pet_date: datetime
    pet_path: Path
    cohort: str
    output_dir: Path
    subjects_dir: Path


def fill_ribbon_holes(labels: np.ndarray, ribbon_data: np.ndarray) -> np.ndarray:
    """Fills unlabeled cortical-ribbon voxels with their nearest parcel label.

    The fsaverage to surface to volume projection leaves scattered voxels inside the
    cortical ribbon without a Schaefer label, so each parcel under-covers cortex. This
    assigns every such ribbon voxel the label of its nearest already-labeled voxel,
    giving the atlas full ribbon coverage. 

    Args:
        labels (np.ndarray): Int label volume (0 = unlabeled, 1-200 LH, 201-400 RH).
        ribbon_data (np.ndarray): FreeSurfer ribbon.mgz volume, same grid as labels.

    Returns:
        np.ndarray: A new label volume with ribbon holes filled.
    """
    filled = labels.copy()
    for ribbon_val in (3, 42): # lh vs rh in ribbon.mgz
        hemi_mask    = ribbon_data == ribbon_val
        hemi_labeled = (labels > 0) & hemi_mask
        if not hemi_labeled.any():
            continue
        # Nearest labeled voxel of THIS hemisphere for every voxel in the grid
        ix, iy, iz = distance_transform_edt(~hemi_labeled, return_indices=True)[1]
        holes = hemi_mask & (labels == 0)
        filled[holes] = labels[ix[holes], iy[holes], iz[holes]]
    return filled


def process_subject_session(subject: str, ses_num: int, pet_date: datetime, pet_path: Path,
                            cohort: str, output_dir: Path, subjects_dir: Path) -> bool:
    """Warps Schaefer atlas annotations to native T1 space for one subject/session.

    Thin wrapper around _process_pet_subject_session that ensures no exception can
    escape a Pool worker, to avoid aborting a batch and discarding results.

    Args:
        subject (str): Subject ID.
        ses_num (int): Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_date (datetime): Acquisition date of this PET session.
        pet_path (Path): Session PET path.
        cohort (str): Cohort name (e.g. 'adni', 'bacs').
        output_dir (Path): Root output directory.
        subjects_dir (Path): Shared FreeSurfer subjects directory.

    Returns:
        bool: True on success, False on any failure.
    """
    try:
        return _process_pet_subject_session(subject, ses_num, pet_date, pet_path,
                                           cohort, output_dir, subjects_dir)
    except Exception as e:
        print(f"Unhandled error for {subject} ses-0{ses_num}: {e!r}")
        return False


def _process_pet_subject_session(subject: str, ses_num: int, pet_date: datetime, pet_path: Path,
                                 cohort: str, output_dir: Path, subjects_dir: Path) -> bool:
    """Warps Schaefer atlas annotations to native PET space for one subject/session.

    Gets the MRI run from the PET analysis folder (the rnu.nii symlink points 
    to the exact MRI the SUVR was generated from), then runs mri_surf2surf to
    map fsaverage annotations to the subject's surface, followed by mri_label2vol to
    project those labels into volumetric T1 space. Then it combines the two hemispheres, 
    restricts to cortical GM, and fills small ribbon gaps with the nearest parcel label. 
    It then computes a rigid-body registration between the two T1s (rnu and T1.mgz) with 
    mri_robust_register, and uses that transform with mri_vol2vol to resample the atlas 
    from T1 into PET space. Finally, it runs QC comparing the atlas to the pipeline's 
    raparc+aseg to confirm it lands on cortex in PET space.

    Args:
        subject (str): Subject ID.
        ses_num (int): Session number (1 = PET closest to fMRI, 2+ = follow-ups in order).
        pet_date (datetime): Acquisition date of this PET session.
        pet_path (Path): Session PET path.
        cohort (str): Cohort name (e.g. 'adni', 'bacs').
        output_dir (Path): Root output directory.
        subjects_dir (Path): Shared FreeSurfer subjects directory.

    Returns:
        bool: True on success, False on any failure.
    """
    print(f"\n--- Processing {subject} ses-0{ses_num} ({cohort}) ---")

    for hemi, annot in ANNOT_FILES.items():
        if not annot.exists():
            print(f"Atlas annotation file not found: {annot}")
            return False

    analysis_dir = pet_path.parent
    rnu_path = analysis_dir / "rnu.nii"
    if not rnu_path.exists():
        print(f"rnu.nii not found in PET analysis folder: {rnu_path}")
        return False
    freesurfer_dir = rnu_path.resolve().parent

    # Report which MRI session the PET was processed against (dir name is MRI_YYYY-MM-DD_*)
    mri_session_name = freesurfer_dir.parent.name
    try:
        mri_date = datetime.strptime(mri_session_name.split("_")[1], "%Y-%m-%d")
        delta = abs((mri_date - pet_date).days)
        print(f"{subject} ses-0{ses_num}: using {mri_session_name} "
              f"({delta} days from PET {pet_date.strftime('%Y-%m-%d')})")
    except (IndexError, ValueError):
        print(f"{subject} ses-0{ses_num}: using {mri_session_name}")

    subject_t1 = freesurfer_dir / "mri" / "T1.mgz"
    if not subject_t1.exists():
        print(f"T1.mgz not found: {subject_t1}")
        return False

    ses_out_dir = output_dir / cohort / f"ses-0{ses_num}" / subject
    ses_out_dir.mkdir(parents=True, exist_ok=True)

    subject_env_name = f"{subject}_ses-0{ses_num}"
    subject_link = subjects_dir / subject_env_name
    fs_target = freesurfer_dir
    try:
        os.symlink(str(fs_target), str(subject_link))
    except FileExistsError:
        if not subject_link.is_symlink() or Path(os.readlink(subject_link)) != fs_target:
            subject_link.unlink()
            os.symlink(str(fs_target), str(subject_link))

    custom_env = os.environ.copy()
    custom_env["FREESURFER_HOME"] = FREESURFER_HOME
    custom_env["SUBJECTS_DIR"]    = str(subjects_dir)
    custom_env["PATH"]            = f"{FREESURFER_HOME}/bin:" + custom_env.get("PATH", "")

    # Step 1: map atlas annotations from fsaverage to subject surface
    for hemi in ("lh", "rh"):
        tgt_annot = ses_out_dir / f"{hemi}.Schaefer2018_400Parcels_7Networks_order.annot"
        cmd = [
            "mri_surf2surf",
            "--srcsubject", "fsaverage",
            "--trgsubject", subject_env_name,
            "--hemi", hemi,
            "--sval-annot", str(ANNOT_FILES[hemi]),
            "--tval", str(tgt_annot),
        ]
        try:
            subprocess.run(cmd, env=custom_env, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as e:
            print(f"mri_surf2surf failed ({hemi}) for {subject}: {e.stderr}")
            return False

    # Step 2: project surface annotations to volumetric T1 space
    for hemi in ("lh", "rh"):
        tgt_annot = ses_out_dir / f"{hemi}.Schaefer2018_400Parcels_7Networks_order.annot"
        out_vol   = ses_out_dir / f"{subject}_ses-0{ses_num}_{ATLAS}_t1_{hemi}.nii.gz"
        cmd = [
            "mri_label2vol",
            "--annot",      str(tgt_annot),
            "--temp",       str(subject_t1),
            "--identity",
            "--fillthresh", "0.5",
            "--proj",       "frac", "0", "1", "0.1",
            "--subject",    subject_env_name,
            "--hemi",       hemi,
            "--o",          str(out_vol),
        ]
        try:
            subprocess.run(cmd, env=custom_env, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as e:
            print(f"mri_label2vol failed ({hemi}) for {subject}: {e.stderr}")
            return False

    # Step 3: combine lh/rh label volumes and restrict to cortical GM via ribbon.mgz (3 = lh GM, 42 = rh GM)
    ribbon_path = freesurfer_dir / "mri" / "ribbon.mgz"
    if not ribbon_path.exists():
        print(f"ribbon.mgz not found: {ribbon_path}")
        return False

    lh_img  = nib.load(ses_out_dir / f"{subject}_ses-0{ses_num}_{ATLAS}_t1_lh.nii.gz")
    rh_img  = nib.load(ses_out_dir / f"{subject}_ses-0{ses_num}_{ATLAS}_t1_rh.nii.gz")
    lh_data = lh_img.get_fdata().astype(np.int32)
    rh_data = rh_img.get_fdata().astype(np.int32)
    ribbon_data = nib.load(ribbon_path).get_fdata()

    if not (lh_data.shape == rh_data.shape == ribbon_data.shape):
        print(f"Voxel-grid mismatch for {subject} ses-0{ses_num}: "
              f"lh {lh_data.shape}, rh {rh_data.shape}, ribbon {ribbon_data.shape}")
        return False

    # Each hemisphere's annot numbers its 200 parcels 1-200 independently, so the rh volume 
    # reuses the lh IDs. Offset rh by 200 to recover the numbering (1-200 = LH, 201-400 = RH) 
    rh_data[rh_data > 0] += 200

    gm_mask = np.isin(ribbon_data, [3, 42])
    combined_data = np.where(lh_data > 0, lh_data, rh_data) * gm_mask

    # Close the projection gaps: give each unlabeled ribbon voxel its nearest
    # parcel label so the Schaefer atlas covers the full cortical ribbon
    combined_data = fill_ribbon_holes(combined_data, ribbon_data)

    # Atlas in FreeSurfer T1 (conformed) space -- only an intermediate (vol2vol target)
    t1_out = ses_out_dir / f"{subject}_ses-0{ses_num}_{ATLAS}_t1space.nii.gz"
    nib.save(
        nib.Nifti1Image(combined_data.astype(np.int32), lh_img.affine),
        t1_out,
    )

    # Step 4: Register rnu.nii (the T1 in PET/suvr_cereg space) to the FreeSurfer
    # T1.mgz with mri_robust_register.
    reg_file = ses_out_dir / f"{subject}_ses-0{ses_num}_rnu_to_t1.lta"
    if not reg_file.exists():
        cmd = [
            "mri_robust_register",
            "--mov",   str(rnu_path),
            "--dst",   str(subject_t1),
            "--lta",   str(reg_file),
            "--satit",
        ]
        try:
            subprocess.run(cmd, env=custom_env, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as e:
            print(f"mri_robust_register failed for {subject}: {e.stderr}")
            t1_out.unlink(missing_ok=True)
            return False

    # Step 5: Resample combined atlas from T1.mgz to rnu.nii (PET) space
    pet_out = ses_out_dir / f"{subject}_ses-0{ses_num}_{ATLAS}_petspace.nii.gz"
    cmd = [
        "mri_vol2vol",
        "--mov",    str(rnu_path),
        "--targ",   str(t1_out),
        "--lta",    str(reg_file),
        "--inv",
        "--interp", "nearest",
        "--o",      str(pet_out),
    ]
    try:
        subprocess.run(cmd, env=custom_env, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        print(f"mri_vol2vol failed for {subject}: {e.stderr}")
        t1_out.unlink(missing_ok=True)
        return False

    # Step 6: QC: compare the atlas to the already generated raparc+aseg atlas
    # which is correctly in PET space. Failures are reported but the output 
    # is kept on disk for inspection
    rap_path = pet_path.parent / "raparc+aseg.nii"
    if not rap_path.exists():
        print(f"WARNING: raparc+aseg.nii not found for QC ({subject} ses-0{ses_num}): {rap_path}")
    else:
        out_img = nib.load(pet_out)
        rap_img = nib.load(rap_path)
        if out_img.shape != rap_img.shape or not np.allclose(out_img.affine, rap_img.affine, atol=1e-3):
            print(f"WARNING: QC grid mismatch vs raparc+aseg for {subject} ses-0{ses_num}: "
                  f"atlas {out_img.shape} vs raparc+aseg {rap_img.shape}. Output kept: {pet_out}")
        else:
            rap_data   = rap_img.get_fdata()
            atlas_mask = out_img.get_fdata() > 0
            cortex     = (rap_data >= 1000) & (rap_data < 3000)
            overlap    = (atlas_mask & cortex).sum()
            frac = overlap / atlas_mask.sum() if atlas_mask.any() else 0.0
            if frac < QC_CORTEX_FRAC_MIN:
                print(f"WARNING: low atlas-on-cortex overlap for {subject} ses-0{ses_num}: "
                      f"{frac:.3f} of Schaefer voxels inside raparc+aseg cortex "
                      f"(threshold {QC_CORTEX_FRAC_MIN}); possible misregistration. Output kept: {pet_out}")
            else:
                print(f"QC OK ({subject} ses-0{ses_num}): {frac:.3f} of Schaefer voxels on cortex")
            dk_cov = overlap / cortex.sum() if cortex.any() else 0.0
            dk_msg = f"{dk_cov:.3f} of DK cortex has a Schaefer label ({subject} ses-0{ses_num})"
            print(f"WARNING: low {dk_msg}" if dk_cov < QC_CORTEX_FRAC_MIN else dk_msg)

    # Remove intermediate hemispheric volumes, per-subject annotations, and the T1-space atlas
    for hemi in ("lh", "rh"):
        (ses_out_dir / f"{subject}_ses-0{ses_num}_{ATLAS}_t1_{hemi}.nii.gz").unlink(missing_ok=True)
        (ses_out_dir / f"{hemi}.Schaefer2018_400Parcels_7Networks_order.annot").unlink(missing_ok=True)
    t1_out.unlink(missing_ok=True)

    print(f"Done: {subject} ses-0{ses_num}")
    return True


def process_fmri_subject(subject: str, cohort: str, recon_path: str, output_dir: Path,
                         subjects_dir: Path) -> bool:
    """Warps Schaefer to one subject's resting-state space. Pool-worker safe wrapper."""
    try:
        return _process_fmri_subject(subject, cohort, recon_path, output_dir, subjects_dir)
    except Exception as e:
        print(f"Unhandled error for {subject} (fMRI): {e!r}")
        return False


def _process_fmri_subject(subject: str, cohort: str, recon_path: str, output_dir: Path,
                          subjects_dir: Path) -> bool:
    """Warps Schaefer to one subject's resting-state space.

    Uses the FreeSurfer 7.1 recon (recon_path from SUBS_CSV) the BOLD was preprocessed
    against, projects fsaverage Schaefer onto that recon's T1, registers struct_1/rnu to
    T1.mgz and resamples the atlas into that rnu space, then nearest-neighbour resamples
    Schaefer onto the mean-functional grid. The DK atlas in BOLD space is reused directly
    from preproc (reslicedtorest_*). QC checks Schaefer-on-DK overlap on the BOLD grid.

    Args:
        subject (str): Subject ID.
        cohort (str): Cohort name (e.g. 'adni', 'bacs').
        recon_path (str): FreeSurfer 7.1 recon directory the BOLD was preprocessed against.
        output_dir (Path): Root output directory.
        subjects_dir (Path): Shared FreeSurfer subjects directory.

    Returns:
        bool: True on success, False on any failure.
    """
    print(f"\n--- Processing {subject} ({cohort}) [fMRI] ---")

    for hemi, annot in ANNOT_FILES.items():
        if not annot.exists():
            print(f"Atlas annotation file not found: {annot}")
            return False

    # The recon the BOLD was preprocessed against (FS 7.1, from SUBS_CSV)
    freesurfer_dir = Path(recon_path)
    subject_t1 = freesurfer_dir / "mri" / "T1.mgz"
    if not subject_t1.exists():
        print(f"recon T1.mgz not found for {subject}: {subject_t1}")
        return False
    print(f"{subject}: fMRI recon (FS 7.1) -> {freesurfer_dir}")

    struct_dir = PREPROC_ROOT / cohort / subject / "struct_1"
    rnu_path  = struct_dir / f"{subject}_rnu.nii"
    mean_path = struct_dir / f"{COREG_PREFIX[cohort]}{subject}_meanFunc_rest.nii"
    dk_bold   = struct_dir / f"reslicedtorest_{subject}_raparc+aseg.nii"
    for p in (rnu_path, mean_path, dk_bold):
        if not p.exists():
            print(f"Required preproc output not found for {subject}: {p}")
            return False

    ses_out_dir = output_dir / cohort / "ses-01" / subject
    ses_out_dir.mkdir(parents=True, exist_ok=True)

    # Symlink the recon into the shared subjects env directory (repoint if stale)
    subject_env_name = f"{subject}_fmri"
    subject_link = subjects_dir / subject_env_name
    try:
        os.symlink(str(freesurfer_dir), str(subject_link))
    except FileExistsError:
        if not subject_link.is_symlink() or Path(os.readlink(subject_link)) != freesurfer_dir:
            subject_link.unlink()
            os.symlink(str(freesurfer_dir), str(subject_link))

    custom_env = os.environ.copy()
    custom_env["FREESURFER_HOME"] = FREESURFER_HOME
    custom_env["SUBJECTS_DIR"]    = str(subjects_dir)
    custom_env["PATH"]            = f"{FREESURFER_HOME}/bin:" + custom_env.get("PATH", "")

    # Step 1: map atlas annotations from fsaverage to subject surface
    for hemi in ("lh", "rh"):
        tgt_annot = ses_out_dir / f"{hemi}.Schaefer2018_400Parcels_7Networks_order.annot"
        cmd = [
            "mri_surf2surf",
            "--srcsubject", "fsaverage",
            "--trgsubject", subject_env_name,
            "--hemi", hemi,
            "--sval-annot", str(ANNOT_FILES[hemi]),
            "--tval", str(tgt_annot),
        ]
        try:
            subprocess.run(cmd, env=custom_env, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as e:
            print(f"mri_surf2surf failed ({hemi}) for {subject}: {e.stderr}")
            return False

    # Step 2: project surface annotations to volumetric T1 space
    for hemi in ("lh", "rh"):
        tgt_annot = ses_out_dir / f"{hemi}.Schaefer2018_400Parcels_7Networks_order.annot"
        out_vol   = ses_out_dir / f"{subject}_ses-01_{ATLAS}_t1_{hemi}.nii.gz"
        cmd = [
            "mri_label2vol",
            "--annot",      str(tgt_annot),
            "--temp",       str(subject_t1),
            "--identity",
            "--fillthresh", "0.5",
            "--proj",       "frac", "0", "1", "0.1",
            "--subject",    subject_env_name,
            "--hemi",       hemi,
            "--o",          str(out_vol),
        ]
        try:
            subprocess.run(cmd, env=custom_env, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as e:
            print(f"mri_label2vol failed ({hemi}) for {subject}: {e.stderr}")
            return False

    # Step 3: combine lh/rh, restrict to cortical GM via ribbon.mgz (3 = lh GM, 42 = rh GM), fill gaps
    ribbon_path = freesurfer_dir / "mri" / "ribbon.mgz"
    if not ribbon_path.exists():
        print(f"ribbon.mgz not found: {ribbon_path}")
        return False

    lh_img  = nib.load(ses_out_dir / f"{subject}_ses-01_{ATLAS}_t1_lh.nii.gz")
    rh_img  = nib.load(ses_out_dir / f"{subject}_ses-01_{ATLAS}_t1_rh.nii.gz")
    lh_data = lh_img.get_fdata().astype(np.int32)
    rh_data = rh_img.get_fdata().astype(np.int32)
    ribbon_data = nib.load(ribbon_path).get_fdata()

    if not (lh_data.shape == rh_data.shape == ribbon_data.shape):
        print(f"Voxel-grid mismatch for {subject}: "
              f"lh {lh_data.shape}, rh {rh_data.shape}, ribbon {ribbon_data.shape}")
        return False

    rh_data[rh_data > 0] += 200  # 1-200 = LH, 201-400 = RH
    gm_mask = np.isin(ribbon_data, [3, 42])
    combined_data = np.where(lh_data > 0, lh_data, rh_data) * gm_mask
    combined_data = fill_ribbon_holes(combined_data, ribbon_data)

    t1_out = ses_out_dir / f"{subject}_ses-01_{ATLAS}_t1space.nii.gz"
    nib.save(nib.Nifti1Image(combined_data.astype(np.int32), lh_img.affine), t1_out)

    # Step 4: register struct_1/rnu to the recon T1.mgz
    reg_file = ses_out_dir / f"{subject}_ses-01_fmri_rnu_to_t1.lta"
    cmd = [
        "mri_robust_register",
        "--mov",   str(rnu_path),
        "--dst",   str(subject_t1),
        "--lta",   str(reg_file),
        "--satit",
    ]
    try:
        subprocess.run(cmd, env=custom_env, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        print(f"mri_robust_register failed for {subject}: {e.stderr}")
        t1_out.unlink(missing_ok=True)
        return False

    # Step 5: resample the atlas from T1.mgz into struct_1's rnu space
    rnu_out = ses_out_dir / f"{subject}_ses-01_{ATLAS}_rnuspace.nii.gz"
    cmd = [
        "mri_vol2vol",
        "--mov",    str(rnu_path),
        "--targ",   str(t1_out),
        "--lta",    str(reg_file),
        "--inv",
        "--interp", "nearest",
        "--o",      str(rnu_out),
    ]
    try:
        subprocess.run(cmd, env=custom_env, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        print(f"mri_vol2vol failed for {subject}: {e.stderr}")
        t1_out.unlink(missing_ok=True)
        return False

    # Step 6: nearest-neighbour resample Schaefer (rnu space) onto the mean-functional grid
    mean_img  = nib.load(mean_path)
    fmri_out  = ses_out_dir / f"{subject}_ses-01_{ATLAS}_fmrispace.nii.gz"
    nib.save(resample_to_img(nib.load(rnu_out), mean_img, interpolation="nearest"), fmri_out)

    # Step 7: QC: fraction of Schaefer voxels inside the DK cortical ribbon
    atlas_img  = nib.load(fmri_out)
    atlas_mask = atlas_img.get_fdata() > 0
    dk_data    = nib.load(dk_bold).get_fdata()
    cortex     = (dk_data >= 1000) & (dk_data < 3000)
    frac = (atlas_mask & cortex).sum() / atlas_mask.sum() if atlas_mask.any() else 0.0
    if frac < QC_CORTEX_FRAC_MIN:
        print(f"WARNING: low atlas-on-cortex overlap for {subject}: {frac:.3f} of Schaefer "
              f"voxels inside DK cortex (threshold {QC_CORTEX_FRAC_MIN}); possible "
              f"misregistration. Output kept: {fmri_out}")
    else:
        print(f"QC OK ({subject}): {frac:.3f} of Schaefer voxels on cortex")

    # Remove intermediates. Keep the BOLD-grid Schaefer and the .lta record
    for hemi in ("lh", "rh"):
        (ses_out_dir / f"{subject}_ses-01_{ATLAS}_t1_{hemi}.nii.gz").unlink(missing_ok=True)
        (ses_out_dir / f"{hemi}.Schaefer2018_400Parcels_7Networks_order.annot").unlink(missing_ok=True)
    t1_out.unlink(missing_ok=True)
    rnu_out.unlink(missing_ok=True)

    print(f"Done: {subject} (fMRI)")
    return True


def excluded_coreg_subjects(cohort: str) -> set[str]:
    """Returns the subject IDs rated "unacceptable" in coreg QC for one cohort
    so they are not processed.

    Args:
        cohort (str): Cohort name ('bacs' or 'adni').

    Returns:
        set[str]: Unacceptable subject IDs (empty if the ratings CSV is absent).
    """
    if not RATINGS_CSV.exists():
        print(f"WARNING: coreg ratings CSV not found, no coreg exclusion applied: {RATINGS_CSV}")
        return set()
    r = pd.read_csv(RATINGS_CSV)
    bad = r[(r["cohort"] == cohort) & (r["rating"] == "unacceptable")]
    return set(bad["subject"])


def excluded_fwd_subjects(cohort: str) -> set[str]:
    """Returns the subject IDs excluded for high motion (mean FD) for one 
    cohort so they are not processed.

    Args:
        cohort (str): Cohort name ('bacs' or 'adni').

    Returns:
        set[str]: High-motion subject IDs (empty if the directory is absent).
    """
    cohort_dir = EXCLUDED_FWD_DIR / cohort
    if not cohort_dir.exists():
        return set()
    return {d.name for d in cohort_dir.iterdir() if d.is_dir()}


def load_preproc_subjects(cohort: str) -> pd.DataFrame:
    """Returns the preproc CSV rows for one cohort, minus coreg- and motion-
    excluded subjects.

    Args:
        cohort (str): Cohort name ('bacs' or 'adni').

    Returns:
        pd.DataFrame: CSV rows for the cohort (filtered to TEST_SUBJECT when set).
    """
    df = pd.read_csv(SUBS_CSV)
    df = df[df["cohort"] == cohort]
    excluded = excluded_coreg_subjects(cohort) | excluded_fwd_subjects(cohort)
    if excluded:
        before = len(df)
        df = df[~df["id"].isin(excluded)]
        print(f"{cohort}: dropped {before - len(df)} excluded subject(s)")
    if TEST_SUBJECT is not None:
        df = df[df["id"] == TEST_SUBJECT]
    return df


def get_pet_sessions_to_process(
    output_dir: Path, cohort: str, subjects_dir: Path
) -> list[SessionArgs]:
    """Returns SessionArgs tuples for PET sessions not yet processed.

    Enumerates each subject's matched PET sessions, restricted to the subjects in the
    preproc CSV, and skips sessions whose PET-space output already exists.

    Args:
        output_dir (Path): Root output directory.
        cohort (str): Cohort name (e.g. 'adni', 'bacs').
        subjects_dir (Path): Shared FreeSurfer subjects directory (contains fsaverage symlink).

    Returns:
        list[SessionArgs]: SessionArgs ready to pass to process_subject_session.
    """
    keep = set(load_preproc_subjects(cohort)["id"])
    all_sessions = [
        (s, sess) for s, sess in get_subjects_with_pet_sessions(cohort, MATCH_THRESHOLD)
        if s in keep
    ]

    to_process = []
    skipped    = 0

    for subject, sessions in all_sessions:
        for ses_num, pet_date, pet_path in sessions:
            sub_out_dir = output_dir / cohort / f"ses-0{ses_num}" / subject
            pet_out     = sub_out_dir / f"{subject}_ses-0{ses_num}_{ATLAS}_petspace.nii.gz"
            if pet_out.exists():
                skipped += 1
            else:
                to_process.append(
                    SessionArgs(subject, ses_num, pet_date, pet_path, cohort, output_dir, subjects_dir)
                )

    print(f"Number of sessions to process: {len(to_process)}")
    print(f"Number of sessions already done: {skipped}")
    return to_process


def get_fmri_subjects_to_process(
    output_dir: Path, cohort: str, subjects_dir: Path
) -> list:
    """Returns (subject, cohort, recon_path, output_dir, subjects_dir) tuples for the
    cohort's preproc-CSV subjects whose fMRI-space Schaefer output does not yet exist.
    """
    df = load_preproc_subjects(cohort)

    to_process = []
    skipped    = 0
    for _, row in df.iterrows():
        subject = row["id"]
        out = output_dir / cohort / "ses-01" / subject / f"{subject}_ses-01_{ATLAS}_fmrispace.nii.gz"
        if out.exists():
            skipped += 1
        else:
            to_process.append((subject, cohort, row["recon_path"], output_dir, subjects_dir))

    print(f"Number of fMRI subjects to process: {len(to_process)}")
    print(f"Number of fMRI subjects already done: {skipped}")
    return to_process


def main():
    print("-" * 60)
    print(f"Running fsaverage_t1_pet_fmri.py (SPACE={SPACE})")
    print("-" * 60)

    output_dir = ROOT / "data" / ATLAS / "t1_masks"

    # Shared subjects env directory containing the fsaverage symlink (SUBJECTS_DIR)
    subjects_dir = output_dir / "_subjects_env"
    subjects_dir.mkdir(parents=True, exist_ok=True)
    fsaverage_link = subjects_dir / "fsaverage"
    if not fsaverage_link.is_symlink():
        os.symlink(f"{FREESURFER_HOME}/subjects/fsaverage", str(fsaverage_link))
    os.environ['SUBJECTS_DIR'] = str(subjects_dir)

    # "both" builds the PET-space and fMRI-space masks in one run
    spaces = ["pet", "fmri"] if SPACE == "both" else [SPACE]

    for cohort in COHORTS:
        for space in spaces:
            print("\n" + "-" * 40)
            print(f"Processing {cohort} [{space}]")
            print("-" * 40)

            if space == "fmri":
                sessions = get_fmri_subjects_to_process(output_dir, cohort, subjects_dir)
                worker   = process_fmri_subject
            else:
                sessions = get_pet_sessions_to_process(output_dir, cohort, subjects_dir)
                worker   = process_subject_session

            if not sessions:
                print(f"No {space} sessions to process for {cohort}.")
                continue

            if MULTI:
                n_jobs = min(N_JOBS, os.cpu_count() or 1)
                with Pool(n_jobs) as pool:
                    results = pool.starmap(worker, sessions)
            else:
                results = [worker(*args) for args in sessions]

            n_ok = sum(results)
            print(f"\n{cohort} [{space}]: {n_ok}/{len(sessions)} succeeded, "
                  f"{len(sessions) - n_ok} failed.")

    print("\nDone.")


if __name__ == "__main__":
    main()

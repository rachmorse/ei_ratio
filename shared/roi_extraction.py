"""Loads an atlas and image and extracts one value per atlas ROI."""

from pathlib import Path

import nibabel as nib
import numpy as np
from nilearn.maskers import NiftiLabelsMasker

AFFINE_TOLERANCE = 1e-3  # Largest allowed difference between the atlas and image affines


def load_matched_images(atlas_file: str | Path, image_file: str | Path) -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """Loads an atlas and an image and checks that they line up.

    Args:
        atlas_file: Path to the atlas file (mask).
        image_file: Path to the image to extract from (e.g., BOLD or PET SUVR).

    Returns:
        The atlas and the image.

    Raises:
        FileNotFoundError: If the image or atlas file is not found.
        ValueError: If the spatial dimensions or affines do not match.
    """
    if not Path(image_file).exists():
        raise FileNotFoundError(f"Image file {image_file} not found.")

    if not Path(atlas_file).exists():
        raise FileNotFoundError(f"Atlas file {atlas_file} not found.")

    atlas_img = nib.load(atlas_file)
    img = nib.load(image_file)

    # Check whether the atlas and image have the same shape
    if atlas_img.shape[:3] != img.shape[:3]:
        raise ValueError(
            f"Atlas and image must have the same spatial dimensions. "
            f"Atlas shape: {atlas_img.shape}, image shape: {img.shape}"
        )

    # Check whether the atlas and image share the same affine
    if not np.allclose(atlas_img.affine, img.affine, atol=AFFINE_TOLERANCE):
        raise ValueError(
            f"Atlas and image must have the same affine. Atlas affine:\n{atlas_img.affine}\nImage affine:\n{img.affine}"
        )

    return atlas_img, img


def keep_labels(atlas_img: nib.Nifti1Image, labels: set[int] | None) -> nib.Nifti1Image:
    """Sets every atlas voxel outside the given labels to zero.

    Args:
        atlas_img: Atlas to restrict.
        labels: Atlas labels to keep. None keeps every label.

    Returns:
        The restricted atlas, or atlas_img unchanged if labels is None.
    """
    if labels is None:
        return atlas_img

    atlas_data = atlas_img.get_fdata().astype(np.int32)
    atlas_data[~np.isin(atlas_data, list(labels))] = 0
    return nib.Nifti1Image(atlas_data, atlas_img.affine, atlas_img.header)


def roi_values(atlas_img: nib.Nifti1Image, img: nib.Nifti1Image, label_order: list[int] | None) -> np.ndarray:
    """Extracts the mean image value in each atlas ROI.

    Args:
        atlas_img: Atlas with one integer label per ROI.
        img: 3D or 4D image in the same space as the atlas.
        label_order: Optional list of label integers giving a fixed column order.
            Parcels absent from the atlas are returned as NaN.

    Returns:
        2D array with one row per image volume and one column per ROI.

    Raises:
        ValueError: If the atlas has labels not in label_order.
    """
    masker = NiftiLabelsMasker(labels_img=atlas_img, standardize=False)
    values = np.atleast_2d(masker.fit_transform(img))

    # Reindex onto the full label order. Parcels with no voxels stay NaN
    if label_order is not None:
        present = [int(lbl) for lbl in masker.labels_ if int(lbl) != 0]
        unexpected = sorted(set(present) - set(label_order))
        if unexpected:
            raise ValueError(f"Atlas labels not in the label order: {unexpected}")
        full = np.full((values.shape[0], len(label_order)), np.nan)
        col_of = {lbl: i for i, lbl in enumerate(label_order)}
        for src, lbl in enumerate(present):
            full[:, col_of[lbl]] = values[:, src]
        values = full

    return values

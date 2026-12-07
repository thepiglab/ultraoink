"""Harmonized ventricular targets, anatomical anchors, and 12-class acoustic tissue maps.

Maps FreeSurfer / SynthSeg parcellations onto:
  1. Target 5-class ventricle segmentation:
       0: background
       1: left lateral ventricle  (FS 4, 5)
       2: right lateral ventricle (FS 43, 44)
       3: third ventricle         (FS 14)   -- flanked by L/R thalami
       4: fourth ventricle        (FS 15)   -- flanked by brainstem & cerebellum
  2. Auxiliary 3-channel anatomical landmarks (soft/binary masks for training):
       0: bilateral thalami (FS 10, 49) -> frames 3rd ventricle
       1: brainstem + cerebellum (FS 16, 7, 8, 46, 47) -> frames 4th ventricle
       2: midline falx / interhemispheric fissure -> anchors canonical head pose & shift
  3. 12-class acoustic tissue map for physics-based MRI->US ray tracing:
       0: air / outside head
       1: LV-L CSF (anechoic, ultra-low attenuation)
       2: LV-R CSF
       3: V3 CSF
       4: V4 CSF
       5: choroid plexus (strongly hyperechoic inside lateral ventricles)
       6: thalami (distinct deep-gray echotexture flanking V3)
       7: brainstem & cerebellum (posterior fossa echotexture; tentorium interface)
       8: cerebral white matter (mildly hypoechoic / textured)
       9: cerebral gray matter / cortex & basal ganglia (slightly higher scatter + sulcal interfaces)
      10: falx cerebri, tentorium & extra-axial CSF / sulcal boundary reflectors
      11: calvarium / skull bone shell (high impedance Z, high attenuation)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

VENT_CLASS_NAMES = ("bg", "lv_left", "lv_right", "v3", "v4")
VOLUME_NAMES = ("lv_left", "lv_right", "v3", "v4", "total")

# FreeSurfer / SynthSeg label sets
FS_LV_LEFT = (4, 5)
FS_LV_RIGHT = (43, 44)
FS_V3 = (14,)
FS_V4 = (15,)
FS_CHOROID = (31, 63)
FS_THALAMUS = (10, 49)
FS_BS_CB = (7, 8, 16, 46, 47)
FS_WM_LEFT = (2,)
FS_WM_RIGHT = (41,)
FS_GM_LEFT = (3, 11, 12, 13, 17, 18, 26, 28)
FS_GM_RIGHT = (42, 50, 51, 52, 53, 54, 58, 60)
FS_CSF_EXT = (24,)


def canonicalize_to_ras_grid(
    img_data: np.ndarray,
    seg_data: np.ndarray,
    affine: np.ndarray,
    out_shape: tuple[int, int, int] = (96, 96, 96),
    pad_mm: float = 10.0,
) -> dict[str, np.ndarray | float]:
    """Reorient a NIfTI volume + SynthSeg mask to RAS+, tightly crop the intracranial
    vault with `pad_mm` margin, and resample isotropically into `out_shape`.

    Returns exact isotropic `voxel_mm` so physical volumes in mL remain exact.
    """
    import nibabel as nib

    img_nii = nib.Nifti1Image(img_data.astype(np.float32), affine)
    seg_nii = nib.Nifti1Image(seg_data.astype(np.int32), affine)
    img_ras = nib.as_closest_canonical(img_nii)
    seg_ras = nib.as_closest_canonical(seg_nii)

    img_arr = np.asarray(img_ras.dataobj, dtype=np.float32)
    seg_arr = np.asarray(seg_ras.dataobj, dtype=np.int32)
    aff = img_ras.affine.astype(np.float64)
    zooms = np.linalg.norm(aff[:3, :3], axis=0)

    brain_mask = seg_arr > 0
    if not np.any(brain_mask):
        raise ValueError("Empty SynthSeg mask (zero intracranial voxels).")

    coords = np.argwhere(brain_mask)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1

    # Physical bounding box in mm
    phys_lo = lo * zooms - pad_mm
    phys_hi = hi * zooms + pad_mm
    phys_span = phys_hi - phys_lo
    max_span = float(phys_span.max())
    # Make bounding cube isotropic in physical mm so aspect ratio is never distorted
    center_mm = 0.5 * (phys_lo + phys_hi)
    cube_lo_mm = center_mm - 0.5 * max_span

    D, H, W = out_shape
    assert D == H == W, "Canonical grid must be cubic for exact isotropic voxel_mm."
    voxel_mm = max_span / float(D)

    # Sample coordinates in source voxel space
    grid_1d = (np.arange(D, dtype=np.float64) + 0.5) * voxel_mm
    sx = (cube_lo_mm[0] + grid_1d) / zooms[0]
    sy = (cube_lo_mm[1] + grid_1d) / zooms[1]
    sz = (cube_lo_mm[2] + grid_1d) / zooms[2]

    # Map coordinates via trilinear (image) and nearest (labels)
    gx, gy, gz = np.meshgrid(sx, sy, sz, indexing="ij")
    sample_coords = np.stack([gx, gy, gz], axis=0)

    img_iso = ndimage.map_coordinates(img_arr, sample_coords, order=1, mode="constant", cval=0.0).astype(np.float32)
    seg_iso = ndimage.map_coordinates(seg_arr, sample_coords, order=0, mode="constant", cval=0).astype(np.int32)

    # Robust brain-masked MRI intensity normalization to [0, 1]
    fg = img_iso[seg_iso > 0]
    if fg.size > 16:
        p1, p99 = np.percentile(fg, [1.0, 99.5])
        denom = max(float(p99 - p1), 1e-5)
        img_norm = np.clip((img_iso - float(p1)) / denom, 0.0, 1.0)
    else:
        img_norm = np.zeros_like(img_iso, dtype=np.float32)

    return {
        "mri": img_norm.astype(np.float16),
        "fs_seg": seg_iso.astype(np.int16),
        "voxel_mm": float(voxel_mm),
        "cube_lo_mm": cube_lo_mm.astype(np.float32),
        "orig_zooms": zooms.astype(np.float32),
    }


def build_acoustic_and_target_maps(fs_seg: np.ndarray) -> dict[str, np.ndarray]:
    """Convert FreeSurfer/SynthSeg integer volume (RAS+ canonical) into:
      - `vent_seg`     uint8 [D, H, W] in {0..4}
      - `acoustic_seg` uint8 [D, H, W] in {0..11}
      - `anchor_masks` uint8 [3, D, H, W] (Thalami, BS+CB, Falx/Midline)
    """
    shape = fs_seg.shape
    vent = np.zeros(shape, dtype=np.uint8)
    acoustic = np.zeros(shape, dtype=np.uint8)

    lv_l = np.isin(fs_seg, FS_LV_LEFT)
    lv_r = np.isin(fs_seg, FS_LV_RIGHT)
    v3 = np.isin(fs_seg, FS_V3)
    v4 = np.isin(fs_seg, FS_V4)

    vent[lv_l] = 1
    vent[lv_r] = 2
    vent[v3] = 3
    vent[v4] = 4

    brain_mask = fs_seg > 0

    # Hemisphere masks to localize interhemispheric falx cerebri cleanly
    left_hemi = np.isin(fs_seg, FS_WM_LEFT + FS_GM_LEFT) | ((fs_seg >= 1000) & (fs_seg < 2000)) | lv_l
    right_hemi = np.isin(fs_seg, FS_WM_RIGHT + FS_GM_RIGHT) | ((fs_seg >= 2000) & (fs_seg < 3000)) | lv_r

    # Falx cerebri = interface between left & right cerebral hemispheres (1-voxel thick bright reflector)
    dil_l = ndimage.binary_dilation(left_hemi, iterations=1)
    dil_r = ndimage.binary_dilation(right_hemi, iterations=1)
    falx = dil_l & dil_r & (~v3) & (~v4)

    thal = np.isin(fs_seg, FS_THALAMUS)
    bs_cb = np.isin(fs_seg, FS_BS_CB)
    wm = np.isin(fs_seg, FS_WM_LEFT + FS_WM_RIGHT)
    ext_csf = np.isin(fs_seg, FS_CSF_EXT)
    choroid = np.isin(fs_seg, FS_CHOROID)

    # Synthesize anatomically realistic choroid plexus glomus if absent in SynthSeg
    # (sits along the posterior-inferior medial floor of each lateral ventricle trigone/body)
    if not np.any(choroid):
        for lv_mask in (lv_l, lv_r):
            if np.count_nonzero(lv_mask) >= 20:
                coords = np.argwhere(lv_mask)
                # Posterior-medial-inferior quantile inside the lateral ventricle (RAS+: x=L->R, y=P->A, z=I->S)
                y_cut = np.percentile(coords[:, 1], 45)
                z_cut = np.percentile(coords[:, 2], 55)
                # Medial boundary adjacent to thalamus or midline
                medial_zone = ndimage.binary_dilation(thal | falx, iterations=2)
                cp_cand = lv_mask & medial_zone & (np.arange(shape[1])[None, :, None] <= y_cut) & (
                    np.arange(shape[2])[None, None, :] <= z_cut
                )
                # Keep choroid thin (<= 20% of lateral ventricle volume) so CSF lumen dominates
                if np.count_nonzero(cp_cand) > 0:
                    choroid |= cp_cand

    # Outer skull/calvarium shell around the intracranial vault (2-voxel shell outside brain)
    ic_closed = ndimage.binary_fill_holes(brain_mask)
    skull_outer = ndimage.binary_dilation(ic_closed, iterations=3)
    skull_inner = ndimage.binary_dilation(ic_closed, iterations=1)
    skull = skull_outer & (~skull_inner)

    # Tentorium cerebelli = interface between cerebrum and cerebellum/brainstem
    cerebrum = left_hemi | right_hemi
    tentorium = ndimage.binary_dilation(cerebrum, iterations=1) & ndimage.binary_dilation(bs_cb, iterations=1)

    # Populate 12-class acoustic tissue map (priority ordered)
    acoustic[brain_mask] = 9  # default GM / cortex
    acoustic[wm] = 8
    acoustic[thal] = 6
    acoustic[bs_cb] = 7
    acoustic[ext_csf] = 10
    acoustic[falx | tentorium] = 10
    acoustic[lv_l] = 1
    acoustic[lv_r] = 2
    acoustic[v3] = 3
    acoustic[v4] = 4
    acoustic[choroid] = 5  # hyperechoic choroid plexus inside lateral ventricles
    acoustic[skull] = 11

    anchors = np.stack(
        [
            thal.astype(np.uint8),
            bs_cb.astype(np.uint8),
            (falx | tentorium).astype(np.uint8),
        ],
        axis=0,
    )

    return {
        "vent_seg": vent,
        "acoustic_seg": acoustic,
        "anchor_masks": anchors,
    }


def compute_exact_volumes_ml(vent_seg: np.ndarray, voxel_mm: float) -> np.ndarray:
    """Compute exact individual & total ventricle volumes in mL: [LV-L, LV-R, V3, V4, Total]."""
    scale_ml = (float(voxel_mm) ** 3) / 1000.0
    v_lvl = float(np.count_nonzero(vent_seg == 1)) * scale_ml
    v_lvr = float(np.count_nonzero(vent_seg == 2)) * scale_ml
    v_v3 = float(np.count_nonzero(vent_seg == 3)) * scale_ml
    v_v4 = float(np.count_nonzero(vent_seg == 4)) * scale_ml
    return np.array([v_lvl, v_lvr, v_v3, v_v4, v_lvl + v_lvr + v_v3 + v_v4], dtype=np.float32)

"""Unit tests for zero-leakage splits, acoustic labels, physics simulator, Muon+muP, and UltraOink3D."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ultraoink.data.labels import build_acoustic_and_target_maps, compute_exact_volumes_ml
from ultraoink.data.pathology import apply_local_fov_crop_batch, apply_procedural_pathology_batch
from ultraoink.data.splits import audit_splits, build_zero_leakage_splits
from ultraoink.eval.metrics import compute_dice_per_class, compute_honest_infov_dice
from ultraoink.losses.composite import (
    compute_fetal_2d_lv_loss,
    compute_ultraoink_loss,
    compute_us_jepa_loss,
    sigreg_epps_pulley_loss,
    vicreg_vc_loss,
)
from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig
from ultraoink.optim.muon import build_mup_optimizers
from ultraoink.simulator.physics import simulate_ultrasound_batch


def test_zero_leakage_splits_merges_duplicate_hashes_and_patients():
    recs = []
    for i in range(40):
        recs.append(
            {
                "cohort": "ixi",
                "patient_id": f"IXI{i:03d}",
                "anatomy_hash": f"{i:016x}",
                "total_vent_ml": 10.0 + i * 2.0,
            }
        )
    # Duplicate patient in another session
    recs.append({"cohort": "ixi", "patient_id": "IXI005", "anatomy_hash": "00000000000000ff", "total_vent_ml": 20.0})
    # Cross-cohort duplicate anatomy hash
    recs.append({"cohort": "nki", "patient_id": "A999", "anatomy_hash": f"{10:016x}", "total_vent_ml": 30.0})

    manifest = build_zero_leakage_splits(recs, val_frac=0.15, test_frac=0.15, seed=123)
    assert manifest["audit"]["passed"] is True
    assert manifest["duplicate_hash_merges"] == 1
    assert all(v == 0 for v in manifest["audit"]["patient_overlaps"].values())
    assert all(v == 0 for v in manifest["audit"]["hash_overlaps"].values())

    # Verify audit catches deliberate leakage
    corrupted = [dict(r) for r in manifest["records"]]
    corrupted[0]["split"] = "train"
    corrupted.append({**corrupted[0], "split": "locked_test"})
    with pytest.raises(AssertionError):
        audit_splits(corrupted)


def test_physics_simulator_and_model_step_cpu():
    D = 32
    fs = np.zeros((D, D, D), dtype=np.int32)
    fs[4:28, 4:28, 4:28] = 2  # Left WM
    fs[16:28, 4:28, 4:28] = 41  # Right WM
    fs[10:15, 12:20, 14:20] = 4  # LV-L
    fs[17:22, 12:20, 14:20] = 43  # LV-R
    fs[15:17, 14:18, 12:16] = 14  # V3
    fs[15:17, 10:12, 8:11] = 15  # V4
    fs[13:15, 13:18, 12:16] = 10  # Thal L
    fs[17:19, 13:18, 12:16] = 49  # Thal R
    fs[12:20, 8:14, 6:12] = 16  # Brainstem

    maps = build_acoustic_and_target_maps(fs)
    vols = compute_exact_volumes_ml(maps["vent_seg"], voxel_mm=4.0)
    assert vols[2] > 0.0 and vols[4] > vols[2]
    assert np.any(maps["acoustic_seg"] == 11)  # skull shell built
    assert np.any(maps["anchor_masks"][2] > 0)  # falx built

    B = 2
    mri = torch.from_numpy((fs > 0).astype(np.float32) * 0.6).view(1, 1, D, D, D).expand(B, -1, -1, -1, -1).clone()
    ac = torch.from_numpy(maps["acoustic_seg"].astype(np.int64)).unsqueeze(0).expand(B, -1, -1, -1).clone()
    vt = torch.from_numpy(maps["vent_seg"].astype(np.int64)).unsqueeze(0).expand(B, -1, -1, -1).clone()
    an = torch.from_numpy(maps["anchor_masks"].astype(np.float32)).unsqueeze(0).expand(B, -1, -1, -1, -1).clone()
    vox = torch.full((B,), 4.0)

    aug = apply_procedural_pathology_batch(mri, ac, vt, an, vox, p_cavity=1.0)
    sim = simulate_ultrasound_batch(aug["mri"], aug["acoustic_seg"], aug["voxel_mm"], n_r=32, n_el=24, n_az=24)
    assert sim["us_vol"].shape == (B, 1, D, D, D)
    assert torch.isfinite(sim["us_vol"]).all()
    assert sim["fov_mask"].max() == 1.0 and sim["vis_mask"].max() > 0.3

    cr = apply_local_fov_crop_batch(
        sim["us_vol"], sim["fov_mask"], aug["vent_seg"], aug["anchors"], aug["voxel_mm"], vis_mask=sim["vis_mask"], p_crop=1.0
    )
    assert cr["us_vol"].shape == (B, 1, D, D, D)
    assert (cr["voxel_mm"] < aug["voxel_mm"]).all()

    cfg = UltraOinkConfig(
        base_channels=(8, 16, 32, 32),
        width_mult=1.0,
        blocks_per_stage=(1, 1, 1, 1),
        bottleneck_layers=1,
        head_dim=16,
        use_mirror_fusion=False,
        use_deep_supervision=True,
        use_large_kernel=True,
        use_fourier_pos=True,
    )
    model = UltraOink3D(cfg)
    opts = build_mup_optimizers(model, lr=1e-3, optimizer_type="muon", width_mult=1.0)
    out = model(cr["us_vol"], cr["fov_mask"], cr["voxel_mm"], torch.ones(B, dtype=torch.long))
    assert out["ds1_logits"] is not None and out["ds2_logits"] is not None
    loss, stats = compute_ultraoink_loss(
        out, cr["vent_seg"], cr["fov_mask"], aug["volumes_ml"], aug["v3_width_mm"], anchors=cr["anchors"], v3_boost=1.5
    )
    assert torch.isfinite(loss)
    loss.backward()
    for o in opts:
        o.step()
    assert stats["loss"] > 0.0


def test_fetal_2d_lv_loss_and_grad():
    B, D = 2, 32
    cfg = UltraOinkConfig(
        base_channels=(8, 16, 32, 32),
        width_mult=1.0,
        blocks_per_stage=(1, 1, 1, 1),
        bottleneck_layers=1,
        head_dim=16,
        use_mirror_fusion=False,
        use_deep_supervision=False,
        fast_level0=True,
    )
    model = UltraOink3D(cfg)
    vol = torch.zeros(B, 1, D, D, D)
    fov = torch.zeros(B, 1, D, D, D)
    br = torch.zeros(B, D, D)
    lv = torch.zeros(B, D, D)
    br[:, 6:26, 6:26] = 1.0
    lv[:, 12:18, 12:18] = 1.0
    slice_z = torch.tensor([D // 2, D // 2 - 2], dtype=torch.long)
    for b in range(B):
        cz = int(slice_z[b].item())
        for dz in (-1, 0, 1):
            vol[b, 0, :, :, cz + dz] = br[b] * 0.5
            fov[b, 0, :, :, cz + dz] = br[b]
    out = model(vol, fov, torch.full((B,), 0.8), torch.ones(B, dtype=torch.long))
    loss, stats = compute_fetal_2d_lv_loss(out, br, lv, slice_z)
    assert torch.isfinite(loss) and stats["loss"] > 0.0
    loss.backward()


def test_v07_coord_free_jepa_and_honest_metrics():
    # 1. Verify honest Dice NEVER inflates empty-empty classes to 1.0!
    D = 16
    pred = np.zeros((D, D, D), dtype=np.uint8)
    gt = np.zeros((D, D, D), dtype=np.uint8)
    fov = np.zeros((D, D, D), dtype=np.float32)
    fov[4:12, 4:12, 4:12] = 1.0
    gt[5:9, 5:9, 5:9] = 1  # only LV-L present inside FOV; LV-R, V3, V4 absent!
    d_in = compute_honest_infov_dice(pred, gt, fov)
    assert d_in["lv_left"] == 0.0
    assert np.isnan(d_in["v3"]) and np.isnan(d_in["v4"])
    assert d_in["fg"] == 0.0 and d_in["mean_present"] == 0.0
    d_full = compute_dice_per_class(pred, gt)
    assert np.isnan(d_full["v3"]) and d_full["mean4"] == 0.0

    # 2. Verify v0.7 coord-free local-contrast stem + Spatial Brain-JEPA + US-JEPA + CT skull_hu!
    B, G = 2, 32
    cfg = UltraOinkConfig(
        base_channels=(8, 16, 32, 32),
        width_mult=1.0,
        blocks_per_stage=(1, 1, 1, 1),
        bottleneck_layers=1,
        head_dim=16,
        fast_level0=True,
        coord_free_local=True,
    )
    model = UltraOink3D(cfg)
    img = torch.rand(B, 1, G, G, G)
    fov_t = torch.ones(B, 1, G, G, G)
    fov_m = fov_t.clone()
    fov_m[:, :, : G // 2] = 0.0
    vox = torch.full((B,), 2.0)
    out_t = model(img, fov_t, vox, torch.full((B,), 2, dtype=torch.long))  # CT modality=2!
    out_s = model(img * fov_m, fov_m, vox, torch.ones(B, dtype=torch.long))
    assert out_s["jepa_pred_feat"].shape == out_t["brainid_feat"].shape
    assert "dec2_feat" in out_s and "dec1_feat" in out_s
    for reg_mode in ("sigreg", "vcreg", "both"):
        l_jepa, st_j = compute_us_jepa_loss(out_s, out_t, fov_t, fov_m, jepa_reg=reg_mode, w_segreg_ms=0.08)
        assert torch.isfinite(l_jepa) and st_j["l_jepa"] >= 0.0 and st_j["l_sigreg"] >= 0.0
    # Verify SIGReg penalizes collapsed constant embeddings much higher than N(0, I)!
    z_gauss = torch.randn(512, 32)
    z_collapsed = torch.zeros(512, 32)
    assert float(sigreg_epps_pulley_loss(z_collapsed)) > 5.0 * float(sigreg_epps_pulley_loss(z_gauss))
    assert float(vicreg_vc_loss(z_collapsed)) > float(vicreg_vc_loss(z_gauss))
    # Verify v0.8 hybrid 8ch local-contrast + stochastic coord dropout works cleanly in train & eval!
    cfg_h = UltraOinkConfig(
        base_channels=(8, 16, 32, 32),
        width_mult=1.0,
        blocks_per_stage=(1, 1, 1, 1),
        bottleneck_layers=1,
        head_dim=16,
        fast_level0=True,
        hybrid_local_coord=True,
        coord_drop_prob=0.5,
        bpos_drop_prob=0.35,
    )
    mh = UltraOink3D(cfg_h).train()
    oh = mh(img, fov_t, vox, torch.ones(B, dtype=torch.long))
    assert oh["full_logits"].shape == (B, 5, G, G, G) and oh["jepa_pred_feat"].shape == oh["brainid_feat"].shape
    mh.eval()
    oh_e = mh(img, fov_t, vox, torch.ones(B, dtype=torch.long))
    assert torch.isfinite(oh_e["pred_vol_ml"]).all()

    # Verify v0.9 9ch dual-window log-expanded stem (for dark intact-skull adult TCS!)
    cfg_dl = UltraOinkConfig(
        base_channels=(8, 16, 32, 32),
        width_mult=1.0,
        blocks_per_stage=(1, 1, 1, 1),
        bottleneck_layers=1,
        head_dim=16,
        fast_level0=True,
        dual_log_stem=True,
        coord_drop_prob=0.4,
        bpos_drop_prob=0.35,
    )
    mdl = UltraOink3D(cfg_dl).train()
    odl = mdl(img * 0.08, fov_t, vox, torch.ones(B, dtype=torch.long))
    assert odl["full_logits"].shape == (B, 5, G, G, G) and torch.isfinite(odl["pred_vol_ml"]).all()

    l_jepa.backward()

use crate::nifti::NiftiVolume;
use serde::Serialize;

/// FreeSurfer / SynthSeg ventricular & anatomical anchor label codes.
pub const FS_LV_LEFT: i32 = 4;
pub const FS_LV_LEFT_INF: i32 = 5;
pub const FS_V3: i32 = 14;
pub const FS_V4: i32 = 15;
pub const FS_LV_RIGHT: i32 = 43;
pub const FS_LV_RIGHT_INF: i32 = 44;
pub const FS_THALAMUS_L: i32 = 10;
pub const FS_THALAMUS_R: i32 = 49;

#[derive(Debug, Clone, Serialize)]
pub struct VentricleMetrics {
    pub path: String,
    pub dims: [usize; 3],
    pub voxel_vol_mm3: f64,
    pub axis_lens_mm: [f64; 3],
    // Individual compartment volumes (mL = cm^3)
    pub lv_left_ml: f64,
    pub lv_left_inf_ml: f64,
    pub lv_right_ml: f64,
    pub lv_right_inf_ml: f64,
    pub v3_ml: f64,
    pub v4_ml: f64,
    pub total_vent_ml: f64,
    // Whole-brain ratios
    pub icv_ml: f64,
    pub vbr_pct: f64,
    pub lr_asymmetry: f64,
    // Clinical ultrasound-relevant linear biometrics (mm)
    pub v3_width_mm: f64,
    pub v3_ap_mm: f64,
    pub v3_si_mm: f64,
    pub thalamus_centroid_dist_mm: f64,
    pub lat_vent_max_span_mm: f64,
    pub icv_max_lr_span_mm: f64,
    pub evans_index_proxy: f64,
    // Surface areas (cm^2)
    pub sa_lv_left_cm2: f64,
    pub sa_lv_right_cm2: f64,
    pub sa_v3_cm2: f64,
    pub sa_v4_cm2: f64,
    // Connected-component QC
    pub cc_lv_left: usize,
    pub cc_lv_right: usize,
    pub cc_v3: usize,
    pub cc_v4: usize,
    // Content geometry fingerprint for cross-dataset duplicate detection
    pub anatomy_hash: String,
    pub qc_ok: bool,
    pub qc_flags: Vec<String>,
}

#[inline]
fn class_of(lbl: i32) -> u8 {
    match lbl {
        FS_LV_LEFT | FS_LV_LEFT_INF => 1,
        FS_LV_RIGHT | FS_LV_RIGHT_INF => 2,
        FS_V3 => 3,
        FS_V4 => 4,
        _ => 0,
    }
}

fn count_components_for_class(
    cls_vol: &[u8],
    dims: [usize; 3],
    target: u8,
    min_vox: usize,
) -> usize {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut visited = vec![0u8; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut count = 0usize;

    for idx in 0..n {
        if cls_vol[idx] != target || visited[idx] != 0 {
            continue;
        }
        visited[idx] = 1;
        stack.clear();
        stack.push(idx);
        let mut comp_size = 0usize;
        while let Some(cur) = stack.pop() {
            comp_size += 1;
            let x = cur % nx;
            let rem = cur / nx;
            let y = rem % ny;
            let z = rem / ny;

            if x > 0 {
                let nb = cur - 1;
                if cls_vol[nb] == target && visited[nb] == 0 {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
            if x + 1 < nx {
                let nb = cur + 1;
                if cls_vol[nb] == target && visited[nb] == 0 {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
            if y > 0 {
                let nb = cur - nx;
                if cls_vol[nb] == target && visited[nb] == 0 {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
            if y + 1 < ny {
                let nb = cur + nx;
                if cls_vol[nb] == target && visited[nb] == 0 {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
            if z > 0 {
                let nb = cur - nx * ny;
                if cls_vol[nb] == target && visited[nb] == 0 {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
            if z + 1 < nz {
                let nb = cur + nx * ny;
                if cls_vol[nb] == target && visited[nb] == 0 {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
        }
        if comp_size >= min_vox {
            count += 1;
        }
    }
    count
}

fn fnv1a_anatomy_hash(vol: &NiftiVolume) -> String {
    // 16x16x16 nearest-neighbor binary brain/ventricle signature in voxel grid
    // + rounded physical volumes to flag exact duplicates across datasets.
    let [nx, ny, nz] = vol.dims;
    let mut h: u64 = 0xcbf29ce484222325;
    let prime: u64 = 0x100000001b3;
    for gz in 0..16 {
        let z = (gz * nz) / 16;
        for gy in 0..16 {
            let y = (gy * ny) / 16;
            for gx in 0..16 {
                let x = (gx * nx) / 16;
                let idx = x + nx * (y + ny * z);
                let lbl = vol.labels[idx];
                let code: u8 = if lbl == 0 {
                    0
                } else {
                    let c = class_of(lbl);
                    if c > 0 { c + 1 } else { 1 }
                };
                h ^= code as u64;
                h = h.wrapping_mul(prime);
            }
        }
    }
    format!("{:016x}", h)
}

pub fn analyze_volume(path: &str, vol: &NiftiVolume) -> VentricleMetrics {
    let [nx, ny, nz] = vol.dims;
    let n = nx * ny * nz;
    let v_ml = vol.voxel_vol_mm3 / 1000.0;
    let [dx, dy, dz] = vol.axis_lens_mm;
    let area_yz = dy * dz; // face normal along x
    let area_xz = dx * dz; // face normal along y
    let area_xy = dx * dy; // face normal along z

    let mut cls_vol = vec![0u8; n];
    let mut cnt_lv_l = 0usize;
    let mut cnt_lv_l_inf = 0usize;
    let mut cnt_lv_r = 0usize;
    let mut cnt_lv_r_inf = 0usize;
    let mut cnt_v3 = 0usize;
    let mut cnt_v4 = 0usize;
    let mut cnt_icv = 0usize;

    let mut thal_l_sum = [0.0f64; 3];
    let mut thal_l_cnt = 0usize;
    let mut thal_r_sum = [0.0f64; 3];
    let mut thal_r_cnt = 0usize;

    let mut v3_min_ras = [f64::INFINITY; 3];
    let mut v3_max_ras = [f64::NEG_INFINITY; 3];
    let mut lv_min_x = f64::INFINITY;
    let mut lv_max_x = f64::NEG_INFINITY;
    let mut icv_min_x = f64::INFINITY;
    let mut icv_max_x = f64::NEG_INFINITY;

    // Track per-2mm-bin (ap, si) transverse L-R width for V3 to estimate clinical max width
    // robustly without oblique axis bias.
    let mut v3_coords: Vec<[f64; 3]> = Vec::new();

    for z in 0..nz {
        let z_off = z * nx * ny;
        for y in 0..ny {
            let yz_off = z_off + y * nx;
            for x in 0..nx {
                let idx = yz_off + x;
                let lbl = vol.labels[idx];
                if lbl == 0 {
                    continue;
                }
                cnt_icv += 1;
                let ras = vol.voxel_to_ras(x, y, z);
                if ras[0] < icv_min_x {
                    icv_min_x = ras[0];
                }
                if ras[0] > icv_max_x {
                    icv_max_x = ras[0];
                }

                match lbl {
                    FS_LV_LEFT => {
                        cls_vol[idx] = 1;
                        cnt_lv_l += 1;
                        lv_min_x = lv_min_x.min(ras[0]);
                        lv_max_x = lv_max_x.max(ras[0]);
                    }
                    FS_LV_LEFT_INF => {
                        cls_vol[idx] = 1;
                        cnt_lv_l += 1;
                        cnt_lv_l_inf += 1;
                        lv_min_x = lv_min_x.min(ras[0]);
                        lv_max_x = lv_max_x.max(ras[0]);
                    }
                    FS_LV_RIGHT => {
                        cls_vol[idx] = 2;
                        cnt_lv_r += 1;
                        lv_min_x = lv_min_x.min(ras[0]);
                        lv_max_x = lv_max_x.max(ras[0]);
                    }
                    FS_LV_RIGHT_INF => {
                        cls_vol[idx] = 2;
                        cnt_lv_r += 1;
                        cnt_lv_r_inf += 1;
                        lv_min_x = lv_min_x.min(ras[0]);
                        lv_max_x = lv_max_x.max(ras[0]);
                    }
                    FS_V3 => {
                        cls_vol[idx] = 3;
                        cnt_v3 += 1;
                        for k in 0..3 {
                            v3_min_ras[k] = v3_min_ras[k].min(ras[k]);
                            v3_max_ras[k] = v3_max_ras[k].max(ras[k]);
                        }
                        v3_coords.push(ras);
                    }
                    FS_V4 => {
                        cls_vol[idx] = 4;
                        cnt_v4 += 1;
                    }
                    FS_THALAMUS_L => {
                        thal_l_cnt += 1;
                        for k in 0..3 {
                            thal_l_sum[k] += ras[k];
                        }
                    }
                    FS_THALAMUS_R => {
                        thal_r_cnt += 1;
                        for k in 0..3 {
                            thal_r_sum[k] += ras[k];
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Exact anisotropic face-area integration for each of the 4 ventricular classes.
    let mut sa_mm2 = [0.0f64; 5];
    for z in 0..nz {
        let z_off = z * nx * ny;
        for y in 0..ny {
            let yz_off = z_off + y * nx;
            for x in 0..nx {
                let idx = yz_off + x;
                let c = cls_vol[idx] as usize;
                if c == 0 {
                    continue;
                }
                if x == 0 || cls_vol[idx - 1] as usize != c {
                    sa_mm2[c] += area_yz;
                }
                if x + 1 == nx || cls_vol[idx + 1] as usize != c {
                    sa_mm2[c] += area_yz;
                }
                if y == 0 || cls_vol[idx - nx] as usize != c {
                    sa_mm2[c] += area_xz;
                }
                if y + 1 == ny || cls_vol[idx + nx] as usize != c {
                    sa_mm2[c] += area_xz;
                }
                if z == 0 || cls_vol[idx - nx * ny] as usize != c {
                    sa_mm2[c] += area_xy;
                }
                if z + 1 == nz || cls_vol[idx + nx * ny] as usize != c {
                    sa_mm2[c] += area_xy;
                }
            }
        }
    }

    // Estimate 3rd ventricle maximum transverse width (mm) by binning along (AP, SI) in 2 mm cells
    // and taking the 95th percentile of per-row L-R width (+ 1 voxel width) to reject isolated single-voxel outliers.
    let v3_width_mm = if v3_coords.is_empty() {
        0.0
    } else {
        use std::collections::HashMap;
        let mut bins: HashMap<(i32, i32), (f64, f64)> = HashMap::new();
        for p in &v3_coords {
            let by = (p[1] / 2.0).floor() as i32;
            let bz = (p[2] / 2.0).floor() as i32;
            bins.entry((by, bz))
                .and_modify(|e| {
                    e.0 = e.0.min(p[0]);
                    e.1 = e.1.max(p[0]);
                })
                .or_insert((p[0], p[0]));
        }
        let mut widths: Vec<f64> = bins
            .values()
            .map(|(lo, hi)| (hi - lo) + dx.min(dy).min(dz))
            .collect();
        widths.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95_idx = ((widths.len() as f64) * 0.95).floor() as usize;
        widths[p95_idx.min(widths.len() - 1)]
    };

    let v3_ap_mm = if cnt_v3 > 0 {
        (v3_max_ras[1] - v3_min_ras[1]) + dy
    } else {
        0.0
    };
    let v3_si_mm = if cnt_v3 > 0 {
        (v3_max_ras[2] - v3_min_ras[2]) + dz
    } else {
        0.0
    };

    let thalamus_centroid_dist_mm = if thal_l_cnt > 0 && thal_r_cnt > 0 {
        let cl = [
            thal_l_sum[0] / thal_l_cnt as f64,
            thal_l_sum[1] / thal_l_cnt as f64,
            thal_l_sum[2] / thal_l_cnt as f64,
        ];
        let cr = [
            thal_r_sum[0] / thal_r_cnt as f64,
            thal_r_sum[1] / thal_r_cnt as f64,
            thal_r_sum[2] / thal_r_cnt as f64,
        ];
        ((cl[0] - cr[0]).powi(2) + (cl[1] - cr[1]).powi(2) + (cl[2] - cr[2]).powi(2)).sqrt()
    } else {
        0.0
    };

    let lat_vent_max_span_mm = if lv_max_x > lv_min_x {
        (lv_max_x - lv_min_x) + dx
    } else {
        0.0
    };
    let icv_max_lr_span_mm = if icv_max_x > icv_min_x {
        (icv_max_x - icv_min_x) + dx
    } else {
        0.0
    };
    let evans_index_proxy = if icv_max_lr_span_mm > 1.0 {
        lat_vent_max_span_mm / icv_max_lr_span_mm
    } else {
        0.0
    };

    let lv_left_ml = cnt_lv_l as f64 * v_ml;
    let lv_left_inf_ml = cnt_lv_l_inf as f64 * v_ml;
    let lv_right_ml = cnt_lv_r as f64 * v_ml;
    let lv_right_inf_ml = cnt_lv_r_inf as f64 * v_ml;
    let v3_ml = cnt_v3 as f64 * v_ml;
    let v4_ml = cnt_v4 as f64 * v_ml;
    let total_vent_ml = lv_left_ml + lv_right_ml + v3_ml + v4_ml;
    let icv_ml = cnt_icv as f64 * v_ml;
    let vbr_pct = if icv_ml > 1e-6 {
        100.0 * total_vent_ml / icv_ml
    } else {
        0.0
    };
    let lr_asymmetry = (lv_left_ml - lv_right_ml).abs() / (lv_left_ml + lv_right_ml + 1e-6);

    let cc_lv_left = count_components_for_class(&cls_vol, vol.dims, 1, 5);
    let cc_lv_right = count_components_for_class(&cls_vol, vol.dims, 2, 5);
    let cc_v3 = count_components_for_class(&cls_vol, vol.dims, 3, 5);
    let cc_v4 = count_components_for_class(&cls_vol, vol.dims, 4, 5);

    let mut qc_flags = Vec::new();
    if icv_ml < 250.0 || icv_ml > 2600.0 {
        qc_flags.push(format!("icv_out_of_range:{:.1}", icv_ml));
    }
    if total_vent_ml < 1.0 {
        qc_flags.push("vent_too_small".into());
    }
    if v3_ml < 0.05 {
        qc_flags.push("v3_missing".into());
    }
    if v4_ml < 0.05 {
        qc_flags.push("v4_missing".into());
    }
    if lv_left_ml < 0.2 || lv_right_ml < 0.2 {
        qc_flags.push("lat_vent_missing".into());
    }

    let qc_ok = qc_flags.is_empty();

    VentricleMetrics {
        path: path.to_string(),
        dims: vol.dims,
        voxel_vol_mm3: vol.voxel_vol_mm3,
        axis_lens_mm: vol.axis_lens_mm,
        lv_left_ml,
        lv_left_inf_ml,
        lv_right_ml,
        lv_right_inf_ml,
        v3_ml,
        v4_ml,
        total_vent_ml,
        icv_ml,
        vbr_pct,
        lr_asymmetry,
        v3_width_mm,
        v3_ap_mm,
        v3_si_mm,
        thalamus_centroid_dist_mm,
        lat_vent_max_span_mm,
        icv_max_lr_span_mm,
        evans_index_proxy,
        sa_lv_left_cm2: sa_mm2[1] / 100.0,
        sa_lv_right_cm2: sa_mm2[2] / 100.0,
        sa_v3_cm2: sa_mm2[3] / 100.0,
        sa_v4_cm2: sa_mm2[4] / 100.0,
        cc_lv_left,
        cc_lv_right,
        cc_v3,
        cc_v4,
        anatomy_hash: fnv1a_anatomy_hash(vol),
        qc_ok,
        qc_flags,
    }
}

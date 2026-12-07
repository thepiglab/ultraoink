//! Pure-Rust WebAssembly client-side preprocessing, morphometry, and visualization for UltraOink3D.
//!
//! Designed to pair cleanly with browser `onnxruntime-web` (WebGPU/WASM) or `burn-wgpu`:
//!   1. Parses NIfTI-1 (`.nii` / `.nii.gz`) and NRRD (`.nrrd`, raw/gzip) volumes entirely client-side.
//!   2. Canonicalizes 3D volumes or pixel-calibrated 2D fetal planes into `[D, D, D]` normalized
//!      `Float32` buffers + binary `fov_mask` + physical `voxel_mm`.
//!   3. Post-processes `UltraOink3D` logits & heteroscedastic log-volume outputs into argmax 3D masks,
//!      calibrated 90% confidence intervals (`LV-L`, `LV-R`, `V3`, `V4`, `Total`), 3rd-ventricle
//!      transverse width (mm), and RGBA slice overlays for HTML5 `<canvas>`.

use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::io::Read;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

/// Canonicalized 3D volume ready to feed straight into UltraOink3D ONNX / Burn inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalVolume {
    pub grid_size: usize,
    pub voxel_mm: f32,
    pub modality_id: i64,
    pub img: Vec<f32>,
    pub fov_mask: Vec<f32>,
}

/// Per-structure volume estimate with calibrated 90% uncertainty interval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VentricleEstimate {
    pub name: String,
    pub pred_ml: f32,
    pub ci90_low_ml: f32,
    pub ci90_high_ml: f32,
    pub seg_ml: f32,
    pub voxel_count: usize,
}

/// Complete client-side morphometry summary returned to the Hugging Face Space UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphometryReport {
    pub grid_size: usize,
    pub voxel_mm: f32,
    pub structures: Vec<VentricleEstimate>,
    pub v3_width_model_mm: f32,
    pub v3_width_mask_mm: f32,
    pub mask: Vec<u8>,
}

fn maybe_gunzip(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut dec = GzDecoder::new(bytes);
        let mut out = Vec::new();
        dec.read_to_end(&mut out)
            .map_err(|e| format!("gzip decompress failed: {e}"))?;
        Ok(out)
    } else {
        Ok(bytes.to_vec())
    }
}

fn percentile_sorted(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * ((sorted.len() - 1) as f32)).clamp(0.0, (sorted.len() - 1) as f32);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let t = idx - (lo as f32);
    sorted[lo] * (1.0 - t) + sorted[hi] * t
}

/// Trilinearly resample an input `[nx, ny, nz]` volume (with spacing `pixdim` mm) centered in
/// an isotropic cubic `[D, D, D]` box with `pad_mm` margin, applying `[p1, p99.5]` normalization.
pub fn canonicalize_3d_array(
    vol: &[f32],
    dims: [usize; 3],
    pixdim: [f32; 3],
    grid_size: usize,
    modality_id: i64,
    pad_mm: f32,
) -> Result<CanonicalVolume, String> {
    let [nx, ny, nz] = dims;
    if vol.len() != nx * ny * nz || nx == 0 || ny == 0 || nz == 0 {
        return Err("volume length does not match dims".into());
    }

    // Foreground bounding box (> 0) for clean probe-FOV / brain-centered framing
    let mut min_i = [nx, ny, nz];
    let mut max_i = [0usize; 3];
    let mut any_fg = false;
    for x in 0..nx {
        for y in 0..ny {
            let base = (x * ny + y) * nz;
            for z in 0..nz {
                if vol[base + z] > 1e-6 {
                    any_fg = true;
                    if x < min_i[0] { min_i[0] = x; }
                    if y < min_i[1] { min_i[1] = y; }
                    if z < min_i[2] { min_i[2] = z; }
                    if x > max_i[0] { max_i[0] = x; }
                    if y > max_i[1] { max_i[1] = y; }
                    if z > max_i[2] { max_i[2] = z; }
                }
            }
        }
    }
    if !any_fg {
        min_i = [0, 0, 0];
        max_i = [nx - 1, ny - 1, nz - 1];
    }

    let span_x = ((max_i[0] - min_i[0] + 1) as f32) * pixdim[0];
    let span_y = ((max_i[1] - min_i[1] + 1) as f32) * pixdim[1];
    let span_z = ((max_i[2] - min_i[2] + 1) as f32) * pixdim[2];
    let box_mm = span_x.max(span_y).max(span_z) + 2.0 * pad_mm;
    let voxel_mm = (box_mm / (grid_size as f32)).max(0.25);

    let ctr = [
        0.5 * ((min_i[0] + max_i[0]) as f32),
        0.5 * ((min_i[1] + max_i[1]) as f32),
        0.5 * ((min_i[2] + max_i[2]) as f32),
    ];

    let total = grid_size * grid_size * grid_size;
    let mut out = vec![0.0f32; total];
    let mut fov = vec![0.0f32; total];
    let half = 0.5 * ((grid_size - 1) as f32);

    let sample_trilinear = |fx: f32, fy: f32, fz: f32| -> (f32, bool) {
        if fx < 0.0 || fy < 0.0 || fz < 0.0 || fx > (nx - 1) as f32 || fy > (ny - 1) as f32 || fz > (nz - 1) as f32 {
            return (0.0, false);
        }
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);
        let tz = fz - (z0 as f32);

        let at = |x: usize, y: usize, z: usize| vol[(x * ny + y) * nz + z];
        let c000 = at(x0, y0, z0);
        let c001 = at(x0, y0, z1);
        let c010 = at(x0, y1, z0);
        let c011 = at(x0, y1, z1);
        let c100 = at(x1, y0, z0);
        let c101 = at(x1, y0, z1);
        let c110 = at(x1, y1, z0);
        let c111 = at(x1, y1, z1);

        let c00 = c000 * (1.0 - tz) + c001 * tz;
        let c01 = c010 * (1.0 - tz) + c011 * tz;
        let c10 = c100 * (1.0 - tz) + c101 * tz;
        let c11 = c110 * (1.0 - tz) + c111 * tz;
        let c0 = c00 * (1.0 - ty) + c01 * ty;
        let c1 = c10 * (1.0 - ty) + c11 * ty;
        let val = c0 * (1.0 - tx) + c1 * tx;
        (val, val > 1e-6)
    };

    let mut fg_vals = Vec::with_capacity(total / 3);
    for d in 0..grid_size {
        let fx = ctr[0] + ((d as f32) - half) * (voxel_mm / pixdim[0]);
        for h in 0..grid_size {
            let fy = ctr[1] + ((h as f32) - half) * (voxel_mm / pixdim[1]);
            let row = (d * grid_size + h) * grid_size;
            for w in 0..grid_size {
                let fz = ctr[2] + ((w as f32) - half) * (voxel_mm / pixdim[2]);
                let (v, in_fg) = sample_trilinear(fx, fy, fz);
                if in_fg {
                    out[row + w] = v;
                    fov[row + w] = 1.0;
                    fg_vals.push(v);
                }
            }
        }
    }

    if !fg_vals.is_empty() {
        fg_vals.sort_by(|a, b| a.total_cmp(b));
        let p1 = percentile_sorted(&fg_vals, 1.0);
        let p99 = percentile_sorted(&fg_vals, 99.5);
        let denom = (p99 - p1).max(1e-5);
        for i in 0..total {
            if fov[i] > 0.5 {
                out[i] = ((out[i] - p1) / denom).clamp(0.0, 1.0);
            } else {
                out[i] = 0.0;
            }
        }
    }
    if modality_id == 0 {
        // MRI uses full-box FOV mask = 1.0
        fov.fill(1.0);
    }

    Ok(CanonicalVolume {
        grid_size,
        voxel_mm,
        modality_id,
        img: out,
        fov_mask: fov,
    })
}

/// Pure-Rust NIfTI-1 (`.nii` / `.nii.gz`) parser + canonicalizer for browser uploads.
pub fn parse_nifti_bytes(bytes: &[u8], grid_size: usize, modality_id: i64) -> Result<CanonicalVolume, String> {
    let raw = maybe_gunzip(bytes)?;
    if raw.len() < 348 {
        return Err("file too short for NIfTI-1 header".into());
    }
    let sizeof_hdr = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    if sizeof_hdr != 348 {
        return Err(format!("unsupported NIfTI-1 sizeof_hdr={sizeof_hdr} (big-endian or NIfTI-2 not supported)"));
    }
    let nx = i16::from_le_bytes(raw[42..44].try_into().unwrap()).max(1) as usize;
    let ny = i16::from_le_bytes(raw[44..46].try_into().unwrap()).max(1) as usize;
    let nz = i16::from_le_bytes(raw[46..48].try_into().unwrap()).max(1) as usize;
    let datatype = i16::from_le_bytes(raw[70..72].try_into().unwrap());
    let px = f32::from_le_bytes(raw[80..84].try_into().unwrap()).abs().max(0.05);
    let py = f32::from_le_bytes(raw[84..88].try_into().unwrap()).abs().max(0.05);
    let pz = f32::from_le_bytes(raw[88..92].try_into().unwrap()).abs().max(0.05);
    let vox_offset = f32::from_le_bytes(raw[108..112].try_into().unwrap()).max(348.0) as usize;
    let scl_slope = f32::from_le_bytes(raw[112..116].try_into().unwrap());
    let scl_inter = f32::from_le_bytes(raw[116..120].try_into().unwrap());
    let slope = if scl_slope == 0.0 || !scl_slope.is_finite() { 1.0 } else { scl_slope };
    let inter = if !scl_inter.is_finite() { 0.0 } else { scl_inter };

    let n = nx * ny * nz;
    if vox_offset >= raw.len() {
        return Err("invalid NIfTI vox_offset".into());
    }
    let data = &raw[vox_offset..];
    // NIfTI stores x fastest (Fortran order); convert cleanly to C-order [x, y, z]
    let mut vol = vec![0.0f32; n];
    let read_val = |idx: usize| -> Result<f32, String> {
        let v = match datatype {
            2 => *data.get(idx).ok_or("EOF u8")? as f32,
            4 => {
                let o = idx * 2;
                i16::from_le_bytes(data[o..o + 2].try_into().map_err(|_| "EOF i16")?) as f32
            }
            8 => {
                let o = idx * 4;
                i32::from_le_bytes(data[o..o + 4].try_into().map_err(|_| "EOF i32")?) as f32
            }
            16 => {
                let o = idx * 4;
                f32::from_le_bytes(data[o..o + 4].try_into().map_err(|_| "EOF f32")?)
            }
            64 => {
                let o = idx * 8;
                f64::from_le_bytes(data[o..o + 8].try_into().map_err(|_| "EOF f64")?) as f32
            }
            512 => {
                let o = idx * 2;
                u16::from_le_bytes(data[o..o + 2].try_into().map_err(|_| "EOF u16")?) as f32
            }
            _ => return Err(format!("unsupported NIfTI datatype={datatype}")),
        };
        Ok(if v.is_finite() { v * slope + inter } else { 0.0 })
    };

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let f_idx = x + nx * (y + ny * z);
                let c_idx = (x * ny + y) * nz + z;
                vol[c_idx] = read_val(f_idx)?;
            }
        }
    }
    canonicalize_3d_array(&vol, [nx, ny, nz], [px, py, pz], grid_size, modality_id, 6.0)
}

/// Pure-Rust NRRD (`.nrrd`, raw/gzip) 3D ultrasound parser + canonicalizer (supports neonatal 3D US!).
pub fn parse_nrrd_bytes(bytes: &[u8], grid_size: usize) -> Result<CanonicalVolume, String> {
    // Split ASCII header from binary payload at blank line (\n\n or \r\n\r\n)
    let split_pos = bytes
        .windows(2)
        .position(|w| w == b"\n\n")
        .map(|p| (p, p + 2))
        .or_else(|| bytes.windows(4).position(|w| w == b"\r\n\r\n").map(|p| (p, p + 4)))
        .ok_or("NRRD header/data separator not found")?;

    let hdr = std::str::from_utf8(&bytes[..split_pos.0]).map_err(|_| "invalid UTF-8 NRRD header")?;
    let payload_raw = &bytes[split_pos.1..];

    let mut dtype = String::new();
    let mut encoding = String::from("raw");
    let mut endian_big = false;
    let mut dims = [0usize; 3];
    let mut pixdim = [1.0f32; 3];

    for line in hdr.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with("NRRD") {
            continue;
        }
        if let Some((k, v)) = l.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "type" => dtype = val.to_ascii_lowercase(),
                "encoding" => encoding = val.to_ascii_lowercase(),
                "endian" => endian_big = val.eq_ignore_ascii_case("big"),
                "sizes" => {
                    let parts: Vec<usize> = val.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                    if parts.len() >= 3 {
                        dims = [parts[0], parts[1], parts[2]];
                    }
                }
                "spacings" => {
                    let parts: Vec<f32> = val.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                    if parts.len() >= 3 {
                        pixdim = [parts[0].abs().max(0.05), parts[1].abs().max(0.05), parts[2].abs().max(0.05)];
                    }
                }
                "space directions" => {
                    let mut sp = Vec::new();
                    for tok in val.split(')') {
                        if let Some(inner) = tok.split('(').nth(1) {
                            let comps: Vec<f32> = inner.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                            if comps.len() == 3 {
                                let norm = (comps[0] * comps[0] + comps[1] * comps[1] + comps[2] * comps[2]).sqrt();
                                sp.push(norm.max(0.05));
                            }
                        }
                    }
                    if sp.len() >= 3 {
                        pixdim = [sp[0], sp[1], sp[2]];
                    }
                }
                _ => {}
            }
        }
    }

    let [nx, ny, nz] = dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return Err("NRRD missing 3D sizes".into());
    }
    let data = if encoding == "gzip" || encoding == "gz" {
        maybe_gunzip(payload_raw)?
    } else if encoding == "raw" {
        payload_raw.to_vec()
    } else {
        return Err(format!("unsupported NRRD encoding={encoding}"));
    };

    let n = nx * ny * nz;
    let mut vol = vec![0.0f32; n];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let f_idx = x + nx * (y + ny * z);
                let c_idx = (x * ny + y) * nz + z;
                let v = match dtype.as_str() {
                    "unsigned char" | "uint8" | "uchar" => *data.get(f_idx).ok_or("EOF u8")? as f32,
                    "short" | "int16" | "signed short" => {
                        let b: [u8; 2] = data[f_idx * 2..f_idx * 2 + 2].try_into().map_err(|_| "EOF i16")?;
                        (if endian_big { i16::from_be_bytes(b) } else { i16::from_le_bytes(b) }) as f32
                    }
                    "unsigned short" | "uint16" | "ushort" => {
                        let b: [u8; 2] = data[f_idx * 2..f_idx * 2 + 2].try_into().map_err(|_| "EOF u16")?;
                        (if endian_big { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }) as f32
                    }
                    "float" => {
                        let b: [u8; 4] = data[f_idx * 4..f_idx * 4 + 4].try_into().map_err(|_| "EOF f32")?;
                        if endian_big { f32::from_be_bytes(b) } else { f32::from_le_bytes(b) }
                    }
                    "double" => {
                        let b: [u8; 8] = data[f_idx * 8..f_idx * 8 + 8].try_into().map_err(|_| "EOF f64")?;
                        (if endian_big { f64::from_be_bytes(b) } else { f64::from_le_bytes(b) }) as f32
                    }
                    _ => return Err(format!("unsupported NRRD type={dtype}")),
                };
                vol[c_idx] = if v.is_finite() { v } else { 0.0 };
            }
        }
    }
    canonicalize_3d_array(&vol, dims, pixdim, grid_size, 1, 6.0)
}

/// Embed a pixel-calibrated 2D fetal trans-ventricular plane into a 3-voxel central axial slab `[D, D, D]`.
pub fn embed_fetal_2d_plane(
    gray: &[f32],
    brain_mask: &[u8],
    height: usize,
    width: usize,
    pixel_mm: f32,
    grid_size: usize,
) -> Result<CanonicalVolume, String> {
    if gray.len() != height * width || brain_mask.len() != height * width {
        return Err("2D gray/brain_mask dimensions mismatch".into());
    }
    let mut y_min = height;
    let mut y_max = 0usize;
    let mut x_min = width;
    let mut x_max = 0usize;
    for y in 0..height {
        for x in 0..width {
            if brain_mask[y * width + x] > 0 {
                if y < y_min { y_min = y; }
                if y > y_max { y_max = y; }
                if x < x_min { x_min = x; }
                if x > x_max { x_max = x; }
            }
        }
    }
    if y_min > y_max {
        y_min = 0; y_max = height - 1; x_min = 0; x_max = width - 1;
    }
    let span_mm = (((y_max - y_min + 1) as f32) * pixel_mm).max(((x_max - x_min + 1) as f32) * pixel_mm) + 12.0;
    let voxel_mm = (span_mm / (grid_size as f32)).max(0.2);
    let cy = 0.5 * ((y_min + y_max) as f32);
    let cx = 0.5 * ((x_min + x_max) as f32);
    let half_px = 0.5 * span_mm / pixel_mm.max(1e-4);

    let mut plane = vec![0.0f32; grid_size * grid_size];
    let mut br2d = vec![0.0f32; grid_size * grid_size];
    let mut fg_vals = Vec::new();
    for i in 0..grid_size {
        let sy = cy - half_px + (2.0 * half_px) * (i as f32) / ((grid_size - 1) as f32);
        for j in 0..grid_size {
            let sx = cx - half_px + (2.0 * half_px) * (j as f32) / ((grid_size - 1) as f32);
            let ry = sy.round() as isize;
            let rx = sx.round() as isize;
            if ry >= 0 && rx >= 0 && (ry as usize) < height && (rx as usize) < width {
                let b = brain_mask[(ry as usize) * width + (rx as usize)] > 0;
                if b {
                    let v = gray[(ry as usize) * width + (rx as usize)];
                    plane[i * grid_size + j] = v;
                    br2d[i * grid_size + j] = 1.0;
                    fg_vals.push(v);
                }
            }
        }
    }
    if !fg_vals.is_empty() {
        fg_vals.sort_by(|a, b| a.total_cmp(b));
        let p1 = percentile_sorted(&fg_vals, 1.0);
        let p99 = percentile_sorted(&fg_vals, 99.5);
        let denom = (p99 - p1).max(1e-5);
        for idx in 0..plane.len() {
            if br2d[idx] > 0.5 {
                plane[idx] = ((plane[idx] - p1) / denom).clamp(0.0, 1.0);
            }
        }
    }

    let total = grid_size * grid_size * grid_size;
    let mut vol = vec![0.0f32; total];
    let mut fov = vec![0.0f32; total];
    let mid_z = grid_size / 2;
    for i in 0..grid_size {
        for j in 0..grid_size {
            let p_val = plane[i * grid_size + j];
            let f_val = br2d[i * grid_size + j];
            for dz in [-1isize, 0, 1] {
                let z = (mid_z as isize + dz) as usize;
                let off = (i * grid_size + j) * grid_size + z;
                vol[off] = p_val;
                fov[off] = f_val;
            }
        }
    }
    Ok(CanonicalVolume {
        grid_size,
        voxel_mm,
        modality_id: 1,
        img: vol,
        fov_mask: fov,
    })
}

/// Convert UltraOink3D model outputs into calibrated 90% CI morphometry & 3D argmax mask.
pub fn analyze_prediction(
    full_logits: &[f32],
    pred_vol_ml: &[f32],
    log_vol_logvar: &[f32],
    v3_width_model_mm: f32,
    voxel_mm: f32,
    grid_size: usize,
) -> Result<MorphometryReport, String> {
    let n = grid_size * grid_size * grid_size;
    if full_logits.len() != 5 * n || pred_vol_ml.len() < 5 || log_vol_logvar.len() < 5 {
        return Err("invalid logits or volume vector length".into());
    }
    let mut mask = vec![0u8; n];
    let mut counts = [0usize; 5];
    for idx in 0..n {
        let mut best_c = 0u8;
        let mut best_v = full_logits[idx];
        for c in 1..5usize {
            let v = full_logits[c * n + idx];
            if v > best_v {
                best_v = v;
                best_c = c as u8;
            }
        }
        mask[idx] = best_c;
        counts[best_c as usize] += 1;
    }

    let scale_ml = (voxel_mm * voxel_mm * voxel_mm) / 1000.0;
    let names = ["LV-Left", "LV-Right", "3rd Ventricle (V3)", "4th Ventricle (V4)", "Total Ventricles"];
    let mut structures = Vec::with_capacity(5);
    let total_vox: usize = counts[1..5].iter().sum();

    for i in 0..5 {
        let pm = pred_vol_ml[i].max(0.0);
        let log_m = (pm + 0.1).ln();
        let sigma = (0.5 * log_vol_logvar[i]).exp();
        let lo = ((log_m - 1.645 * sigma).exp() - 0.1).max(0.0);
        let hi = ((log_m + 1.645 * sigma).exp() - 0.1).max(pm);
        let vc = if i < 4 { counts[i + 1] } else { total_vox };
        structures.push(VentricleEstimate {
            name: names[i].to_string(),
            pred_ml: pm,
            ci90_low_ml: lo,
            ci90_high_ml: hi,
            seg_ml: (vc as f32) * scale_ml,
            voxel_count: vc,
        });
    }

    // 95th-percentile 3rd-ventricle L-R transverse width (mm) along axis 0
    let mut spans = Vec::new();
    for h in 0..grid_size {
        for w in 0..grid_size {
            let mut lo = grid_size;
            let mut hi = 0usize;
            let mut found = false;
            for d in 0..grid_size {
                if mask[(d * grid_size + h) * grid_size + w] == 3 {
                    if !found { lo = d; found = true; }
                    hi = d;
                }
            }
            if found {
                spans.push(((hi - lo + 1) as f32) * voxel_mm);
            }
        }
    }
    spans.sort_by(|a, b| a.total_cmp(b));
    let v3_width_mask_mm = if spans.is_empty() { 0.0 } else { percentile_sorted(&spans, 95.0) };

    Ok(MorphometryReport {
        grid_size,
        voxel_mm,
        structures,
        v3_width_model_mm,
        v3_width_mask_mm,
        mask,
    })
}

/// Render an RGBA `[D * D * 4]` slice overlay (`axis`: 0=Sagittal, 1=Coronal, 2=Axial) for `<canvas>`.
pub fn render_slice_rgba(
    img: &[f32],
    mask: &[u8],
    grid_size: usize,
    axis: usize,
    slice_idx: usize,
    alpha: f32,
) -> Vec<u8> {
    let d = grid_size;
    let s = slice_idx.min(d.saturating_sub(1));
    let a = alpha.clamp(0.0, 1.0);
    let mut rgba = vec![0u8; d * d * 4];
    // High-contrast neuro colors: LV-L cyan, LV-R blue, V3 gold, V4 magenta
    let palette: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [34.0, 211.0, 238.0],  // LV-L
        [96.0, 165.0, 250.0],  // LV-R
        [250.0, 204.0, 21.0],  // V3 (highlighted!)
        [232.0, 121.0, 249.0], // V4
    ];

    for r in 0..d {
        for c in 0..d {
            let idx3 = match axis {
                0 => (s * d + r) * d + c,
                1 => (r * d + s) * d + c,
                _ => (r * d + c) * d + s,
            };
            let g = (img[idx3].clamp(0.0, 1.0) * 255.0).round();
            let cls = (mask[idx3] as usize).min(4);
            let out_o = (r * d + c) * 4;
            if cls == 0 {
                let u = g as u8;
                rgba[out_o] = u;
                rgba[out_o + 1] = u;
                rgba[out_o + 2] = u;
                rgba[out_o + 3] = 255;
            } else {
                let col = palette[cls];
                rgba[out_o] = ((1.0 - a) * g + a * col[0]).clamp(0.0, 255.0) as u8;
                rgba[out_o + 1] = ((1.0 - a) * g + a * col[1]).clamp(0.0, 255.0) as u8;
                rgba[out_o + 2] = ((1.0 - a) * g + a * col[2]).clamp(0.0, 255.0) as u8;
                rgba[out_o + 3] = 255;
            }
        }
    }
    rgba
}

// --- WASM JS Bindings ---
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn wasm_parse_nifti(bytes: &[u8], grid_size: usize, modality_id: i64) -> Result<JsValue, JsValue> {
    let vol = parse_nifti_bytes(bytes, grid_size, modality_id).map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&vol).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn wasm_parse_nrrd(bytes: &[u8], grid_size: usize) -> Result<JsValue, JsValue> {
    let vol = parse_nrrd_bytes(bytes, grid_size).map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&vol).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn wasm_embed_fetal_2d(
    gray: &[f32],
    brain_mask: &[u8],
    height: usize,
    width: usize,
    pixel_mm: f32,
    grid_size: usize,
) -> Result<JsValue, JsValue> {
    let vol = embed_fetal_2d_plane(gray, brain_mask, height, width, pixel_mm, grid_size)
        .map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&vol).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn wasm_analyze_prediction(
    full_logits: &[f32],
    pred_vol_ml: &[f32],
    log_vol_logvar: &[f32],
    v3_width_model_mm: f32,
    voxel_mm: f32,
    grid_size: usize,
) -> Result<JsValue, JsValue> {
    let rep = analyze_prediction(full_logits, pred_vol_ml, log_vol_logvar, v3_width_model_mm, voxel_mm, grid_size)
        .map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&rep).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn wasm_render_slice_rgba(
    img: &[f32],
    mask: &[u8],
    grid_size: usize,
    axis: usize,
    slice_idx: usize,
    alpha: f32,
) -> Vec<u8> {
    render_slice_rgba(img, mask, grid_size, axis, slice_idx, alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nrrd_parse_and_morphometry_and_render() {
        let mut nrrd = b"NRRD0004\ntype: float\ndimension: 3\nsizes: 8 8 8\nspace directions: (1,0,0) (0,1,0) (0,0,1)\nendian: little\nencoding: raw\n\n".to_vec();
        for i in 0..(8 * 8 * 8) {
            let v: f32 = if i % 3 == 0 { 0.0 } else { (i as f32) / 512.0 };
            nrrd.extend_from_slice(&v.to_le_bytes());
        }
        let can = parse_nrrd_bytes(&nrrd, 16).expect("nrrd parse");
        assert_eq!(can.img.len(), 16 * 16 * 16);
        assert!(can.voxel_mm > 0.2);

        // Synthetic 5-class logits with V3 block
        let d = 16usize;
        let n = d * d * d;
        let mut logits = vec![0.0f32; 5 * n];
        for i in 0..n {
            logits[i] = 2.0; // class 0 BG
        }
        for x in 6..10 {
            for y in 7..9 {
                for z in 7..9 {
                    let idx = (x * d + y) * d + z;
                    logits[3 * n + idx] = 5.0; // class 3 V3 (span = 4 vox)
                }
            }
        }
        let pred = [8.0, 9.0, 1.2, 1.5, 19.7];
        let logv = [-2.0; 5];
        let rep = analyze_prediction(&logits, &pred, &logv, 6.2, 2.0, d).expect("analyze");
        assert_eq!(rep.structures[2].voxel_count, 16);
        assert!((rep.v3_width_mask_mm - 8.0).abs() < 1e-4);
        assert!(rep.structures[4].ci90_high_ml > rep.structures[4].pred_ml);

        let rgba = render_slice_rgba(&can.img, &rep.mask, d, 2, 8, 0.55);
        assert_eq!(rgba.len(), d * d * 4);
    }

    #[test]
    fn test_fetal_2d_embed() {
        let gray = vec![0.5f32; 32 * 32];
        let mut mask = vec![0u8; 32 * 32];
        for y in 6..26 {
            for x in 6..26 {
                mask[y * 32 + x] = 1;
            }
        }
        let can = embed_fetal_2d_plane(&gray, &mask, 32, 32, 0.25, 16).expect("embed");
        assert_eq!(can.img.len(), 16 * 16 * 16);
        assert_eq!(can.modality_id, 1);
    }
}

use flate2::read::GzDecoder;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct NiftiVolume {
    pub dims: [usize; 3],
    pub pixdim: [f64; 3],
    /// 4x4 voxel-to-world (RAS mm) affine matrix, row-major.
    pub affine: [[f64; 4]; 4],
    /// Exact physical voxel volume |det(A_3x3)| in mm^3.
    pub voxel_vol_mm3: f64,
    /// Physical edge length along each voxel axis in mm.
    pub axis_lens_mm: [f64; 3],
    /// Flattened integer label data in Fortran order: idx = x + nx * (y + ny * z).
    pub labels: Vec<i32>,
}

impl NiftiVolume {
    #[inline]
    pub fn voxel_to_ras(&self, x: usize, y: usize, z: usize) -> [f64; 3] {
        let fx = x as f64;
        let fy = y as f64;
        let fz = z as f64;
        let a = &self.affine;
        [
            a[0][0] * fx + a[0][1] * fy + a[0][2] * fz + a[0][3],
            a[1][0] * fx + a[1][1] * fy + a[1][2] * fz + a[1][3],
            a[2][0] * fx + a[2][1] * fy + a[2][2] * fz + a[2][3],
        ]
    }
}

fn read_i16(buf: &[u8], off: usize, le: bool) -> i16 {
    let b = [buf[off], buf[off + 1]];
    if le {
        i16::from_le_bytes(b)
    } else {
        i16::from_be_bytes(b)
    }
}

fn read_u16(buf: &[u8], off: usize, le: bool) -> u16 {
    let b = [buf[off], buf[off + 1]];
    if le {
        u16::from_le_bytes(b)
    } else {
        u16::from_be_bytes(b)
    }
}

fn read_i32(buf: &[u8], off: usize, le: bool) -> i32 {
    let b = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
    if le {
        i32::from_le_bytes(b)
    } else {
        i32::from_be_bytes(b)
    }
}

fn read_u32(buf: &[u8], off: usize, le: bool) -> u32 {
    let b = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
    if le {
        u32::from_le_bytes(b)
    } else {
        u32::from_be_bytes(b)
    }
}

fn read_f32(buf: &[u8], off: usize, le: bool) -> f32 {
    let b = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
    if le {
        f32::from_le_bytes(b)
    } else {
        f32::from_be_bytes(b)
    }
}

fn read_f64(buf: &[u8], off: usize, le: bool) -> f64 {
    let b = [
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ];
    if le {
        f64::from_le_bytes(b)
    } else {
        f64::from_be_bytes(b)
    }
}

fn det3(a: &[[f64; 4]; 4]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

fn qform_to_affine(
    b: f64,
    c: f64,
    d: f64,
    qx: f64,
    qy: f64,
    qz: f64,
    pixdim: [f64; 3],
    qfac: f64,
) -> [[f64; 4]; 4] {
    let a_sq = 1.0 - (b * b + c * c + d * d);
    let a = if a_sq > 0.0 { a_sq.sqrt() } else { 0.0 };
    let r00 = a * a + b * b - c * c - d * d;
    let r01 = 2.0 * (b * c - a * d);
    let r02 = 2.0 * (b * d + a * c);
    let r10 = 2.0 * (b * c + a * d);
    let r11 = a * a + c * c - b * b - d * d;
    let r12 = 2.0 * (c * d - a * b);
    let r20 = 2.0 * (b * d - a * c);
    let r21 = 2.0 * (c * d + a * b);
    let r22 = a * a + d * d - b * b - c * c;
    let sx = pixdim[0];
    let sy = pixdim[1];
    let sz = pixdim[2] * qfac;
    [
        [r00 * sx, r01 * sy, r02 * sz, qx],
        [r10 * sx, r11 * sy, r12 * sz, qy],
        [r20 * sx, r21 * sy, r22 * sz, qz],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn load_label_nifti(path: &Path) -> Result<NiftiVolume, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 2];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("read magic {}: {}", path.display(), e))?;

    let mut raw = Vec::new();
    if magic == [0x1f, 0x8b] {
        let file2 = File::open(path).map_err(|e| format!("reopen {}: {}", path.display(), e))?;
        let mut gz = GzDecoder::new(BufReader::new(file2));
        gz.read_to_end(&mut raw)
            .map_err(|e| format!("gunzip {}: {}", path.display(), e))?;
    } else {
        raw.extend_from_slice(&magic);
        reader
            .read_to_end(&mut raw)
            .map_err(|e| format!("read {}: {}", path.display(), e))?;
    }

    if raw.len() < 348 {
        return Err(format!("NIfTI header too short ({} bytes)", raw.len()));
    }

    let hdr_le = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let hdr_be = i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let le = if hdr_le == 348 {
        true
    } else if hdr_be == 348 {
        false
    } else {
        return Err(format!(
            "Unsupported NIfTI sizeof_hdr: le={} be={} (NIfTI-1 expected)",
            hdr_le, hdr_be
        ));
    };

    let nx = read_i16(&raw, 42, le).max(1) as usize;
    let ny = read_i16(&raw, 44, le).max(1) as usize;
    let nz = read_i16(&raw, 46, le).max(1) as usize;
    let datatype = read_i16(&raw, 70, le);

    let qfac_raw = read_f32(&raw, 76, le) as f64;
    let qfac = if qfac_raw < 0.0 { -1.0 } else { 1.0 };
    let pixdim = [
        (read_f32(&raw, 80, le) as f64).abs().max(1e-6),
        (read_f32(&raw, 84, le) as f64).abs().max(1e-6),
        (read_f32(&raw, 88, le) as f64).abs().max(1e-6),
    ];

    let vox_offset = (read_f32(&raw, 108, le).max(348.0)) as usize;
    let scl_slope = read_f32(&raw, 112, le) as f64;
    let scl_inter = read_f32(&raw, 116, le) as f64;
    let use_scale = scl_slope.is_finite() && scl_slope != 0.0 && (scl_slope != 1.0 || scl_inter != 0.0);

    let qform_code = read_i16(&raw, 252, le);
    let sform_code = read_i16(&raw, 254, le);

    let affine = if sform_code > 0 {
        let mut a = [[0.0f64; 4]; 4];
        for col in 0..4 {
            a[0][col] = read_f32(&raw, 280 + 4 * col, le) as f64;
            a[1][col] = read_f32(&raw, 296 + 4 * col, le) as f64;
            a[2][col] = read_f32(&raw, 312 + 4 * col, le) as f64;
        }
        a[3][3] = 1.0;
        if det3(&a).abs() > 1e-9 {
            a
        } else {
            [
                [pixdim[0], 0.0, 0.0, 0.0],
                [0.0, pixdim[1], 0.0, 0.0],
                [0.0, 0.0, pixdim[2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        }
    } else if qform_code > 0 {
        let b = read_f32(&raw, 256, le) as f64;
        let c = read_f32(&raw, 260, le) as f64;
        let d = read_f32(&raw, 264, le) as f64;
        let qx = read_f32(&raw, 268, le) as f64;
        let qy = read_f32(&raw, 272, le) as f64;
        let qz = read_f32(&raw, 276, le) as f64;
        qform_to_affine(b, c, d, qx, qy, qz, pixdim, qfac)
    } else {
        [
            [pixdim[0], 0.0, 0.0, 0.0],
            [0.0, pixdim[1], 0.0, 0.0],
            [0.0, 0.0, pixdim[2], 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    };

    let voxel_vol_mm3 = det3(&affine).abs();
    let axis_lens_mm = [
        (affine[0][0].powi(2) + affine[1][0].powi(2) + affine[2][0].powi(2)).sqrt(),
        (affine[0][1].powi(2) + affine[1][1].powi(2) + affine[2][1].powi(2)).sqrt(),
        (affine[0][2].powi(2) + affine[1][2].powi(2) + affine[2][2].powi(2)).sqrt(),
    ];

    let n_vox = nx * ny * nz;
    if vox_offset > raw.len() {
        return Err(format!("vox_offset {} > len {}", vox_offset, raw.len()));
    }
    let data = &raw[vox_offset..];
    let mut labels = Vec::with_capacity(n_vox);

    macro_rules! push_val {
        ($v:expr) => {{
            let val = if use_scale {
                (($v as f64) * scl_slope + scl_inter).round() as i32
            } else {
                $v as i32
            };
            labels.push(val);
        }};
    }

    match datatype {
        2 => {
            if data.len() < n_vox {
                return Err("truncated uint8 data".into());
            }
            for &b in &data[..n_vox] {
                push_val!(b);
            }
        }
        256 => {
            if data.len() < n_vox {
                return Err("truncated int8 data".into());
            }
            for &b in &data[..n_vox] {
                push_val!(b as i8);
            }
        }
        4 => {
            if data.len() < n_vox * 2 {
                return Err("truncated int16 data".into());
            }
            for i in 0..n_vox {
                push_val!(read_i16(data, i * 2, le));
            }
        }
        512 => {
            if data.len() < n_vox * 2 {
                return Err("truncated uint16 data".into());
            }
            for i in 0..n_vox {
                push_val!(read_u16(data, i * 2, le));
            }
        }
        8 => {
            if data.len() < n_vox * 4 {
                return Err("truncated int32 data".into());
            }
            for i in 0..n_vox {
                push_val!(read_i32(data, i * 4, le));
            }
        }
        768 => {
            if data.len() < n_vox * 4 {
                return Err("truncated uint32 data".into());
            }
            for i in 0..n_vox {
                push_val!(read_u32(data, i * 4, le));
            }
        }
        16 => {
            if data.len() < n_vox * 4 {
                return Err("truncated float32 data".into());
            }
            for i in 0..n_vox {
                let f = read_f32(data, i * 4, le);
                let v = if use_scale {
                    (f as f64 * scl_slope + scl_inter).round() as i32
                } else {
                    f.round() as i32
                };
                labels.push(v);
            }
        }
        64 => {
            if data.len() < n_vox * 8 {
                return Err("truncated float64 data".into());
            }
            for i in 0..n_vox {
                let f = read_f64(data, i * 8, le);
                let v = if use_scale {
                    (f * scl_slope + scl_inter).round() as i32
                } else {
                    f.round() as i32
                };
                labels.push(v);
            }
        }
        other => return Err(format!("Unsupported NIfTI datatype code {}", other)),
    }

    Ok(NiftiVolume {
        dims: [nx, ny, nz],
        pixdim,
        affine,
        voxel_vol_mm3,
        axis_lens_mm,
        labels,
    })
}

// Inference worker: loads volumes, runs the ONNX model with onnxruntime-web (WASM),
// and turns logits into a display mask + volume report. Nothing leaves the browser.
import * as ort from './vendor/ort.wasm.min.mjs';
import initWasm, {
  wasm_parse_nifti,
  wasm_parse_nrrd,
  wasm_analyze_prediction,
} from './pkg/ultraoink_wasm.js';
import { loadF16, loadU8 } from './io.js';

const DISPLAY = 96;
const MODELS = {
  fast64: { url: './models/fast64/model_fp32.onnx', grid: 64 },
  bal96: { url: './models/bal96/model_fp32.onnx', grid: 96 },
  hq96: { url: './models/hq96/model_fp32.onnx', grid: 96 },
};

ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.max(1, Math.min(8, navigator.hardwareConcurrency || 4))
  : 1;

const sessions = new Map();
const volumes = new Map();
let wasmReady = null;

const status = (id, text) => self.postMessage({ type: 'status', id, text });

async function fetchBytes(url, id, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total || !label) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    status(id, `${label} ${Math.round((100 * got) / total)}%`);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

// Linear resize matching torch.nn.functional.interpolate(align_corners=False).
function axisTable(nIn, nOut) {
  const i0 = new Int32Array(nOut), i1 = new Int32Array(nOut), w = new Float32Array(nOut);
  const scale = nIn / nOut;
  for (let i = 0; i < nOut; i++) {
    const s = Math.max(0, (i + 0.5) * scale - 0.5);
    const a = Math.min(nIn - 1, Math.floor(s));
    i0[i] = a; i1[i] = Math.min(nIn - 1, a + 1); w[i] = s - a;
  }
  return { i0, i1, w };
}

function resize3d(src, nIn, nOut, offset = 0) {
  const out = new Float32Array(nOut * nOut * nOut);
  const t = axisTable(nIn, nOut);
  let o = 0;
  for (let x = 0; x < nOut; x++) {
    const xa = offset + t.i0[x] * nIn * nIn, xb = offset + t.i1[x] * nIn * nIn, wx = t.w[x];
    for (let y = 0; y < nOut; y++) {
      const ya = t.i0[y] * nIn, yb = t.i1[y] * nIn, wy = t.w[y];
      for (let z = 0; z < nOut; z++) {
        const za = t.i0[z], zb = t.i1[z], wz = t.w[z];
        const c00 = src[xa + ya + za] * (1 - wz) + src[xa + ya + zb] * wz;
        const c01 = src[xa + yb + za] * (1 - wz) + src[xa + yb + zb] * wz;
        const c10 = src[xb + ya + za] * (1 - wz) + src[xb + ya + zb] * wz;
        const c11 = src[xb + yb + za] * (1 - wz) + src[xb + yb + zb] * wz;
        out[o++] = (c00 * (1 - wy) + c01 * wy) * (1 - wx) + (c10 * (1 - wy) + c11 * wy) * wx;
      }
    }
  }
  return out;
}

function resize2d(get, nIn, nOut) {
  const out = new Float32Array(nOut * nOut);
  const t = axisTable(nIn, nOut);
  let o = 0;
  for (let i = 0; i < nOut; i++) {
    for (let j = 0; j < nOut; j++) {
      const a = get(t.i0[i], t.i0[j]) * (1 - t.w[j]) + get(t.i0[i], t.i1[j]) * t.w[j];
      const b = get(t.i1[i], t.i0[j]) * (1 - t.w[j]) + get(t.i1[i], t.i1[j]) * t.w[j];
      out[o++] = a * (1 - t.w[i]) + b * t.w[i];
    }
  }
  return out;
}

async function getSession(model, id) {
  if (!sessions.has(model)) {
    const bytes = await fetchBytes(MODELS[model].url, id, 'Downloading model');
    status(id, 'Preparing model');
    sessions.set(model, await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    }));
  }
  return sessions.get(model);
}

async function getVolume(src, id) {
  if (src.kind === 'file') {
    wasmReady ??= initWasm();
    await wasmReady;
    status(id, 'Reading file');
    const bytes = new Uint8Array(src.bytes);
    const isNrrd = /\.nrrd$/i.test(src.name);
    const v = isNrrd
      ? wasm_parse_nrrd(bytes, DISPLAY)
      : wasm_parse_nifti(bytes, DISPLAY, BigInt(src.modality));
    return {
      img: Float32Array.from(v.img),
      fov: Float32Array.from(v.fov_mask),
      voxel: v.voxel_mm,
      modality: isNrrd ? 1 : src.modality,
      gt: null,
    };
  }
  const { ex, input } = src;
  const key = `${ex.id}:${input}`;
  if (volumes.has(key)) return volumes.get(key);
  status(id, 'Loading scan');
  const f = ex.files;
  let vol;
  if (f.raw_nrrd) {
    wasmReady ??= initWasm();
    await wasmReady;
    const v = wasm_parse_nrrd(await fetchBytes(f.raw_nrrd, id, 'Loading scan'), DISPLAY);
    vol = { img: Float32Array.from(v.img), fov: Float32Array.from(v.fov_mask), voxel: v.voxel_mm, modality: 1, gt: null };
  } else if (f.plane_f16_gz) {
    const [plane, brain, gt] = await Promise.all([loadF16(f.plane_f16_gz), loadU8(f.brain_u8_gz), loadU8(f.gt_lv_u8_gz)]);
    vol = { is2d: true, img: plane, brain, gt, voxel: ex.voxel_mm, modality: 1 };
  } else {
    const n = DISPLAY ** 3;
    const useMri = input === 'mri' || !f.us_f16_gz;
    const [img, fovU8, gt, mri] = await Promise.all([
      loadF16(useMri ? f.mri_f16_gz : f.us_f16_gz),
      !useMri && f.fov_u8_gz ? loadU8(f.fov_u8_gz) : null,
      f.gt_vent_u8_gz ? loadU8(f.gt_vent_u8_gz) : null,
      !useMri && f.mri_f16_gz ? loadF16(f.mri_f16_gz) : null,
    ]);
    const fov = new Float32Array(n);
    if (fovU8) for (let i = 0; i < n; i++) fov[i] = fovU8[i] ? 1 : 0;
    else fov.fill(1);
    vol = { img, fov, gt, mri, voxel: ex.voxel_mm, modality: useMri ? 0 : 1 };
  }
  volumes.set(key, vol);
  return vol;
}

async function infer(session, img, fov, voxel, modality, G) {
  const dims = [1, 1, G, G, G];
  const t0 = performance.now();
  const out = await session.run({
    img: new ort.Tensor('float32', img, dims),
    fov_mask: new ort.Tensor('float32', fov, dims),
    voxel_mm: new ort.Tensor('float32', Float32Array.of(voxel), [1]),
    modality_id: new ort.Tensor('int64', BigInt64Array.of(BigInt(modality)), [1]),
  });
  return { out, ms: performance.now() - t0 };
}

async function run({ id, model, source }) {
  const G = MODELS[model].grid;
  const [session, vol] = await Promise.all([getSession(model, id), getVolume(source, id)]);
  const D = DISPLAY, ratio = D / G;
  status(id, 'Running');

  if (vol.is2d) {
    // A single calibrated 2D plane is embedded as a 3-voxel slab in the 3D grid.
    const plane = G === D ? vol.img : resize2d((i, j) => vol.img[i * D + j], D, G);
    const img = new Float32Array(G ** 3), fov = new Float32Array(G ** 3), mid = G >> 1;
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
      const si = Math.min(D - 1, Math.floor(i * ratio)), sj = Math.min(D - 1, Math.floor(j * ratio));
      const b = vol.brain[si * D + sj] ? 1 : 0, p = plane[i * G + j];
      for (let dz = -1; dz <= 1; dz++) {
        const o = (i * G + j) * G + mid + dz;
        img[o] = p; fov[o] = b;
      }
    }
    const { out, ms } = await infer(session, img, fov, vol.voxel * ratio, 1, G);
    const lg = out.full_logits.data, n = G ** 3;
    const mask = new Uint8Array(D * D), best = new Float32Array(D * D).fill(-Infinity);
    for (let c = 0; c < 5; c++) {
      const up = resize2d((i, j) => lg[c * n + (i * G + j) * G + mid], G, D);
      for (let k = 0; k < D * D; k++) if (up[k] > best[k]) { best[k] = up[k]; mask[k] = c; }
    }
    let predPx = 0, refPx = 0, inter = 0;
    for (let k = 0; k < D * D; k++) {
      if (!vol.brain[k]) mask[k] = 0;
      const p = mask[k] === 1 || mask[k] === 2, r = vol.gt[k] > 0;
      predPx += p; refPx += r; inter += p && r;
    }
    const a = vol.voxel * vol.voxel;
    return {
      is2d: true, D, img: vol.img, mask, gt: vol.gt, voxel: vol.voxel, ms, grid: G,
      area: { pred: predPx * a, ref: refPx * a, dice: predPx + refPx ? (2 * inter) / (predPx + refPx) : 0 },
    };
  }

  const img = G === D ? vol.img : resize3d(vol.img, D, G);
  let fov = vol.fov;
  if (G !== D) {
    fov = resize3d(vol.fov, D, G);
    for (let i = 0; i < fov.length; i++) fov[i] = fov[i] > 0.5 ? 1 : 0;
  }
  const voxel = vol.voxel * ratio;
  const { out, ms } = await infer(session, img, fov, voxel, vol.modality, G);

  wasmReady ??= initWasm();
  await wasmReady;
  const lg = out.full_logits.data;
  const rep = wasm_analyze_prediction(lg, out.pred_vol_ml.data, out.log_vol_logvar.data, out.v3_width_mm.data[0], voxel, G);

  let mask;
  if (G === D) mask = Uint8Array.from(rep.mask);
  else {
    const n = G ** 3, N = D ** 3;
    mask = new Uint8Array(N);
    const best = new Float32Array(N).fill(-Infinity);
    for (let c = 0; c < 5; c++) {
      const up = resize3d(lg, G, D, c * n);
      for (let k = 0; k < N; k++) if (up[k] > best[k]) { best[k] = up[k]; mask[k] = c; }
    }
  }
  const fovU8 = new Uint8Array(D ** 3);
  for (let i = 0; i < fovU8.length; i++) fovU8[i] = vol.fov[i] > 0.5 ? 1 : 0;

  return {
    is2d: false, D, img: vol.img, mri: vol.mri || null, fov: fovU8, mask, gt: vol.gt, voxel: vol.voxel, ms, grid: G,
    modality: vol.modality,
    structures: rep.structures.map((s) => ({ pred: s.pred_ml, lo: s.ci90_low_ml, hi: s.ci90_high_ml })),
    v3Width: rep.v3_width_model_mm,
  };
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    const result = await run(msg);
    self.postMessage({ type: 'result', id: msg.id, tag: msg.tag, threads: ort.env.wasm.numThreads, result });
  } catch (err) {
    self.postMessage({ type: 'error', id: msg.id, tag: msg.tag, text: String(err?.message || err) });
  }
};

// Page logic: example picker, three linked slice views, results table.
const D = 96;
const PALETTE = [[0, 0, 0], [86, 180, 233], [230, 159, 0], [240, 228, 66], [204, 121, 167]];
const NAMES = ['Left lateral', 'Right lateral', 'Third', 'Fourth', 'Total'];
const TIPS = { 'resect_Case26-US-before': 'Only 8% of the ventricles are inside the ultrasound view' };
const CSS_VARS = ['--lvl', '--lvr', '--v3', '--v4'];

const GROUPS = [
  { title: 'Adult, during surgery', ids: {
    'resect_Case12-US-before': '13 mL', 'resect_Case17-US-before': '27 mL',
    'resect_Case26-US-before': '61 mL', remind_0014: '6 mL', remind_0030: '22 mL', remind_0060: '112 mL' } },
  { title: 'Newborn', ids: {
    neonatal_1_2013_11_08: 'Day 0', neonatal_1_2013_11_15: 'Day 7', neonatal_4075542_2015_10_04: 'Infant 2' } },
  { title: 'Fetus, 2D', ids: {
    fetal_tv_Patient00811_Plane3_2_of_5: 'Small', fetal_tv_Patient00826_Plane3_1_of_5: 'Moderate',
    fetal_tv_Patient01742_Plane3_2_of_2: 'Enlarged' } },
  { title: 'Fetus, MRI', ids: { fetal_SB_atlas_GA25_notoperated: '25 weeks', fetal_SB_atlas_GA31_operated: '31 weeks' } },
];

// view: fixed axis, column axis, row axis (rows are flipped so "up" is up)
const VIEWS = { axial: [2, 0, 1], coronal: [1, 0, 2], sagittal: [0, 1, 2] };

const $ = (s) => document.querySelector(s);
const els = {
  examples: $('#examples'), views: $('#views'), results: $('#results'), status: $('#status'),
  predCtl: $('#ctl-pred'), predLabel: $('#pred-label'), bgCtl: $('#ctl-bg'),
  showPred: $('#show-pred'), showRef: $('#show-ref'), refCtl: $('#ctl-ref'), refLabel: $('#ref-label'),
  model: $('#model'), file: $('#file'), hint: $('#hint'), note: $('#note'),
};
const LABEL = { us: 'ultrasound', mri: 'MRI' };

// results holds one model run per input ("us", "mri"). `pred` picks which run's
// overlay is drawn and `bg` picks the image behind it; neither changes any numbers.
const state = {
  examples: {}, source: null, results: {}, pending: new Set(), pred: 'us', bg: 'us', fileInput: 'us',
  cursor: [48, 48, 48], gen: 0, threads: 1, error: null,
};
const worker = new Worker('./worker.js', { type: 'module' });

function inputsFor(src) {
  if (!src) return [];
  if (src.kind === 'file') return [state.fileInput];
  const f = src.ex.files, out = [];
  if (f.us_f16_gz || f.raw_nrrd || f.plane_f16_gz) out.push('us');
  if (f.mri_f16_gz) out.push('mri');
  return out;
}
const shown = () => state.results[state.pred] || Object.values(state.results)[0] || null;
const paired = () => inputsFor(state.source).length > 1;

// ---------- examples ----------
async function init() {
  const manifest = await (await fetch('./examples_manifest.json')).json();
  for (const ex of manifest.examples) state.examples[ex.id] = ex;
  for (const g of GROUPS) {
    const group = document.createElement('div');
    group.className = 'group';
    group.innerHTML = `<span>${g.title}</span><div class="row"></div>`;
    for (const [id, label] of Object.entries(g.ids)) {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.id = id;
      if (TIPS[id]) b.title = TIPS[id];
      b.innerHTML = `<img src="./thumbs/${id}.png" alt="" loading="lazy">${label}`;
      b.onclick = () => selectExample(id);
      group.lastChild.append(b);
    }
    els.examples.append(group);
  }
  selectExample('resect_Case12-US-before');
}

function selectExample(id) {
  state.source = { kind: 'example', ex: state.examples[id] };
  state.pred = state.bg = inputsFor(state.source)[0];
  for (const b of els.examples.querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.id === id);
  run(true);
}

// Runs the model once per available input (ultrasound first, then the paired MRI).
function run(recenter) {
  const src = state.source;
  if (!src) return;
  const id = ++state.gen, inputs = inputsFor(src);
  state.recenter = recenter;
  state.results = {};
  state.error = null;
  state.pending = new Set(inputs);
  els.views.classList.add('busy');
  setStatus('Loading…');
  syncControls();
  renderTable();
  for (const tag of inputs) {
    const source = src.kind === 'example'
      ? { kind: 'example', ex: src.ex, input: tag }
      : { kind: 'file', name: src.name, bytes: src.bytes, modality: tag === 'mri' ? 0 : 1 };
    worker.postMessage({ id, tag, model: els.model.value, source });
  }
}

worker.onmessage = ({ data }) => {
  if (data.id !== state.gen) return;
  if (data.type === 'status') { if (!shown()) setStatus(data.text + '…'); return; }
  state.pending.delete(data.tag);
  if (data.type === 'error') state.error = data.text;
  else {
    const first = !shown();
    state.results[data.tag] = data.result;
    state.threads = data.threads;
    if (first) {
      els.views.classList.remove('busy');
      if (state.recenter) state.cursor = centroid(data.result);
      document.querySelector('#viewer').classList.toggle('flat', data.result.is2d);
    }
  }
  if (!state.pending.size) els.views.classList.remove('busy');
  syncStatus();
  syncControls();
  renderTable();
  renderViews();
};

const time = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
function syncStatus() {
  const done = Object.entries(state.results);
  if (!done.length) return state.error ? setStatus(`Could not run: ${state.error}`, true) : null;
  const times = done.length > 1 || paired()
    ? done.map(([k, r]) => `${LABEL[k][0].toUpperCase() + LABEL[k].slice(1)} ${time(r.ms)}`).join(' · ')
    : `${time(done[0][1].ms)} on this device`;
  const params = els.model.value === 'hq96' ? '9.6M' : '4.1M';
  const waiting = [...state.pending].map((k) => ` · running on ${LABEL[k]}…`).join('');
  setStatus(`${times}${waiting} · ${params} parameters · ${done[0][1].grid}³ grid · ${state.threads} thread${state.threads > 1 ? 's' : ''}`
    + (state.error ? ` · one run failed: ${state.error}` : ''), false);
}

function setStatus(text, err = false) {
  els.status.textContent = text;
  els.status.classList.toggle('err', err);
}

function centroid(r) {
  if (!r || r.is2d) return [48, 48, 48];
  for (const m of [r.mask, r.gt]) {
    if (!m) continue;
    let n = 0, sx = 0, sy = 0, sz = 0;
    for (let x = 0, i = 0; x < D; x++) for (let y = 0; y < D; y++) for (let z = 0; z < D; z++, i++) {
      if (m[i]) { n++; sx += x; sy += y; sz += z; }
    }
    if (n > 20) return [Math.round(sx / n), Math.round(sy / n), Math.round(sz / n)];
  }
  return [48, 48, 48];
}

// ---------- controls ----------
function syncControls() {
  const src = state.source, r = shown(), isFile = src.kind === 'file';
  const f = isFile ? null : src.ex.files;
  const both = paired();
  // For an opened file the same switch says what kind of scan it is.
  els.predCtl.hidden = !(both || isFile);
  els.predLabel.textContent = isFile ? 'Scan type' : 'Prediction from';
  for (const b of els.predCtl.querySelectorAll('button')) {
    b.setAttribute('aria-pressed', b.dataset.pred === (isFile ? state.fileInput : state.pred));
    b.disabled = isFile && b.dataset.pred === 'mri' && /\.nrrd$/i.test(src.name);
  }
  els.bgCtl.hidden = !both;
  for (const b of els.bgCtl.querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.bg === state.bg);
  const hasRef = f && (f.gt_vent_u8_gz || f.gt_lv_u8_gz);
  els.refCtl.hidden = !hasRef;
  els.refLabel.textContent = f && f.gt_lv_u8_gz ? 'Expert outline' : 'MRI reference';
  els.hint.hidden = !!(r && r.is2d);
  els.note.hidden = !both;
  syncLegend();
}

for (const b of els.predCtl.querySelectorAll('button')) b.onclick = () => setPred(b.dataset.pred);
for (const b of els.bgCtl.querySelectorAll('button')) {
  b.onclick = () => { state.bg = b.dataset.bg; syncControls(); renderViews(); };
}
function setPred(k) {
  if (state.source.kind === 'file') {
    if (state.fileInput === k) return;
    state.fileInput = state.pred = state.bg = k;
    return run(false);
  }
  if (!inputsFor(state.source).includes(k)) return;
  state.pred = k;
  syncControls();
  renderTable();
  renderViews();
}
els.model.onchange = () => run(false);

function syncLegend() {
  const f = state.source && state.source.kind === 'example' ? state.source.ex.files : null;
  const r = shown(), flat = !!(r && r.is2d);
  $('#lg-pred').hidden = !els.showPred.checked;
  $('#lg-pred .lab').textContent = flat ? 'Predicted' : `Predicted from ${LABEL[state.pred]}`;
  for (const s of [...$('#lg-pred').children].slice(3)) s.hidden = flat;
  $('#lg-ref').hidden = els.refCtl.hidden || !els.showRef.checked;
  $('#lg-ref-text').textContent = f && f.gt_lv_u8_gz
    ? 'Ventricles outlined by an expert on this image'
    : "MRI reference: ventricles outlined on the same patient's MRI";
  $('#lg-fov').hidden = !(paired() && state.bg === 'mri');
}
for (const c of [els.showPred, els.showRef]) c.onchange = () => { syncLegend(); renderViews(); };

async function openFile(file) {
  if (!file) return;
  state.source = { kind: 'file', name: file.name, bytes: await file.arrayBuffer() };
  state.fileInput = state.pred = state.bg = 'us';
  for (const b of els.examples.querySelectorAll('button')) b.setAttribute('aria-pressed', false);
  run(true);
}
els.file.onchange = () => { openFile(els.file.files[0]); els.file.value = ''; };
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); openFile(e.dataTransfer.files[0]); });

function resetView() {
  state.pred = state.bg = inputsFor(state.source)[0];
  els.showPred.checked = true;
  els.showRef.checked = true;
  state.cursor = centroid(shown());
  syncControls();
  renderTable();
  renderViews();
}
$('#reset').onclick = resetView;

// ---------- table ----------
const ml = (v) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
const signed = (v, digits) => {
  const t = Math.abs(v).toFixed(digits);
  return `${Number(t) === 0 ? '' : v > 0 ? '+' : '−'}${t}`;
};
// Signed difference (prediction minus reference), with the relative error alongside.
function errCell(pred, ref, unit, digits = 1) {
  if (ref == null) return '<td></td>';
  const d = pred - ref, pct = ref > 0 ? ` <span class="dim">${signed((100 * d) / ref, 0)}%</span>` : '';
  return `<td>${signed(d, Math.abs(d) >= 100 ? 0 : digits)} ${unit}${pct}</td>`;
}

function renderTable() {
  const src = state.source, ex = src.kind === 'example' ? src.ex : null;
  const r0 = shown();
  if (!r0) { els.results.innerHTML = ''; return; }
  if (r0.is2d) {
    els.results.innerHTML = `
      <thead><tr><th></th><th>Predicted</th><th>Expert outline</th><th>Error</th></tr></thead>
      <tbody>
        <tr class="total"><td>Lateral ventricle area</td><td>${r0.area.pred.toFixed(0)} mm²</td><td>${r0.area.ref.toFixed(0)} mm²</td>${errCell(r0.area.pred, r0.area.ref, 'mm²', 0)}</tr>
        <tr><td>Overlap with expert outline (Dice)</td><td>${r0.area.dice.toFixed(2)}</td><td class="dim">1.00 is identical</td><td></td></tr>
      </tbody>`;
    return;
  }
  // One column group per model run, then the reference they are both judged against.
  const ref = ex && ex.gt_volumes_ml, refW = ex && ex.gt_v3_width_mm, both = paired();
  const groups = inputsFor(src).map((k, n) => ({ k, r: state.results[k], interval: n === 0 }));
  const span = (g) => 1 + (g.interval ? 1 : 0) + (ref ? 1 : 0);
  const wait = (g) => `<td class="gs dim" colspan="${span(g)}">${state.pending.has(g.k) ? 'running…' : 'failed'}</td>`;
  const cells = (g, i) => {
    if (!g.r) return wait(g);
    const s = g.r.structures[i];
    return `<td class="gs">${ml(s.pred)} mL</td>${g.interval ? `<td class="dim">${ml(s.lo)} – ${ml(s.hi)}</td>` : ''}${ref ? errCell(s.pred, ref[i], 'mL') : ''}`;
  };
  const width = (g) => (!g.r ? wait(g)
    : `<td class="gs">${g.r.v3Width.toFixed(1)} mm</td>${g.interval ? '<td></td>' : ''}${ref ? errCell(g.r.v3Width, refW || null, 'mm') : ''}`);
  const head1 = groups.map((g) => `<th class="gs grp${both && g.k === state.pred ? ' on' : ''}" colspan="${span(g)}"${both ? ` data-pred="${g.k}"` : ''}><span>From ${LABEL[g.k]}</span></th>`).join('');
  const head2 = groups.map((g) => `<th class="gs">Predicted</th>${g.interval ? '<th>90% interval</th>' : ''}${ref ? '<th>Error</th>' : ''}`).join('');
  const rows = NAMES.map((name, i) => `
    <tr class="${i === 4 ? 'total' : ''}">
      <td>${i < 4 ? `<span class="sw" style="background:var(${CSS_VARS[i]})"></span>` : ''}${name}</td>
      ${groups.map((g) => cells(g, i)).join('')}
      ${ref ? `<td class="gs">${ml(ref[i])} mL</td>` : ''}
    </tr>`).join('');
  const fluidState = (g) => {
    if (!g.r) return wait(g);
    const tot = g.r.structures[4].pred;
    const tag = tot < 10 ? 'Small / compressed (<10 mL)' : tot > 35 ? 'Enlarged / hydrocephalus (>35 mL)' : 'Normal range (10–35 mL)';
    return `<td class="gs" colspan="${span(g)}">${tag}</td>`;
  };
  const refState = ref ? (ref[4] < 10 ? 'Small (<10 mL)' : ref[4] > 35 ? 'Enlarged (>35 mL)' : 'Normal') : '';
  const fovPct = ex && typeof ex.vent_fov_frac === 'number' ? Math.round(100 * ex.vent_fov_frac) : null;
  const fovRow = fovPct != null
    ? `<tr><td>Ventricles inside US view</td><td class="gs" colspan="${groups.reduce((a, g) => a + span(g), 0) + (ref ? 1 : 0)}">${fovPct}%${fovPct < 25 ? ' <span class="dim">(narrow surgical keyhole — most of the brain is extrapolated outside the cone)</span>' : ''}</td></tr>`
    : '';
  els.results.innerHTML = `
    <thead>
      <tr class="groups"><th></th>${head1}${ref ? '<th class="gs grp"><span>MRI reference</span></th>' : ''}</tr>
      <tr><th></th>${head2}${ref ? '<th class="gs"></th>' : ''}</tr>
    </thead>
    <tbody>${rows}
      <tr><td>Third ventricle width</td>${groups.map(width).join('')}${ref ? `<td class="gs">${refW ? refW.toFixed(1) + ' mm' : ''}</td>` : ''}</tr>
      <tr><td>Relative CSF state</td>${groups.map(fluidState).join('')}${ref ? `<td class="gs dim">${refState}</td>` : ''}</tr>
      ${fovRow}
    </tbody>`;
  for (const th of els.results.querySelectorAll('th[data-pred]')) th.onclick = () => setPred(th.dataset.pred);
}

// Image drawn behind the overlay: the ultrasound or the paired MRI.
function background(r) {
  const R = state.results;
  if (r.is2d) return r.img;
  if (state.bg === 'mri') return (R.mri && R.mri.img) || (R.us && R.us.mri) || r.img;
  return (R.us && R.us.img) || r.img;
}

// ---------- rendering ----------
const base = Object.assign(document.createElement('canvas'), { width: D, height: D });
const over = Object.assign(document.createElement('canvas'), { width: D, height: D });
const bctx = base.getContext('2d'), octx = over.getContext('2d');

// Returns the voxel index for column c, row r of a view (or the plane index in 2D).
function indexer(name, r) {
  if (r.is2d) return (c, row) => row * D + c;
  const [f, a, b] = VIEWS[name];
  const s = [D * D, D, 1];
  const fixed = state.cursor[f] * s[f];
  return (c, row) => fixed + c * s[a] + (D - 1 - row) * s[b];
}

function outline(ctx, label, size, color, dash) {
  const k = size / D;
  ctx.beginPath();
  for (let row = 0; row < D; row++) for (let c = 0; c < D; c++) {
    const v = label(c, row);
    if (c + 1 < D && label(c + 1, row) !== v) { ctx.moveTo((c + 1) * k, row * k); ctx.lineTo((c + 1) * k, (row + 1) * k); }
    if (row + 1 < D && label(c, row + 1) !== v) { ctx.moveTo(c * k, (row + 1) * k); ctx.lineTo((c + 1) * k, (row + 1) * k); }
  }
  ctx.strokeStyle = color;
  ctx.setLineDash(dash || []);
  ctx.stroke();
}

function renderView(fig) {
  const r = shown();
  const name = fig.dataset.view;
  if (!r || (r.is2d && name !== 'axial')) return;
  const canvas = fig.querySelector('canvas');
  const dpr = Math.min(2, devicePixelRatio || 1);
  const size = Math.round(canvas.clientWidth * dpr);
  if (!size) return;
  if (canvas.width !== size) canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  const at = indexer(name, r);
  const src = background(r);
  const fov = paired() && state.bg === 'mri' && state.results.us ? state.results.us.fov : null;

  const fovUs = !r.is2d && state.pred === 'us' && state.results.us ? state.results.us.fov : null;
  const bi = bctx.createImageData(D, D), oi = octx.createImageData(D, D);
  for (let row = 0, p = 0; row < D; row++) for (let c = 0; c < D; c++, p += 4) {
    const i = at(c, row);
    const g = Math.max(0, Math.min(255, src[i] * 255));
    bi.data[p] = bi.data[p + 1] = bi.data[p + 2] = g; bi.data[p + 3] = 255;
    const m = r.mask[i];
    if (m) {
      const col = PALETTE[m];
      // Visually separate observed-in-ultrasound-cone (solid) vs extrapolated-outside-cone (faint/hatched)
      const inCone = !fovUs || fovUs[i] > 0;
      const hatch = ((row + c) & 3) === 0;
      oi.data[p] = col[0]; oi.data[p + 1] = col[1]; oi.data[p + 2] = col[2];
      oi.data[p + 3] = inCone ? 235 : (hatch ? 120 : 55);
    }
  }
  bctx.putImageData(bi, 0, 0);
  octx.putImageData(oi, 0, 0);

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.globalAlpha = 1;
  ctx.drawImage(base, 0, 0, size, size);
  if (els.showPred.checked) { ctx.globalAlpha = 0.62; ctx.drawImage(over, 0, 0, size, size); ctx.globalAlpha = 1; }

  ctx.lineWidth = dpr;
  if (fov || fovUs) outline(ctx, (c, row) => (fov || fovUs)[at(c, row)], size, 'rgba(255,255,255,.35)', [3 * dpr, 4 * dpr]);
  if (els.showRef.checked && !els.refCtl.hidden && r.gt) {
    ctx.lineWidth = 1.25 * dpr;
    outline(ctx, (c, row) => r.gt[at(c, row)], size, 'rgba(255,255,255,.95)');
  }

  if (!r.is2d) {
    const [, a, b] = VIEWS[name];
    const k = size / D, cx = (state.cursor[a] + 0.5) * k, cy = (D - 1 - state.cursor[b] + 0.5) * k, gap = 9 * dpr;
    ctx.lineWidth = dpr;
    ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(255,255,255,.28)';
    ctx.beginPath();
    ctx.moveTo(0, cy); ctx.lineTo(cx - gap, cy); ctx.moveTo(cx + gap, cy); ctx.lineTo(size, cy);
    ctx.moveTo(cx, 0); ctx.lineTo(cx, cy - gap); ctx.moveTo(cx, cy + gap); ctx.lineTo(cx, size);
    ctx.stroke();
  }
}

let queued = false;
function renderViews() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; els.views.querySelectorAll('.view').forEach(renderView); });
}
new ResizeObserver(renderViews).observe(els.views);

// ---------- interaction ----------
for (const fig of els.views.querySelectorAll('.view')) {
  const canvas = fig.querySelector('canvas');
  const [f, a, b] = VIEWS[fig.dataset.view];
  const clamp = (v) => Math.max(0, Math.min(D - 1, v));
  const move = (e) => {
    if (!shown() || shown().is2d) return;
    const rect = canvas.getBoundingClientRect();
    state.cursor[a] = clamp(Math.floor(((e.clientX - rect.left) / rect.width) * D));
    state.cursor[b] = clamp(D - 1 - Math.floor(((e.clientY - rect.top) / rect.height) * D));
    renderViews();
  };
  canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); move(e); });
  canvas.addEventListener('pointermove', (e) => { if (e.buttons) move(e); });
  canvas.addEventListener('wheel', (e) => {
    if (!shown() || shown().is2d) return;
    e.preventDefault();
    state.cursor[f] = clamp(state.cursor[f] + (e.deltaY > 0 ? -1 : 1));
    renderViews();
  }, { passive: false });
}

init().catch((e) => setStatus(`Could not load examples: ${e.message}`, true));

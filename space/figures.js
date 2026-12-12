// Animated figures for "How it works". Both canvases use one real paired case (RESECT 17).
import { loadF16, loadU8 } from './io.js';

const D = 96;
const CASE = './examples/resect_Case17-US-before/';
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

function whenVisible(el, start) {
  let running = false, raf = 0, begun = false;
  const loop = (t) => { start.frame(t / 1000); if (running) raf = requestAnimationFrame(loop); };
  new IntersectionObserver(([e]) => {
    running = e.isIntersecting && !still;
    cancelAnimationFrame(raf);
    if (e.isIntersecting && !begun) { begun = true; start.frame(still ? 2.2 : 0); }
    if (running) raf = requestAnimationFrame(loop);
  }, { threshold: 0.15 }).observe(el);
}

function toCanvas(n, fill) {
  const c = Object.assign(document.createElement('canvas'), { width: n, height: n });
  const ctx = c.getContext('2d'), im = ctx.createImageData(n, n);
  for (let r = 0, p = 0; r < n; r++) for (let col = 0; col < n; col++, p += 4) {
    const g = Math.max(0, Math.min(255, fill(col, r) * 255));
    im.data[p] = im.data[p + 1] = im.data[p + 2] = g; im.data[p + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
  return c;
}

async function main() {
  const [us, mri, fov, gt] = await Promise.all([
    loadF16(CASE + 'us_f16.bin.gz'), loadF16(CASE + 'mri_f16.bin.gz'),
    loadU8(CASE + 'fov_u8.bin.gz'), loadU8(CASE + 'gt_vent_u8.bin.gz'),
  ]);

  // Axial slice through the ventricles the probe can see.
  let n = 0, sz = 0;
  for (let i = 0; i < D ** 3; i++) if (fov[i] && gt[i]) { n++; sz += i % D; }
  const z = n ? Math.round(sz / n) : 48;
  const at = (c, r) => (c * D + (D - 1 - r)) * D + z;

  const usC = toCanvas(D, (c, r) => (fov[at(c, r)] ? us[at(c, r)] : 0));
  const mriC = toCanvas(D, (c, r) => mri[at(c, r)]);

  // ---- Figure 1: what the probe sees, and what gets completed ----
  {
    const canvas = document.getElementById('fig-cone'), ctx = canvas.getContext('2d');
    const S = canvas.width, k = S / D;
    const seen = new Path2D(), unseen = new Path2D();
    const edge = (a, b, x0, y0, x1, y1) => {
      if (gt[a] === gt[b]) return;
      const p = fov[a] && fov[b] ? seen : unseen;
      p.moveTo(x0 * k, y0 * k); p.lineTo(x1 * k, y1 * k);
    };
    for (let r = 0; r < D; r++) for (let c = 0; c < D; c++) {
      if (c + 1 < D) edge(at(c, r), at(c + 1, r), c + 1, r, c + 1, r + 1);
      if (r + 1 < D) edge(at(c, r), at(c, r + 1), c, r + 1, c + 1, r + 1);
    }
    ctx.imageSmoothingQuality = 'high';
    ctx.font = '22px "Helvetica Neue", Helvetica, Arial, sans-serif';
    whenVisible(canvas, { frame(t) {
      const w = S * (0.5 + 0.4 * Math.sin(t * 0.55));
      ctx.setLineDash([]);
      ctx.drawImage(mriC, 0, 0, S, S);
      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, w, S); ctx.clip();
      ctx.fillStyle = '#000'; ctx.fillRect(0, 0, S, S);
      ctx.drawImage(usC, 0, 0, S, S);
      ctx.restore();
      ctx.lineWidth = 3;
      ctx.strokeStyle = '#fff'; ctx.stroke(seen);
      ctx.strokeStyle = '#e69f00'; ctx.setLineDash([7, 7]); ctx.stroke(unseen);
      ctx.setLineDash([]);
      ctx.lineWidth = 1.5; ctx.strokeStyle = 'rgba(255,255,255,.7)';
      ctx.beginPath(); ctx.moveTo(w, 0); ctx.lineTo(w, S); ctx.stroke();
      ctx.fillStyle = 'rgba(255,255,255,.7)';
      ctx.textAlign = 'left'; ctx.fillText('Ultrasound', 16, S - 18);
      ctx.textAlign = 'right'; ctx.fillText('MRI', S - 16, S - 18);
    } });
  }

  // ---- Figure 2: sketch of MRI being re-rendered as ultrasound ----
  {
    const canvas = document.getElementById('fig-sim'), ctx = canvas.getContext('2d');
    const S = canvas.width, N = 288;
    const m = (c, r) => mri[at(Math.min(D - 1, (c / 3) | 0), Math.min(D - 1, (r / 3) | 0))];
    let seed = 7;
    const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
    const simC = toCanvas(N, (c, r) => {
      const v = m(c, r);
      const g = Math.abs(m(Math.min(N - 1, c + 3), r) - m(Math.max(0, c - 3), r)) + Math.abs(m(c, Math.min(N - 1, r + 3)) - m(c, Math.max(0, r - 3)));
      const speckle = 0.5 * (Math.sqrt(-Math.log(1 - rnd() * 0.999)) + Math.sqrt(-Math.log(1 - rnd() * 0.999)));
      const depth = 1 - 0.4 * (r / N);
      return (0.8 * v * speckle + 0.45 * g) * depth;
    });
    const apex = [S * 0.5, S * 0.02], half = 0.5, R = S * 1.2, a0 = Math.PI / 2 - half, a1 = Math.PI / 2 + half;
    const sector = (to) => { ctx.beginPath(); ctx.moveTo(...apex); ctx.arc(apex[0], apex[1], R, a0, to); ctx.closePath(); };
    ctx.imageSmoothingQuality = 'high';
    whenVisible(canvas, { frame(t) {
      const u = (t % 7) / 7;                       // sweep, hold, fade back
      const p = Math.min(1, u / 0.45), ease = p * p * (3 - 2 * p);
      const fade = u > 0.85 ? (u - 0.85) / 0.15 : 0;
      ctx.globalAlpha = 1;
      ctx.fillStyle = '#000'; ctx.fillRect(0, 0, S, S);
      ctx.globalAlpha = 1 - 0.72 * ease * (1 - fade);
      ctx.drawImage(mriC, 0, 0, S, S);
      ctx.globalAlpha = 1 - fade;
      const ang = a0 + (a1 - a0) * ease;
      ctx.save(); sector(ang); ctx.clip();
      ctx.fillStyle = '#000'; ctx.fillRect(0, 0, S, S);
      ctx.drawImage(simC, 0, 0, S, S);
      ctx.restore();
      if (p < 1) {
        ctx.strokeStyle = '#e69f00'; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(...apex); ctx.lineTo(apex[0] + R * Math.cos(ang), apex[1] + R * Math.sin(ang)); ctx.stroke();
      }
      ctx.globalAlpha = 1;
    } });
  }
}

main().catch(console.error);

// Size bars animate once when scrolled into view.
const bars = document.getElementById('fig-size');
new IntersectionObserver(([e], o) => { if (e.isIntersecting) { bars.classList.add('in'); o.disconnect(); } }, { threshold: 0.4 }).observe(bars);

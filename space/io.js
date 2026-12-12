// Small loaders shared by the page and the inference worker.
export async function gunzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export function halfToFloat(u8) {
  const h = new Uint16Array(u8.buffer, u8.byteOffset, u8.byteLength >> 1);
  const out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const v = h[i], s = v & 0x8000 ? -1 : 1, e = (v >> 10) & 0x1f, f = v & 0x3ff;
    out[i] = e === 0 ? s * f * 5.960464477539063e-8
      : e === 31 ? (f ? NaN : s * Infinity)
      : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  return out;
}

async function bytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

export const loadF16 = async (url) => halfToFloat(await gunzip(await bytes(url)));
export const loadU8 = async (url) => gunzip(await bytes(url));

// Small numeric helpers shared across visualisations.

export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const lerp3 = (a, b, t) => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), z: lerp(a.z, b.z, t) });

export function cosine3(a, b) {
  const dot = a.x * b.x + a.y * b.y + a.z * b.z;
  const ma = Math.hypot(a.x, a.y, a.z), mb = Math.hypot(b.x, b.y, b.z);
  return ma === 0 || mb === 0 ? 0 : dot / (ma * mb);
}

export const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

/** softmax over an array of logits, with optional temperature. */
export function softmax(logits, temperature = 1) {
  const t = Math.max(1e-3, temperature);
  const scaled = logits.map((l) => l / t);
  const m = Math.max(...scaled);
  const e = scaled.map((s) => Math.exp(s - m));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

/** Index drawn with probability proportional to weights. rng defaults to Math.random. */
export function weightedPick(weights, rng = Math.random) {
  const total = weights.reduce((a, b) => a + b, 0);
  let r = rng() * total;
  for (let i = 0; i < weights.length; i++) { r -= weights[i]; if (r <= 0) return i; }
  return weights.length - 1;
}

/** Deterministic PRNG (mulberry32) so "random" demos are reproducible. */
export function rng(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Perspective-project a 3D point (coords roughly -1..1) into an SVG viewport.
 * rotY spins around the vertical axis, rotX tilts. Returns screen x/y, depth
 * (bigger = further away, so sort descending to paint back-to-front) and a
 * perspective scale factor for radii/font sizes.
 */
export function project3d(p, rotY, rotX, w, h, zoom = 0.36) {
  const x = p.x * Math.cos(rotY) - p.z * Math.sin(rotY);
  const z = p.x * Math.sin(rotY) + p.z * Math.cos(rotY);
  const y2 = p.y * Math.cos(rotX) - z * Math.sin(rotX);
  const z2 = p.y * Math.sin(rotX) + z * Math.cos(rotX);
  const persp = 2.6 / (2.6 + z2);
  const scale = Math.min(w, h) * zoom;
  return { sx: w / 2 + x * scale * persp, sy: h / 2 - y2 * scale * persp, depth: z2, persp };
}

export const fmtInt = (n) => Math.round(n).toLocaleString("en-GB");
export function fmtCompact(n) {
  const a = Math.abs(n);
  if (a >= 1e12) return (n / 1e12).toFixed(a >= 1e13 ? 0 : 1) + "T";
  if (a >= 1e9) return (n / 1e9).toFixed(a >= 1e10 ? 0 : 1) + "B";
  if (a >= 1e6) return (n / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M";
  if (a >= 1e3) return (n / 1e3).toFixed(a >= 1e4 ? 0 : 1) + "k";
  return String(Math.round(n));
}

// Toy quantisation model, all computed here from a fixed seed.
// 4 candidate next tokens x 32 hidden dimensions = 128 weights. Each token's
// row of 32 weights is one "block" when per-block scales are on.
import { rng, softmax } from "../../lib/math.js";

export const DIM = 32;
export const TOKENS = [" pie", " crumble", " tree", " iPhone"];
export const CONTEXT = "I baked an apple";
const TARGET_LOGITS = [2.2, 1.1, 0.1, -1.0];
const SIGMA = 0.02; // typical weight size, like a real layer's

function gauss(r) {
  const u = Math.max(1e-9, r()), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function build(seed = 55, hs = 16) {
  const r = rng(seed);
  const W = TOKENS.map(() => Array.from({ length: DIM }, () => gauss(r) * SIGMA));
  // a hidden state with one strong feature (activation outliers are common too)
  const h = Array.from({ length: DIM }, () => gauss(r) * hs);
  // two rare weight outliers, the kind that ruin a single shared scale
  W[1][9] = 0.15;
  W[3][22] = -0.11;
  // nudge each row along h so the logits are the story we want (pie most likely)
  const hh = h.reduce((s, v) => s + v * v, 0);
  W.forEach((row, i) => {
    const cur = row.reduce((s, w, j) => s + w * h[j], 0);
    const k = (TARGET_LOGITS[i] - cur) / hh;
    row.forEach((_, j) => { if (!(i === 1 && j === 9) && !(i === 3 && j === 22)) row[j] += k * h[j]; });
  });
  return { W, h };
}

export const { W, h } = build();
export const FLAT = W.flat();
export const RMS = Math.sqrt(FLAT.reduce((s, w) => s + w * w, 0) / FLAT.length);
export const MAXABS = Math.max(...FLAT.map(Math.abs));

/**
 * Round a group of weights to 2^bits evenly spaced levels between its min and
 * max (a scale and a zero point, both stored per group). Returns the
 * quantised values, the levels and the level index of each weight.
 */
export function quantGroup(ws, bits) {
  const lo = Math.min(...ws), hi = Math.max(...ws);
  const n = 2 ** bits - 1;
  const scale = (hi - lo) / n || 1;
  const idx = ws.map((w) => Math.round((w - lo) / scale));
  const q = idx.map((k) => lo + k * scale);
  return { q, idx, lo, hi, scale, n };
}

/** Quantise the whole 4x32 matrix, either with one scale or one per row of 32. */
export function quantise(bits, perBlock) {
  if (perBlock) {
    const groups = W.map((row) => quantGroup(row, bits));
    return { groups, Q: groups.map((g) => g.q) };
  }
  const g = quantGroup(FLAT, bits);
  const Q = W.map((_, i) => g.q.slice(i * DIM, (i + 1) * DIM));
  const groups = W.map((_, i) => ({ ...g, q: Q[i], idx: g.idx.slice(i * DIM, (i + 1) * DIM) }));
  return { groups, Q };
}

export const logitsOf = (M) => M.map((row) => row.reduce((s, w, j) => s + w * h[j], 0));
export const P_REF = softmax(logitsOf(W));

export function stats(bits, perBlock) {
  const { groups, Q } = quantise(bits, perBlock);
  const qf = Q.flat();
  const rmsErr = Math.sqrt(qf.reduce((s, q, i) => s + (q - FLAT[i]) ** 2, 0) / qf.length);
  const p = softmax(logitsOf(Q));
  const used = perBlock
    ? groups.reduce((s, g) => s + new Set(g.idx).size, 0) / groups.length
    : new Set(groups.flatMap((g) => g.idx)).size;
  const zeroed = qf.filter((q, i) => Math.abs(q) < 1e-12 || Math.sign(q) !== Math.sign(FLAT[i])).length;
  return { groups, Q, rmsErr, relErr: rmsErr / RMS, p, used, zeroed };
}

// A genuinely tiny language model, trained live in the browser.
// Two context tokens -> embedding lookup (table rows) -> 2 tanh hidden layers
// -> one logit per vocabulary token -> softmax -> cross-entropy loss.
// Pure functions on plain arrays so React state stays immutable.
import { rng } from "../../lib/math.js";

export const VOCAB = ["she", "ate", "a", "ripe", "apple", "pie", "new", "phone"];
export const DIM = 3; // embedding width
export const H1 = 5;
export const H2 = 5;
export const IN = DIM * 2;
export const V = VOCAB.length;
export const APPLE = VOCAB.indexOf("apple");

const id = (w) => VOCAB.indexOf(w);
// Every 2-token window of a three-sentence corpus:
//   "she ate a ripe apple" · "she ate apple pie" · "a new apple phone"
export const EXAMPLES = [
  ["a", "ripe", "apple"],
  ["she", "ate", "a"],
  ["ate", "a", "ripe"],
  ["she", "ate", "apple"],
  ["ate", "apple", "pie"],
  ["a", "new", "apple"],
  ["new", "apple", "phone"],
].map(([a, b, t]) => ({ ctx: [id(a), id(b)], target: id(t), text: `${a} ${b} → ${t}` }));

const mat = (r, c, f) => Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => f(i, j)));

export function initParams(seed = 7) {
  const rand = rng(seed);
  const g = (scale) => (rand() * 2 - 1) * scale;
  return {
    E: mat(V, DIM, () => g(0.9)),
    W1: mat(H1, IN, () => g(0.8)), b1: Array(H1).fill(0),
    W2: mat(H2, H1, () => g(0.8)), b2: Array(H2).fill(0),
    W3: mat(V, H2, () => g(0.8)), b3: Array(V).fill(0),
  };
}

const affine = (W, b, x) => W.map((row, i) => row.reduce((s, w, j) => s + w * x[j], b[i]));

export function forward(P, ex) {
  const x = [...P.E[ex.ctx[0]], ...P.E[ex.ctx[1]]];
  const h1 = affine(P.W1, P.b1, x).map(Math.tanh);
  const h2 = affine(P.W2, P.b2, h1).map(Math.tanh);
  const z = affine(P.W3, P.b3, h2);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  const p = e.map((v) => v / s);
  return { x, h1, h2, z, p, loss: -Math.log(Math.max(1e-12, p[ex.target])) };
}

const zerosLike = (P) => ({
  E: P.E.map((r) => r.map(() => 0)),
  W1: P.W1.map((r) => r.map(() => 0)), b1: P.b1.map(() => 0),
  W2: P.W2.map((r) => r.map(() => 0)), b2: P.b2.map(() => 0),
  W3: P.W3.map((r) => r.map(() => 0)), b3: P.b3.map(() => 0),
});

/** Backpropagation for one example; accumulates (scaled) into G. */
function backwardInto(P, ex, f, G, scale) {
  const dz = f.p.map((v, i) => v - (i === ex.target ? 1 : 0)); // softmax + cross-entropy
  const dh2 = Array(H2).fill(0);
  for (let i = 0; i < V; i++) {
    G.b3[i] += dz[i] * scale;
    for (let j = 0; j < H2; j++) { G.W3[i][j] += dz[i] * f.h2[j] * scale; dh2[j] += P.W3[i][j] * dz[i]; }
  }
  const da2 = dh2.map((d, j) => d * (1 - f.h2[j] ** 2));
  const dh1 = Array(H1).fill(0);
  for (let i = 0; i < H2; i++) {
    G.b2[i] += da2[i] * scale;
    for (let j = 0; j < H1; j++) { G.W2[i][j] += da2[i] * f.h1[j] * scale; dh1[j] += P.W2[i][j] * da2[i]; }
  }
  const da1 = dh1.map((d, j) => d * (1 - f.h1[j] ** 2));
  const dx = Array(IN).fill(0);
  for (let i = 0; i < H1; i++) {
    G.b1[i] += da1[i] * scale;
    for (let j = 0; j < IN; j++) { G.W1[i][j] += da1[i] * f.x[j] * scale; dx[j] += P.W1[i][j] * da1[i]; }
  }
  // Only the looked-up rows of the embedding table receive any gradient.
  for (let k = 0; k < DIM; k++) { G.E[ex.ctx[0]][k] += dx[k] * scale; G.E[ex.ctx[1]][k] += dx[DIM + k] * scale; }
  return { dz, da1, da2, dx };
}

export function gradOne(P, ex) {
  const f = forward(P, ex);
  const G = zerosLike(P);
  const sig = backwardInto(P, ex, f, G, 1);
  return { f, G, sig };
}

/** Average loss and gradient over a batch of examples. */
export function gradBatch(P, batch = EXAMPLES) {
  const G = zerosLike(P);
  let loss = 0;
  for (const ex of batch) {
    const f = forward(P, ex);
    loss += f.loss / batch.length;
    backwardInto(P, ex, f, G, 1 / batch.length);
  }
  return { G, loss };
}

export function meanLoss(P, batch = EXAMPLES) {
  return batch.reduce((s, ex) => s + forward(P, ex).loss, 0) / batch.length;
}

const sub = (a, g, lr) => (Array.isArray(a) ? a.map((v, i) => sub(v, g[i], lr)) : a - lr * g);
export function sgd(P, G, lr) {
  const out = {};
  for (const k of Object.keys(P)) out[k] = sub(P[k], G[k], lr);
  return out;
}

export function rowsTouched(batch) {
  const s = new Set();
  for (const ex of batch) ex.ctx.forEach((c) => s.add(c));
  return s;
}

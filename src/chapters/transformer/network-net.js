// A tiny two-layer network, trained live in the browser:
//   2 inputs -> N hidden neurons (ReLU, or nothing) -> 1 output (sigmoid)
// with binary cross-entropy loss and plain full-batch gradient descent.
// Pure functions on plain arrays so React state stays immutable.
import { rng } from "../../lib/math.js";

export const MAX_HIDDEN = 8;

function gauss(r) {
  const u = Math.max(1e-9, r()), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// Two numbers from apple's vector after context (illustrative). Tech uses sit
// in a cluster, fruit uses surround it: no single straight line splits them.
// y = 1 for tech, 0 for fruit.
function makeData() {
  const r = rng(11);
  const pts = [];
  for (let i = 0; i < 22; i++) {
    const a = r() * Math.PI * 2, d = Math.sqrt(r()) * 0.34;
    pts.push({ x: 0.16 + Math.cos(a) * d, y: 0.02 + Math.sin(a) * d * 0.9, c: 1 });
  }
  for (let i = 0; i < 30; i++) {
    // an arc that wraps three-quarters of the way round, open towards the right
    const a = Math.PI * (0.3 + (i / 29) * 1.4) + r() * 0.1, d = 0.66 + r() * 0.2;
    pts.push({ x: Math.cos(a) * d, y: Math.sin(a) * d * 0.92 + gauss(r) * 0.02, c: 0 });
  }
  return pts;
}
export const DATA = makeData();

export function initNet(n, seed = 5) {
  const r = rng(seed + n * 101);
  const W1 = [], b1 = [], w2 = [];
  for (let i = 0; i < n; i++) {
    // spread the starting lines around the plane, pointing in different directions
    const a = (i / n) * Math.PI * 2 + r() * 0.8;
    const s = 1.4 + r() * 0.6;
    W1.push([Math.cos(a) * s, Math.sin(a) * s]);
    b1.push(0.2 + r() * 0.3);
    w2.push((r() * 2 - 1) * 0.6);
  }
  return { W1, b1, w2, b2: 0 };
}

const relu = (z) => (z > 0 ? z : 0);
const sigmoid = (z) => 1 / (1 + Math.exp(-z));

/** Forward pass for one point. bend=false makes the hidden layer purely linear. */
export function forward(P, x, y, bend = true) {
  const z = P.W1.map((w, i) => w[0] * x + w[1] * y + P.b1[i]);
  const h = bend ? z.map(relu) : z;
  const out = h.reduce((s, v, i) => s + v * P.w2[i], P.b2);
  return { z, h, out, p: sigmoid(out) };
}

export function evaluate(P, bend) {
  let loss = 0, correct = 0;
  for (const d of DATA) {
    const { p } = forward(P, d.x, d.y, bend);
    loss -= d.c ? Math.log(Math.max(1e-9, p)) : Math.log(Math.max(1e-9, 1 - p));
    if ((p > 0.5 ? 1 : 0) === d.c) correct++;
  }
  return { loss: loss / DATA.length, acc: correct / DATA.length };
}

/** One full-batch gradient-descent step (backprop by hand). */
export function step(P, bend, lr = 0.5) {
  const n = P.w2.length;
  const gW1 = P.W1.map(() => [0, 0]), gb1 = Array(n).fill(0), gw2 = Array(n).fill(0);
  let gb2 = 0;
  const m = DATA.length;
  for (const d of DATA) {
    const f = forward(P, d.x, d.y, bend);
    const dout = (f.p - d.c) / m; // sigmoid + cross-entropy
    gb2 += dout;
    for (let i = 0; i < n; i++) {
      gw2[i] += dout * f.h[i];
      const dz = bend && f.z[i] <= 0 ? 0 : dout * P.w2[i];
      gb1[i] += dz;
      gW1[i][0] += dz * d.x;
      gW1[i][1] += dz * d.y;
    }
  }
  return {
    W1: P.W1.map((w, i) => [w[0] - lr * gW1[i][0], w[1] - lr * gW1[i][1]]),
    b1: P.b1.map((b, i) => b - lr * gb1[i]),
    w2: P.w2.map((w, i) => w - lr * gw2[i]),
    b2: P.b2 - lr * gb2,
  };
}

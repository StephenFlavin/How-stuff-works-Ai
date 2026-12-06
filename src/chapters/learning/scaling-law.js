// Chinchilla-style parametric loss, L(N, D) = E + A/N^alpha + B/D^beta.
// Coefficients: the 2024 replication of Hoffmann et al. 2022 (Besiroglu et al.,
// "Chinchilla scaling: a replication attempt"), whose fit agrees with the
// ~20 tokens-per-parameter rule. Illustrative: real values depend on data,
// tokeniser and architecture.
import { rng } from "../../lib/math.js";

export const FIT = { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 };
const { E, A, B, alpha, beta } = FIT;

/** Predicted loss (nats per token) for N parameters trained on D tokens. */
export const loss = (N, D) => E + A / N ** alpha + B / D ** beta;

/** Training compute in FLOPs: about 6 per parameter per token (2 forward, 4 backward). */
export const compute = (N, D) => 6 * N * D;
export const tokensFor = (C, N) => C / (6 * N);

const EXP = beta / (alpha + beta);
const G = ((alpha * A) / (beta * B)) ** (1 / (alpha + beta));

/** Compute-optimal split of a budget C (closed form: minimise L with D = C / 6N). */
export function optimum(C) {
  const N = G * (C / 6) ** EXP;
  const D = C / (6 * N);
  return { N, D, L: loss(N, D), ratio: D / N };
}

/** Smallest compute that reaches loss L with the optimal split (bisection on log10 C). */
export function computeForLoss(L) {
  if (L <= E) return Infinity;
  let lo = 10, hi = 40;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if (optimum(10 ** mid).L > L) lo = mid; else hi = mid;
  }
  return 10 ** ((lo + hi) / 2);
}

/** Tokens a model of N parameters needs to reach loss L (Infinity if it never can). */
export function tokensForLoss(N, L) {
  const r = L - E - A / N ** alpha;
  return r <= 0 ? Infinity : (B / r) ** (1 / beta);
}

/** Below this size a model can never reach loss L, however long it trains. */
export const minParamsForLoss = (L) => (A / (L - E)) ** (1 / alpha);

/**
 * A handful of cheap, compute-optimal "small runs" with seeded noise (each real
 * run lands a little off the curve), between 1e18 and 3e20 FLOPs.
 */
export function smallRuns(seed = 11) {
  const r = rng(seed);
  return Array.from({ length: 7 }, (_, i) => {
    const C = 10 ** (18 + (i * 2.5) / 6);
    const noise = 1 + (r() - 0.5) * 0.012;
    return { C, L: optimum(C).L * noise };
  });
}

/**
 * Fit L = e + k * C^-g to points: grid search over the floor e, least squares
 * for log(L - e) against log C at each e. Returns a predictor.
 */
export function fitPowerLaw(points) {
  let best = null;
  for (let e = 1.2; e < Math.min(...points.map((p) => p.L)) - 0.02; e += 0.005) {
    const xs = points.map((p) => Math.log(p.C)), ys = points.map((p) => Math.log(p.L - e));
    const n = xs.length, mx = xs.reduce((s, v) => s + v, 0) / n, my = ys.reduce((s, v) => s + v, 0) / n;
    let sxy = 0, sxx = 0;
    xs.forEach((x, i) => { sxy += (x - mx) * (ys[i] - my); sxx += (x - mx) ** 2; });
    const slope = sxy / sxx, icpt = my - slope * mx;
    const sse = points.reduce((s, p) => s + (e + Math.exp(icpt + slope * Math.log(p.C)) - p.L) ** 2, 0);
    if (!best || sse < best.sse) best = { e, slope, icpt, sse };
  }
  return { ...best, predict: (C) => best.e + Math.exp(best.icpt + best.slope * Math.log(C)) };
}

const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const sup = (n) => String(n).split("").map((ch) => (ch === "-" ? "⁻" : SUP[+ch])).join("");

/** 3.2×10²³ style, for FLOP counts. */
export function fmtSci(x) {
  const e = Math.floor(Math.log10(x) + 1e-9);
  const m = x / 10 ** e;
  const ms = m.toFixed(1);
  if (ms === "10.0") return `10${sup(e + 1)}`;
  return ms === "1.0" ? `10${sup(e)}` : `${ms}×10${sup(e)}`;
}

/** 7.1B, 140B, 1.4T, 70M: compact counts with no trailing ".0". */
export function fmtCount(n) {
  const units = [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "k"]];
  for (const [u, s] of units) {
    if (n >= u * 0.9995) {
      const v = n / u;
      return (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(0) : v.toFixed(1).replace(/\.0$/, "")) + s;
    }
  }
  return String(Math.round(n));
}

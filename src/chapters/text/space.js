// The toy 3D embedding space shared by the "embeddings" and "context" steps.
// Each word is written as [tech, fruit, other] - its coordinates along three
// hand-picked directions - and mapped into screen xyz by a fixed rotation, so
// cosine similarity computed on the triples is exactly the angle you see.
// Illustrative values, not taken from a real model.

const norm = (v) => { const m = Math.hypot(...v); return v.map((x) => x / m); };
// orthonormal: tech to the right, fruit to the left, "other" downward
const T = norm([0.833, 0.5, -0.667]);
const F = norm([-0.833, 0.5, -0.667]);
const N = norm([0, -0.8, -0.6]);

/** [tech, fruit, other] -> {x, y, z} for drawing. */
export const toXYZ = ([t, f, n]) => ({
  x: t * T[0] + f * F[0] + n * N[0],
  y: t * T[1] + f * F[1] + n * N[1],
  z: t * T[2] + f * F[2] + n * N[2],
});

export const WORDS = [
  { id: "apple", group: "apple", v: [0.62, 0.62, 0.0] },
  { id: "computer", group: "tech", v: [0.95, 0.05, 0.05] },
  { id: "laptop", group: "tech", v: [0.8, 0.08, 0.26] },
  { id: "chip", group: "tech", v: [0.72, 0.2, -0.2] },
  { id: "software", group: "tech", v: [1.05, 0.0, -0.24] },
  { id: "phone", group: "tech", v: [0.78, 0.1, 0.18] },
  { id: "keyboard", group: "tech", v: [0.95, 0.02, 0.34] },
  { id: "processor", group: "tech", v: [1.12, 0.05, -0.05] },
  { id: "fruit", group: "fruit", v: [0.05, 0.95, 0.05] },
  { id: "pear", group: "fruit", v: [0.06, 0.85, 0.26] },
  { id: "banana", group: "fruit", v: [0.02, 1.0, 0.34] },
  { id: "orchard", group: "fruit", v: [0.03, 1.1, -0.24] },
  { id: "pie", group: "fruit", v: [0.18, 0.72, -0.2] },
  { id: "juice", group: "fruit", v: [0.12, 0.8, 0.14] },
  { id: "ripe", group: "fruit", v: [0.0, 0.95, -0.12] },
  { id: "river", group: "other", v: [-0.1, 0.22, 0.85] },
  { id: "Tuesday", group: "other", v: [0.22, -0.08, 0.8] },
  { id: "music", group: "other", v: [0.05, 0.05, 0.62] },
].map((w) => ({ ...w, label: w.id, p: toXYZ(w.v) }));

export const WORD = Object.fromEntries(WORDS.map((w) => [w.id, w]));

export function cos(a, b) {
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return d / (Math.hypot(...a) * Math.hypot(...b));
}
export const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

const mean = (vs) => [0, 1, 2].map((k) => vs.reduce((s, v) => s + v[k], 0) / vs.length);
export const TECH_C = mean(WORDS.filter((w) => w.group === "tech").map((w) => w.v));
export const FRUIT_C = mean(WORDS.filter((w) => w.group === "fruit").map((w) => w.v));
/** Where the camera looks: a little above the origin, so origin and clusters both fit. */
export const CENTER = { x: 0, y: -0.02, z: -0.3 };

/** Nearest neighbours of a word by cosine, best first. */
export function neighbours(id, k = 5) {
  const a = WORD[id].v;
  return WORDS.filter((w) => w.id !== id)
    .map((w) => ({ ...w, cos: cos(a, w.v), dot: dot3(a, w.v) }))
    .sort((x, y) => y.cos - x.cos)
    .slice(0, k);
}

// Illustrative next-token probabilities for the intro step. Hand-written to be
// plausible for a large model; not measured from a real one.

/** Tab 1: guess the next word. `probs` are the model's top tokens (illustrative);
 *  `choices` are the four buttons the reader picks from (any not in `probs` get `extra`). */
export const GUESSES = [
  {
    prompt: "The capital of France is",
    probs: [["Paris", 0.81], ["a", 0.05], ["the", 0.04], ["located", 0.02], ["also", 0.015]],
    extra: { London: 0.002, beautiful: 0.004 },
    choices: ["the", "Paris", "London", "beautiful"],
    takeaway: "A fact, learned from text: “Paris” follows this phrase so often that it takes most of the probability.",
  },
  {
    prompt: "I baked an apple",
    probs: [["pie", 0.52], ["crumble", 0.16], ["cake", 0.09], ["and", 0.05], ["tart", 0.04]],
    extra: { phone: 0.0002, tree: 0.0006 },
    choices: ["tree", "pie", "phone", "crumble"],
    sense: "fruit",
    takeaway: "“baked” settles it: this apple is the fruit, so “pie” is likely and “phone” almost impossible.",
  },
  {
    prompt: "Apple just released a new",
    probs: [["iPhone", 0.29], ["update", 0.12], ["version", 0.1], ["MacBook", 0.07], ["iPad", 0.06]],
    extra: { recipe: 0.0008, pie: 0.0003 },
    choices: ["pie", "update", "recipe", "iPhone"],
    sense: "tech",
    takeaway: "Capital A and “released” point to the company. Same word, opposite neighbours from the last prompt.",
  },
  {
    prompt: "She bit into a crisp, juicy",
    probs: [["apple", 0.44], ["pear", 0.11], ["peach", 0.07], ["green", 0.05], ["slice", 0.03]],
    extra: { iPhone: 0.0001, steak: 0.004 },
    choices: ["steak", "iPhone", "apple", "pear"],
    sense: "fruit",
    takeaway: "Several fruits fit, so the probability is spread out. The model is unsure, and its scores say so.",
  },
  {
    prompt: "Once upon a",
    probs: [["time", 0.96], ["midnight", 0.008], ["hill", 0.002], ["day", 0.002], ["star", 0.001]],
    extra: { apple: 0.0001 },
    choices: ["day", "apple", "time", "midnight"],
    takeaway: "A fixed phrase: almost all the probability lands on one token. Some next tokens are near certain, most are not.",
  },
];

/** The four choices with their probabilities, plus the bar rows to show once revealed. */
export function guessRows(g) {
  const lookup = Object.fromEntries([...g.probs, ...Object.entries(g.extra)]);
  const shown = g.probs.map(([t, p]) => ({ t, p }));
  const topSum = g.probs.reduce((s, [, p]) => s + p, 0);
  return { lookup, shown, top: g.probs[0][0], rest: Math.max(0, 1 - topSum) };
}

// ---------------------------------------------------------------------------
// Tab 2: an answer written token by token. Each path is a list of steps; a step
// lists candidate tokens [text, p, goto?]. The first candidate is the most likely.
// goto: undefined -> next step of the same path; [path, index] -> jump there;
// "end" -> the path's last (end-of-text) step. END is the end-of-text token.
// Leading spaces are real: most tokens carry the space before the word.
// ---------------------------------------------------------------------------
export const END = "⟨end⟩";
export const QUESTION = "Which apple is best for a pie?";

const S = (...cands) => cands;
export const PATHS = {
  A: [
    S(["Bram", 0.42], ["Granny", 0.24, ["B", 1]], ["For", 0.15, ["C", 1]], ["It", 0.07, ["D", 1]]),
    S(["ley", 0.97]),
    S([" apples", 0.71], [" is", 0.12, ["A", 4]]),
    S([" are", 0.93], [" make", 0.04]),
    S([" the", 0.78], [" a", 0.14]),
    S([" classic", 0.52], [" best", 0.21], [" usual", 0.11], [" top", 0.06]),
    S([" choice", 0.66], [" pick", 0.18], [" option", 0.08]),
    S([":", 0.38], [".", 0.27, "end"], [",", 0.2]),
    S([" they", 0.81], [" these", 0.07]),
    S([" cook", 0.44], [" bake", 0.25], [" break", 0.12]),
    S([" down", 0.88]),
    S([" to", 0.64], [" into", 0.29]),
    S([" a", 0.95]),
    S([" soft", 0.47], [" fluffy", 0.22], [" smooth", 0.13]),
    S([",", 0.58], [" and", 0.31]),
    S([" tangy", 0.55], [" sharp", 0.24], [" sweet", 0.09]),
    S([" filling", 0.71], [" mash", 0.1]),
    S([".", 0.9], ["!", 0.05]),
    S([END, 0.93]),
  ],
  B: [
    S(["Granny", 1]),
    S([" Smith", 0.98]),
    S([" is", 0.74], [" makes", 0.08]),
    S([" a", 0.83], [" the", 0.09]),
    S([" good", 0.46], [" great", 0.23], [" safe", 0.14]),
    S([" pick", 0.51], [" choice", 0.37]),
    S([":", 0.41], [".", 0.33, "end"], [",", 0.12]),
    S([" it", 0.86]),
    S([" stays", 0.52], [" holds", 0.2], [" keeps", 0.11]),
    S([" firm", 0.83]),
    S([" and", 0.79], [",", 0.08]),
    S([" tart", 0.61], [" sharp", 0.24]),
    S([".", 0.93]),
    S([END, 0.95]),
  ],
  C: [
    S(["For", 1]),
    S([" a", 0.62], [" pie", 0.21, ["C", 3]]),
    S([" pie", 0.74], [" tart", 0.08]),
    S([",", 0.89]),
    S([" Bram", 0.68], [" Granny", 0.22, ["B", 1]]),
    S(["ley", 0.98]),
    S([" is", 0.71], [" apples", 0.15, ["C", 10]]),
    S([" best", 0.55], [" ideal", 0.2], [" hard", 0.09, ["C", 11]]),
    S([".", 0.81], ["!", 0.07]),
    S([END, 0.94]),
    S([" are", 0.92, ["C", 7]]),
    S([" to", 0.9]),
    S([" beat", 0.97]),
    S([".", 0.95, ["C", 9]]),
  ],
  D: [
    S(["It", 1]),
    S([" depends", 0.83]),
    S([" on", 0.9]),
    S([" the", 0.57], [" your", 0.28]),
    S([" pie", 0.44], [" recipe", 0.31], [" texture", 0.12]),
    S([",", 0.92]),
    S([" but", 0.88]),
    S([" Bram", 0.61], [" Granny", 0.27, ["B", 1]]),
    S(["ley", 0.98]),
    S([" is", 0.93]),
    S([" a", 0.9]),
    S([" safe", 0.43], [" good", 0.31], [" solid", 0.12]),
    S([" bet", 0.62], [" choice", 0.29]),
    S([".", 0.92]),
    S([END, 0.95]),
  ],
};

/** Resolve a candidate's goto into the next [path, index]. */
export function nextPos(path, idx, cand) {
  const to = cand[2];
  if (!to) return [path, idx + 1];
  if (to === "end") {
    // the step just after a full stop: the path's end-of-text step
    const steps = PATHS[path];
    const endIdx = steps.findIndex((s) => s[0][0] === END);
    return [path, endIdx];
  }
  return to;
}

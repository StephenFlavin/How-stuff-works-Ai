// Tab 3: the trip from prompt to next token, as a light, tappable flow.
import { useState } from "react";
import { C, FONT } from "../../theme.js";
import { Caption } from "../../ui/index.js";
import { rng } from "../../lib/math.js";

const TOKENS = ["I", " baked", " an", " apple"];
// a tiny 8-number stand-in for each token's vector (real ones have thousands of numbers)
const VECS = (() => {
  const r = rng(11);
  return TOKENS.map(() => Array.from({ length: 8 }, () => r() * 2 - 1));
})();
const PROBS = [["pie", 0.52], ["crumble", 0.16], ["cake", 0.09]];

const LINK = { display: "inline-flex", alignItems: "center", minHeight: 32 };

const STAGES = [
  {
    id: "text", name: "Your text", href: "#/tokens", step: "Text becomes tokens",
    say: "Everything so far, prompt and answer, goes in each time. The model has no other memory of the conversation.",
    mini: () => <span style={{ fontFamily: FONT.serif, fontSize: 15 }}>I baked an <b style={{ color: C.apple }}>apple</b></span>,
  },
  {
    id: "tokens", name: "Tokens", href: "#/tokens", step: "Text becomes tokens",
    say: "A tokeniser chops the text into word pieces from a fixed vocabulary, each with an id number.",
    mini: () => (
      <span style={{ display: "inline-flex", gap: 3, flexWrap: "wrap" }}>
        {TOKENS.map((t) => (
          <span key={t} style={{ fontFamily: FONT.mono, fontSize: 12, padding: "1px 5px", borderRadius: 4, border: `1px solid ${/apple/.test(t) ? C.apple : C.line}`, background: C.surface }}>{t.trim()}</span>
        ))}
      </span>
    ),
  },
  {
    id: "vectors", name: "Vectors", href: "#/embeddings", step: "Words as points in space",
    say: "Each token becomes a long list of numbers, its embedding. Similar meanings get similar lists, but “apple” starts out ambiguous.",
    mini: () => (
      <span style={{ display: "inline-flex", gap: 5 }} aria-hidden="true">
        {VECS.map((v, k) => (
          <span key={k} style={{ display: "inline-flex", flexDirection: "column", gap: 1 }}>
            {v.map((x, j) => <i key={j} style={{ display: "block", width: 9, height: 3, background: x >= 0 ? C.violet : C.amber, opacity: 0.25 + 0.75 * Math.abs(x) }} />)}
          </span>
        ))}
      </span>
    ),
  },
  {
    id: "layers", name: "Layers × N", href: "#/attention", step: "Attention",
    say: "Dozens of identical blocks. In each, attention lets “apple” read “baked”, and an MLP works on what it found. By the top, apple’s vector leans firmly to the fruit sense.",
    mini: () => (
      <span style={{ fontFamily: FONT.mono, fontSize: 12, color: C.ink2 }}>
        attention + MLP <span style={{ color: C.muted }}>× 32</span>
      </span>
    ),
  },
  {
    id: "probs", name: "Probabilities", href: "#/generation", step: "One token at a time",
    say: "The last position’s vector is scored against every token in the vocabulary, and softmax turns the scores into probabilities.",
    mini: () => (
      <span style={{ display: "inline-flex", flexDirection: "column", gap: 2, width: 96 }} aria-hidden="true">
        {PROBS.map(([t, p]) => (
          <span key={t} style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <i style={{ display: "block", height: 5, width: `${p * 100}%`, background: t === "pie" ? C.fruit : C.ink2, opacity: t === "pie" ? 0.9 : 0.45, borderRadius: 2 }} />
          </span>
        ))}
      </span>
    ),
  },
  {
    id: "pick", name: "Pick one", href: "#/sampling", step: "Choosing the next token",
    say: "Take the most likely token, or roll weighted dice. Temperature and top-p decide how adventurous the dice are.",
    mini: () => <span style={{ fontFamily: FONT.mono, fontSize: 12, padding: "1px 6px", borderRadius: 4, background: C.fruitTint, border: `1px solid ${C.fruit}` }}>pie</span>,
  },
  {
    id: "append", name: "Append & repeat", href: "#/context-window", step: "How much it can see",
    say: "The new token joins the text and the whole trip runs again for the next one, until the model picks an end token. Earlier work is cached so it is not redone.",
    mini: () => <span style={{ fontFamily: FONT.serif, fontSize: 15 }}>I baked an apple <b style={{ color: C.fruit }}>pie</b> ↺</span>,
  },
];

export function TripTab() {
  const [sel, setSel] = useState("text");
  return (
    <div className="stack" style={{ gap: 10 }}>
      <Caption>One pass of the model produces one token. Tap a stage.</Caption>
      <ol style={{ listStyle: "none", margin: 0, padding: 0, display: "flex", flexDirection: "column", gap: 0 }} aria-label="From prompt to next token">
        {STAGES.map((s, k) => {
          const on = sel === s.id;
          return (
            <li key={s.id}>
              <button type="button" aria-expanded={on} onClick={() => setSel(on ? null : s.id)}
                style={{ width: "100%", display: "flex", alignItems: "center", gap: 10, minHeight: 44, padding: "6px 10px", textAlign: "left", cursor: "pointer", font: "inherit", color: C.ink,
                  background: on ? C.surface2 : C.surface, border: `1px solid ${on ? C.ink2 : C.line}`, borderRadius: 8 }}>
                <span style={{ fontFamily: FONT.mono, fontSize: 11.5, color: C.muted, width: 16, flex: "0 0 auto" }}>{k + 1}</span>
                <span style={{ fontSize: 14.5, fontWeight: on ? 700 : 600, flex: "1 1 auto", minWidth: 0 }}>{s.name}</span>
                <span style={{ flex: "0 1 auto", minWidth: 0, display: "flex", justifyContent: "flex-end" }}>{s.mini()}</span>
              </button>
              {on && (
                <div style={{ padding: "8px 12px 4px 36px", fontSize: 14.5, lineHeight: 1.5, color: C.ink2 }}>
                  {s.say}{" "}
                  <span className="caption"><a href={s.href} style={LINK}>More: {s.step} →</a></span>
                </div>
              )}
              {k < STAGES.length - 1 && (
                <div aria-hidden="true" style={{ textAlign: "center", color: C.muted, fontSize: 12, lineHeight: "14px", height: 14 }}>↓</div>
              )}
            </li>
          );
        })}
      </ol>
      <Caption>A big model repeats this whole trip for every token it writes: a 500-token answer is 500 passes. Layer count and vectors are illustrative.</Caption>
    </div>
  );
}

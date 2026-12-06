// Shared bits for the tools and retrieval steps: a rough tokeniser and a
// "context window as one token stream" renderer, coloured by who wrote it.
import { C } from "../../theme.js";

/** Rough GPT-style split: special markers, words with their leading space, digits, punctuation. */
export function toks(s) {
  return s.match(/\s*<\|[a-z_]+\|>|\s*<\/?tool_call>|\s*[A-Za-z]+|\s*\d{1,3}|\s*[^\sA-Za-z\d]/g) || [];
}
export const countToks = (s) => toks(s).length;

/** Who wrote each part of the context. */
export const WHO = {
  sys: { label: "app / system", color: C.violet, tint: C.violetTint },
  user: { label: "you", color: C.apple, tint: C.appleTint },
  model: { label: "model", color: C.tech, tint: C.techTint },
  tool: { label: "tool result", color: C.amber, tint: C.amberTint },
};
export const WHO_ORDER = ["sys", "user", "model", "tool"];

/**
 * The context window as one flowing token stream.
 * segments: [{ who, text }]; reveal: how many tokens of the LAST `fresh` segments to show (null = all).
 */
export function Stream({ segments, shown, ariaLabel, minHeight }) {
  // flatten to tokens with their author
  const all = [];
  segments.forEach((s, si) => toks(s.text).forEach((t) => all.push({ t, who: s.who, si })));
  const vis = shown == null ? all : all.slice(0, shown);
  return (
    <div role="log" aria-label={ariaLabel} style={{
      fontFamily: "var(--font-mono)", fontSize: 12.5, lineHeight: 1.85, color: C.ink, whiteSpace: "pre-wrap",
      overflowWrap: "anywhere", background: C.surface, border: `1px solid ${C.line}`, borderRadius: 8, padding: "8px 10px", minHeight,
    }}>
      {vis.map((x, i) => {
        const special = /^<(\||\/?tool_call)/.test(x.t.trim());
        const w = WHO[x.who];
        return (
          <span key={i} style={{
              background: w.tint, borderBottom: `2px solid ${special ? w.color : "transparent"}`, borderRight: `1px solid ${C.surface}`,
              fontWeight: special ? 700 : 400, color: special ? w.color : C.ink, padding: "1px 0", boxDecorationBreak: "clone", WebkitBoxDecorationBreak: "clone",
          }}>{x.t}</span>
        );
      })}
      {shown != null && shown < all.length && <span aria-hidden="true" style={{ color: C.muted }}>▍</span>}
    </div>
  );
}

/** Horizontal stacked bar of token counts per author. */
export function TokenBar({ segments, shown, max }) {
  const counts = { sys: 0, user: 0, model: 0, tool: 0 };
  let left = shown == null ? Infinity : shown;
  for (const s of segments) {
    const n = Math.min(countToks(s.text), left);
    counts[s.who] += n; left -= n;
  }
  const total = WHO_ORDER.reduce((a, k) => a + counts[k], 0);
  const scale = Math.max(max || total, 1);
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted, gap: 8, flexWrap: "wrap" }}>
        <span>context so far</span>
        <b style={{ color: C.ink }}>≈ {total} tokens</b>
      </div>
      <div style={{ display: "flex", height: 10, borderRadius: 5, background: C.line2, overflow: "hidden" }} role="img"
        aria-label={WHO_ORDER.map((k) => `${WHO[k].label}: ${counts[k]} tokens`).join(", ")}>
        {WHO_ORDER.map((k) => <div key={k} style={{ width: `${(counts[k] / scale) * 100}%`, background: WHO[k].color, transition: "width 0.2s" }} />)}
      </div>
      <div className="legend">
        {WHO_ORDER.map((k) => <span key={k}><i style={{ background: WHO[k].color }} />{WHO[k].label} {counts[k]}</span>)}
      </div>
    </div>
  );
}

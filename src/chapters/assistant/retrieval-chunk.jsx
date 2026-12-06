// Retrieval, tab 1: chunking strategies on a short mixed fruit/company document.
// Each sentence has a small illustrative "meaning" vector; a chunk's embedding
// is the token-weighted mix of what it contains, scored against a fixed question.
import { useState } from "react";
import { C } from "../../theme.js";
import { Slider, Segmented, Caption, useTip } from "../../ui/index.js";
import { useElementWidth } from "../../lib/hooks.js";
import { toks } from "./tools-stream.jsx";

// dims: growing, cooking, firm-for-baking, company, shares
const DOC = [
  { kind: "h", sec: 0, text: "Apples: a short guide", v: [0.3, 0.3, 0.2, 0.3, 0] },
  { kind: "h", sec: 1, text: "Growing", v: [1, 0, 0, 0, 0] },
  { kind: "s", sec: 1, text: "Apple trees are grown from grafts, not seeds, so every Bramley tree is a clone of one original.", v: [0.9, 0.15, 0, 0, 0] },
  { kind: "s", sec: 1, text: " They are pruned in winter and need a second variety nearby to pollinate them.", v: [1, 0, 0, 0, 0] },
  { kind: "h", sec: 2, text: "Cooking", v: [0, 1, 0.2, 0, 0] },
  { kind: "s", sec: 2, text: "Cooking apples are sharper and softer than eating apples.", v: [0.1, 1, 0.1, 0, 0] },
  { kind: "s", sec: 2, text: " For a pie that keeps its shape, choose a firm variety.", v: [0, 0.6, 1, 0, 0], answer: true },
  { kind: "s", sec: 2, text: " Granny Smith and Braeburn stay firm when baked, while Bramley collapses into a fluffy filling.", v: [0, 0.5, 0.9, 0, 0], answer: true },
  { kind: "s", sec: 2, text: " Many cooks mix a firm apple with a Bramley for bite and sharpness.", v: [0, 0.8, 0.5, 0, 0] },
  { kind: "h", sec: 3, text: "The company", v: [0, 0, 0, 1, 0.2] },
  { kind: "s", sec: 3, text: "Apple Inc. was founded in 1976 and makes the iPhone and the Mac.", v: [0, 0, 0, 1, 0.1] },
  { kind: "s", sec: 3, text: " Its shares trade on the Nasdaq under the ticker AAPL.", v: [0, 0, 0, 0.4, 1] },
  { kind: "s", sec: 3, text: " Steve Jobs reportedly chose the name after a visit to an apple farm.", v: [0.3, 0, 0, 0.9, 0] },
];
export const QUESTION = "Which apple keeps its shape in a pie?";
const QV = [0, 0.5, 1, 0, 0];

const norm = (v) => { const n = Math.hypot(...v) || 1; return v.map((x) => x / n); };
const cos = (a, b) => { const na = norm(a), nb = norm(b); return na.reduce((s, x, i) => s + x * nb[i], 0); };
DOC.forEach((u) => { u.nv = norm(u.v); });

// global token list
const TOK = [];
DOC.forEach((u, ui) => { u.start = TOK.length; toks(u.text).forEach((t) => TOK.push({ t, ui })); u.end = TOK.length; });
const N_TOK = TOK.length;
const ANSWER_UNITS = DOC.map((u, i) => (u.answer ? i : -1)).filter((i) => i >= 0);

const chunkText = (a, b) => TOK.slice(a, b).map((x, i) => (i > 0 && x.ui !== TOK[a + i - 1].ui && !/^\s/.test(x.t) ? " " : "") + x.t).join("").trim();

function chunkFixed(size, overlap) {
  const out = [], step = Math.max(1, size - overlap);
  for (let s = 0; s < N_TOK; s += step) { out.push([s, Math.min(N_TOK, s + size)]); if (s + size >= N_TOK) break; }
  return out;
}
function chunkParagraph(max) {
  // one chunk per section (heading + its sentences); split at sentences, then tokens, if too long
  const out = [];
  let cur = null;
  const flush = () => { if (cur) out.push(cur); cur = null; };
  DOC.forEach((u, i) => {
    if (u.kind === "h" && (i === 0 || DOC[i - 1].kind !== "h")) flush();
    const len = u.end - u.start;
    if (len > max) { flush(); for (let s = u.start; s < u.end; s += max) out.push([s, Math.min(u.end, s + max)]); return; }
    if (cur && u.end - cur[0] > max) flush();
    cur = cur ? [cur[0], u.end] : [u.start, u.end];
  });
  flush();
  return out;
}
const SIMS = DOC.map((u, i) => (i === 0 ? null : cos(DOC[i - 1].v, u.v)));
function chunkSemantic(th) {
  const out = [];
  let s = 0;
  DOC.forEach((u, i) => { if (i > 0 && SIMS[i] < th) { out.push([s, u.start]); s = u.start; } });
  out.push([s, N_TOK]);
  return out;
}

function analyse(ranges, contextual) {
  return ranges.map(([a, b], ci) => {
    const v = [0, 0, 0, 0, 0];
    const secCount = {};
    for (let i = a; i < b; i++) { const u = DOC[TOK[i].ui]; u.nv.forEach((x, d) => { v[d] += x; }); secCount[u.sec] = (secCount[u.sec] || 0) + 1; }
    const sec = +Object.entries(secCount).sort((x, y) => y[1] - x[1])[0][0];
    const heading = sec === 0 ? DOC[0].text : `${DOC[0].text} › ${DOC.find((u) => u.kind === "h" && u.sec === sec).text}`;
    const prefix = contextual ? `${heading}: ` : "";
    const nPrefix = toks(prefix).length;
    if (contextual) { const hv = sec === 0 ? DOC[0].nv : DOC.find((u) => u.kind === "h" && u.sec === sec).nv; hv.forEach((x, d) => { v[d] += x * nPrefix; }); }
    const covered = ANSWER_UNITS.map((ui) => Math.max(0, Math.min(b, DOC[ui].end) - Math.max(a, DOC[ui].start)) / (DOC[ui].end - DOC[ui].start));
    return { ci, a, b, prefix, tokens: b - a + nPrefix, score: cos(v, QV), covered };
  });
}

const STRATS = [
  { value: "fixed", label: "Fixed size" },
  { value: "para", label: "By section" },
  { value: "sem", label: "Semantic" },
];

export function ChunkPanel() {
  const [strat, setStrat] = useState("fixed");
  const [size, setSize] = useState(24);
  const [overlap, setOverlap] = useState(0);
  const [maxSec, setMaxSec] = useState(48);
  const [th, setTh] = useState(0.7);
  const [ctx, setCtx] = useState(false);
  const [attachSize, width] = useElementWidth(560);
  const { ref: attachTip, on: tipOn, node: tipNode } = useTip();

  const ov = Math.min(overlap, Math.floor(size / 2));
  const ranges = strat === "fixed" ? chunkFixed(size, ov) : strat === "para" ? chunkParagraph(maxSec) : chunkSemantic(th);
  const chunks = analyse(ranges, ctx);
  const ranked = [...chunks].sort((x, y) => y.score - x.score);
  const best = ranked[0];
  const top3 = ranked.slice(0, 3).reduce((s, c) => s + c.tokens, 0);
  const whole = best.covered.every((c) => c >= 1);
  const part = best.covered.some((c) => c > 0);
  const verdict = whole
    ? { color: C.good, text: "Whole answer in the top chunk." }
    : part
      ? { color: C.amber, text: "Answer cut in half: the top chunk holds only part of it." }
      : { color: C.bad, text: "Wrong chunk: the answer is somewhere else." };
  // which chunks each token belongs to
  const member = TOK.map(() => []);
  chunks.forEach((c) => { for (let i = c.a; i < c.b; i++) member[i].push(c.ci); });
  const starts = new Map(chunks.map((c) => [c.a, c.ci]));

  const tokSpan = (i) => {
    const m = member[i];
    const inBest = m.includes(best.ci);
    const tint = (ci) => (ci % 2 ? C.amberTint : C.violetTint);
    const bg = inBest ? C.appleTint : m.length > 1 ? `repeating-linear-gradient(135deg, ${tint(m[0])} 0 4px, ${tint(m[1])} 4px 8px)` : tint(m[0]);
    const u = DOC[TOK[i].ui];
    return (
      <span key={i}>
        {starts.has(i) && (
          <span aria-hidden="true" style={{ fontFamily: "var(--font-mono)", fontSize: 11, fontWeight: 700, color: starts.get(i) === best.ci ? C.apple : C.muted, margin: "0 2px", whiteSpace: "nowrap" }}>│{starts.get(i) + 1}</span>
        )}
        <span style={{
          background: bg, borderBottom: inBest ? `2px solid ${C.apple}` : "2px solid transparent", boxDecorationBreak: "clone", WebkitBoxDecorationBreak: "clone",
          textDecoration: u.answer ? "underline dotted" : "none", textUnderlineOffset: 3,
        }}>{TOK[i].t}</span>
      </span>
    );
  };

  // score strip
  const H = 64, left = 26, n = chunks.length, slot = (width - left) / n, bw = Math.max(3, Math.min(22, slot - 3));

  return (
    <div className="stack" style={{ gap: 12 }}>
      <Segmented ariaLabel="Chunking strategy" value={strat} onChange={setStrat} options={STRATS} />
      <div className="row" style={{ gap: 14, alignItems: "flex-end" }}>
        {strat === "fixed" && (<>
          <div style={{ flex: "1 1 150px" }}><Slider label="chunk size" value={size} min={12} max={96} step={4} onChange={setSize} color={C.violet} format={(v) => `${v} tok`} /></div>
          <div style={{ flex: "1 1 150px" }}><Slider label="overlap" value={ov} min={0} max={24} step={4} onChange={setOverlap} color={C.violet} format={(v) => `${v} tok`} /></div>
        </>)}
        {strat === "para" && (
          <div style={{ flex: "1 1 200px" }}><Slider label="max chunk size" value={maxSec} min={12} max={96} step={4} onChange={setMaxSec} color={C.violet} format={(v) => `${v} tok`} /></div>
        )}
        {strat === "sem" && (
          <div style={{ flex: "1 1 200px" }}><Slider label="split when neighbours' similarity <" value={th} min={0.3} max={0.95} step={0.05} onChange={setTh} color={C.violet} format={(v) => v.toFixed(2)} /></div>
        )}
        <div className="row" style={{ gap: 8 }}>
          <span className="label">title in chunk</span>
          <Segmented ariaLabel="Add document title and heading to each chunk" value={ctx} onChange={setCtx} options={[{ value: false, label: "No" }, { value: true, label: "Yes" }]} />
        </div>
      </div>

      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.ink2 }}>Question: <b style={{ color: C.ink }}>{QUESTION}</b></div>

      <div role="document" aria-label={`The document cut into ${chunks.length} chunks`} style={{
        fontSize: 14, lineHeight: 1.75, background: C.surface, border: `1px solid ${C.line}`, borderRadius: 8, padding: "8px 10px", color: C.ink, overflowWrap: "anywhere",
      }}>
        {[0, 1, 2, 3].map((sec) => {
          const units = DOC.map((u, i) => [u, i]).filter(([u]) => u.sec === sec);
          return (
            <div key={sec} style={{ marginBottom: sec < 3 ? 6 : 0 }}>
              {units.filter(([u]) => u.kind === "h").map(([u, i]) => (
                <div key={i} style={{ fontWeight: 700, fontFamily: "var(--font-serif)", fontSize: sec === 0 ? 16 : 14.5 }}>
                  {Array.from({ length: u.end - u.start }, (_, k) => tokSpan(u.start + k))}
                </div>
              ))}
              {units.some(([u]) => u.kind === "s") && (
                <div>{units.filter(([u]) => u.kind === "s").map(([u]) => Array.from({ length: u.end - u.start }, (_, k) => tokSpan(u.start + k)))}</div>
              )}
            </div>
          );
        })}
      </div>

      <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}>
        <div style={{ position: "relative" }} ref={attachTip}>
          <svg width={width} height={H + 18} style={{ display: "block" }} role="img" aria-label={`Similarity of each chunk to the question; chunk ${best.ci + 1} scores highest at ${best.score.toFixed(2)}`}>
            <text x={0} y={11} fontSize={11} fill={C.muted}>similarity to the question, per chunk</text>
            {[0, 1].map((g) => (
              <g key={g}>
                <line x1={left - 2} x2={width} y1={16 + (H - 16) * (1 - g)} y2={16 + (H - 16) * (1 - g)} stroke={C.line2} />
                <text x={left - 6} y={16 + (H - 16) * (1 - g) + 4} fontSize={11} fill={C.muted} textAnchor="end">{g}</text>
              </g>
            ))}
            {chunks.map((c) => {
              const x = left + c.ci * slot + (slot - bw) / 2, h = Math.max(1, c.score) * (H - 16);
              const on = c.ci === best.ci;
              return (
                <g key={c.ci} {...tipOn(`chunk ${c.ci + 1}: similarity ${c.score.toFixed(2)} · ${c.tokens} tokens`)}>
                  <rect x={left + c.ci * slot} y={12} width={slot} height={H + 6} fill="transparent" />
                  <rect x={x} y={H - h} width={bw} height={h} rx={2} fill={on ? C.apple : C.line} />
                  {(n <= 16 || on) && <text x={x + bw / 2} y={H + 14} fontSize={11} fill={on ? C.ink : C.muted} textAnchor="middle" fontWeight={on ? 700 : 400}>{c.ci + 1}</text>}
                </g>
              );
            })}
          </svg>
          {tipNode}
        </div>
      </div>

      <div style={{ borderLeft: `3px solid ${verdict.color}`, background: C.surface2, borderRadius: "0 8px 8px 0", padding: "8px 12px" }} aria-live="polite">
        <div style={{ fontWeight: 700, fontSize: 14, color: C.ink }}>{verdict.text}</div>
        <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.ink2, marginTop: 4, lineHeight: 1.5 }}>
          top chunk #{best.ci + 1}: {best.prefix && <i style={{ color: C.muted }}>{best.prefix}</i>}
          {chunkText(best.a, best.b)}
        </div>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 8, fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted }}>
        <div>chunks<br /><b style={{ color: C.ink, fontSize: 14 }}>{chunks.length}</b></div>
        <div>top score<br /><b style={{ color: C.ink, fontSize: 14 }}>{best.score.toFixed(2)}</b></div>
        <div>top 3 in prompt<br /><b style={{ color: C.ink, fontSize: 14 }}>{top3} tok</b></div>
      </div>
      <Caption>
        Shading alternates per chunk; stripes = overlap; red underline = the chunk that best matches the question; dotted underline = the two sentences that answer it. Sentence meanings are illustrative; token counts are rough.
      </Caption>
    </div>
  );
}

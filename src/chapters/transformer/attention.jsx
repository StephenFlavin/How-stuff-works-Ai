import { useMemo, useState } from "react";
import { C } from "../../theme.js";
import { Term, Segmented, Caption, Label, Legend, useTip, Button } from "../../ui/index.js";
import { softmax, clamp } from "../../lib/math.js";
import { useAnimationFrame, useReducedMotion } from "../../lib/hooks.js";

export const meta = {
  title: "Attention: how context gets in",
  lede: "Each token looks back at earlier ones and pulls in what's relevant.",
  layout: "split",
};

// ---------------------------------------------------------------------------
// Toy model. Every token has a few hand-set features. Each head builds a small
// query and key vector (d_k = 4) from them, and the weights are then computed
// for real: score = q·k / √d_k  →  causal mask  →  softmax.
// ---------------------------------------------------------------------------
const DK = 4;
const SENTENCES = {
  tech: {
    label: "my new laptop has an Apple chip inside", color: "tech",
    toks: [
      { t: "my", fn: 1 }, { t: "new", tech: 0.6 }, { t: "laptop", tech: 3 }, { t: "has", fn: 1 }, { t: "an", fn: 1 },
      { t: "Apple", tech: 0.8, fruit: 0.8, apple: true }, { t: "chip", tech: 3 }, { t: "inside", fn: 0.6, tech: 0.3 },
    ],
  },
  fruit: {
    label: "she sliced a ripe juicy apple in half", color: "fruit",
    toks: [
      { t: "she", fn: 1 }, { t: "sliced", fruit: 1.8 }, { t: "a", fn: 1 }, { t: "ripe", fruit: 3 }, { t: "juicy", fruit: 2.6 },
      { t: "apple", tech: 0.8, fruit: 0.8, apple: true }, { t: "in", fn: 1 }, { t: "half", fruit: 0.4, fn: 0.3 },
    ],
  },
};
const APPLE = 5;
const PHI = 1.2; // angle per position used by the previous-token head

const HEADS = {
  topic: {
    label: "topic", short: "Topic head",
    about: "Every query asks “what is this text about?”; keys of content words answer loudly. This is the head that tells apple which meaning it has.",
    q: (x) => { const a = x.fn ? 0.9 : 1.7; return [a, a, 0, 0]; },
    k: (x) => [x.tech || 0, x.fruit || 0, 0, 0],
  },
  prev: {
    label: "previous token", short: "Previous-token head",
    about: "Uses position (via rotation, as on the last step): each query points at position i − 1, so every token looks at its left neighbour. Handy for phrases like “an Apple”.",
    q: (x, i) => [8 * Math.cos((i - 1) * PHI), 8 * Math.sin((i - 1) * PHI), 0, 0],
    k: (x, j) => [Math.cos(j * PHI), Math.sin(j * PHI), 0, 0],
  },
  sink: {
    label: "first token (sink)", short: "Attention-sink head",
    about: "Most of the weight parks on the very first token, which carries little information. Heads learn this as a “do nothing” option, since softmax weights must add up to 100% somewhere.",
    q: (x) => [0, 0, 6, x.fn ? 0.2 : 0.5],
    k: (x, j) => [0, 0, j === 0 ? 1 : 0, (x.tech || 0) + (x.fruit || 0) > 1 ? 0.6 : 0],
  },
};

function computeHead(toks, head) {
  const H = HEADS[head];
  const qs = toks.map((x, i) => H.q(x, i));
  const ks = toks.map((x, j) => H.k(x, j));
  const raw = qs.map((q) => ks.map((k) => q.reduce((s, v, d) => s + v * k[d], 0)));
  const scaled = raw.map((r) => r.map((v) => v / Math.sqrt(DK)));
  const w = scaled.map((r, i) => {
    const p = softmax(r.slice(0, i + 1));
    return r.map((_, j) => (j <= i ? p[j] : 0));
  });
  return { raw, scaled, w };
}

// Value vectors: [tech, fruit, grammar] - what each token hands over.
const valueOf = (x) => [x.tech || 0, x.fruit || 0, (x.fn || 0) * 1.2 + 0.2];
const VDIMS = [
  { key: "tech", label: "computer", color: C.tech },
  { key: "fruit", label: "fruit", color: C.fruit },
  { key: "gram", label: "grammar", color: C.muted },
];

// ---------------------------------------------------------------------------

export function Body() {
  return (
    <>
      <p>
        This is how <b style={{ color: C.apple }}>apple</b> finds out which apple it is. Each token makes
        three vectors: a <Term k="query">query</Term> (what am I looking for?), a{" "}
        <Term k="key">key</Term> (what do I offer?) and a <Term k="value">value</Term> (what I hand
        over if picked).
      </p>
      <p>
        A token&rsquo;s query is scored against every earlier token&rsquo;s key, the scores go through{" "}
        <Term k="softmax">softmax</Term> to become weights that add up to 100%, and the token takes
        that weighted blend of values. Its row in the grid is literally <b>where its new meaning comes
        from</b>.
      </p>
      <p>
        The <Term k="causal mask">causal mask</Term> blanks the upper triangle: a token can only look
        back, never ahead. That&rsquo;s why both sentences put the clue (<i>laptop</i>, <i>ripe</i>){" "}
        <b>before</b> apple. The word <i>chip</i> after it can&rsquo;t help apple here; it only helps
        tokens that come later.
      </p>
      <p>
        One pattern isn&rsquo;t enough, so each layer runs many <Term k="attention head">heads</Term>{" "}
        side by side, each with its own query and key weights. Switch heads: one tracks topic, one just
        looks at the previous word, one parks on the first token. Their outputs are joined and added
        back to the token&rsquo;s vector.
      </p>
      <p className="aside">
        Score = q·k / √d<sub>k</sub> (dividing by √d<sub>k</sub> keeps softmax from saturating as
        vectors get longer). The vectors here are tiny and hand-designed so you can follow them; real
        heads learn theirs, use 64 to 128 dimensions, and number in the dozens per layer.
      </p>
    </>
  );
}

// ---------------------------------------------------------------------------

function Heatmap({ toks, res, focus, setFocus, hoverCell, setHoverCell }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const n = toks.length;
  const cell = 38, L = 64, T = 62;
  const W = L + n * cell + 4, H = T + n * cell + 4;
  return (
    <div ref={tipEl} style={{ position: "relative" }} onPointerLeave={() => setHoverCell(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxWidth: 420, margin: "0 auto" }}>
        <text x={L + (n * cell) / 2} y={11} textAnchor="middle" fontSize={10} fill={C.muted}>keys: looked at →</text>
        {toks.map((x, j) => (
          <text key={j} x={L + j * cell + cell / 2} y={T - 8} fontSize={11} fill={x.apple ? C.apple : C.ink2} fontWeight={x.apple ? 700 : 400}
            transform={`rotate(-40 ${L + j * cell + cell / 2} ${T - 8})`}>{x.t}</text>
        ))}
        {res.w.map((row, i) => {
          const isFocus = i === focus;
          return (
            <g key={i}>
              <text x={L - 8} y={T + i * cell + cell / 2 + 4} textAnchor="end" fontSize={11.5} style={{ cursor: "pointer" }}
                fill={toks[i].apple ? C.apple : isFocus ? C.ink : C.ink2} fontWeight={isFocus || toks[i].apple ? 700 : 400}
                onPointerEnter={() => setFocus(i)} onClick={() => setFocus(i)}>{toks[i].t}</text>
              {row.map((w, j) => {
                const masked = j > i;
                const cx = L + j * cell, cy = T + i * cell;
                const hov = hoverCell && hoverCell[0] === i && hoverCell[1] === j;
                const tipContent = masked
                  ? <>{toks[i].t} → {toks[j].t}: masked (future token)</>
                  : <>{toks[i].t} → {toks[j].t} · q·k {res.raw[i][j].toFixed(2)} ÷ √{DK} = {res.scaled[i][j].toFixed(2)} · softmax <b>{(w * 100).toFixed(0)}%</b></>;
                return (
                  <g key={j} {...tipOn(tipContent)} onPointerEnter={(e) => { tipOn(tipContent).onPointerEnter(e); setHoverCell([i, j]); setFocus(i); }}
                    style={{ cursor: "pointer" }}>
                    <rect x={cx + 1} y={cy + 1} width={cell - 2} height={cell - 2} rx={4}
                      fill={masked ? C.surface2 : C.violet} fillOpacity={masked ? 1 : 0.06 + 0.94 * Math.sqrt(w)}
                      stroke={hov ? C.amber : "none"} strokeWidth={2} />
                    {masked
                      ? <text x={cx + cell / 2} y={cy + cell / 2 + 4} textAnchor="middle" fontSize={11} fill={C.line}>×</text>
                      : w >= 0.08 && <text x={cx + cell / 2} y={cy + cell / 2 + 4} textAnchor="middle" fontSize={10.5}
                          fill={w > 0.3 ? C.surface : C.ink} fontWeight={600}>{Math.round(w * 100)}</text>}
                  </g>
                );
              })}
              {isFocus && <rect x={L - 1} y={T + i * cell} width={(i + 1) * cell + 2} height={cell} rx={6} fill="none"
                stroke={toks[i].apple ? C.apple : C.ink2} strokeWidth={2} pointerEvents="none" />}
            </g>
          );
        })}
      </svg>
      {tipNode}
    </div>
  );
}

function RowBars({ toks, row, scores, i }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const max = Math.max(...row.slice(0, i + 1));
  return (
    <div ref={tipEl} style={{ position: "relative" }} className="stack">
      <div style={{ display: "grid", gridTemplateColumns: "auto 1fr auto", gap: "5px 8px", alignItems: "center" }}>
        {toks.slice(0, i + 1).map((x, j) => (
          <div key={j} style={{ display: "contents" }}>
            <span style={{ fontFamily: "var(--font-serif)", fontSize: 14, textAlign: "right", color: C.ink, fontWeight: j === i ? 700 : 400 }}>
              {x.t}{j === i && <span className="caption"> (self)</span>}
            </span>
            <div style={{ height: 12, background: C.line2, borderRadius: 6 }}
              {...tipOn(<>{toks[i].t} → {x.t}: score {scores[j].toFixed(2)} → <b>{(row[j] * 100).toFixed(1)}%</b></>)}>
              <div style={{ width: `${row[j] * 100}%`, height: "100%", background: row[j] === max ? C.violet : C.violet, opacity: row[j] === max ? 1 : 0.55,
                borderRadius: 6, transition: "width 0.35s" }} />
            </div>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.ink, minWidth: 34, textAlign: "right" }}>{Math.round(row[j] * 100)}%</span>
          </div>
        ))}
      </div>
      {i < toks.length - 1 && (
        <div className="caption">{toks.slice(i + 1).map((x) => x.t).join(", ")}: masked, not visible yet</div>
      )}
      {tipNode}
    </div>
  );
}

/** Animated blend: each earlier token's value vector is scaled by its weight and stacked into the output. */
function Blend({ toks, row, i, reduced }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const n = i + 1;
  const [prog, setProg] = useState(reduced ? n : 0);
  useAnimationFrame((dt) => setProg((p) => clamp(p + Math.max(0, dt) * 2.2, 0, n)), !reduced && prog < n);
  const contribs = toks.slice(0, n).map((x, j) => valueOf(x).map((v) => v * row[j] * Math.max(0, Math.min(1, prog - j))));
  const totals = VDIMS.map((_, d) => contribs.reduce((s, c) => s + c[d], 0));
  const scale = 3.2;
  const active = Math.min(n - 1, Math.floor(prog));
  const lead = totals[0] > totals[1] * 1.2 ? "computer" : totals[1] > totals[0] * 1.2 ? "fruit" : null;
  return (
    <div ref={tipEl} style={{ position: "relative" }} className="stack">
      <div className="caption">
        {prog < n ? <>adding <b style={{ color: C.ink }}>{Math.round(row[active] * 100)}% × value of “{toks[active].t}”</b></> : <>output = Σ weight × value</>}
      </div>
      {VDIMS.map((dim, d) => {
        let acc = 0;
        return (
          <div key={dim.key} style={{ display: "grid", gridTemplateColumns: "72px 1fr 40px", gap: 8, alignItems: "center" }}>
            <span className="caption" style={{ textAlign: "right" }}>{dim.label}</span>
            <div style={{ position: "relative", height: 16, background: C.line2, borderRadius: 8, overflow: "hidden" }}>
              {contribs.map((c, j) => {
                const wpx = (c[d] / scale) * 100;
                const left = (acc / scale) * 100;
                acc += c[d];
                if (wpx <= 0.05) return null;
                return (
                  <div key={j} {...tipOn(<>{toks[j].t}: {Math.round(row[j] * 100)}% × {valueOf(toks[j])[d].toFixed(1)} = {(row[j] * valueOf(toks[j])[d]).toFixed(2)}</>)}
                    style={{ position: "absolute", left: `${left}%`, width: `${Math.min(100 - left, wpx)}%`, top: 0, bottom: 0,
                      background: dim.color, opacity: j === active && prog < n ? 1 : 0.8, borderRight: `2px solid ${C.surface}` }} />
                );
              })}
            </div>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.ink }}>{totals[d].toFixed(2)}</span>
          </div>
        );
      })}
      {tipNode}
      {prog >= n && toks[i].apple && (
        <div className="caption" style={{ color: C.ink2 }}>
          {lead ? <>→ this head pushes apple toward <b style={{ color: lead === "computer" ? C.tech : C.fruit }}>{lead}</b></> : <>→ this head adds little meaning; it mostly passes on grammar</>}
        </div>
      )}
    </div>
  );
}

export function Visual() {
  const reduced = useReducedMotion();
  const [sent, setSent] = useState("tech");
  const [head, setHead] = useState("topic");
  const [focus, setFocus] = useState(APPLE);
  const [hoverCell, setHoverCell] = useState(null);
  const [replay, setReplay] = useState(0);
  const S = SENTENCES[sent];
  const res = useMemo(() => computeHead(S.toks, head), [S, head]);
  const row = res.w[focus];
  const ftok = S.toks[focus];
  const top = row.map((w, j) => [w, j]).filter(([, j]) => j <= focus).sort((a, b) => b[0] - a[0])[0];

  return (
    <div className="stack" style={{ gap: 16 }}>
      <div className="stack" style={{ gap: 8 }}>
        <Segmented ariaLabel="Sentence" value={sent} onChange={(v) => { setSent(v); setFocus(APPLE); }}
          options={Object.entries(SENTENCES).map(([k, s]) => ({ value: k, label: `“${s.label}”` }))} />
        <div className="row" style={{ gap: 8 }}>
          <Label>head</Label>
          <Segmented ariaLabel="Attention head" value={head} onChange={setHead}
            options={Object.entries(HEADS).map(([k, h]) => ({ value: k, label: h.label }))} />
        </div>
        <div className="caption" style={{ color: C.ink2, minHeight: 34 }}>{HEADS[head].about}</div>
      </div>

      <Heatmap toks={S.toks} res={res} focus={focus} setFocus={setFocus} hoverCell={hoverCell} setHoverCell={setHoverCell} />
      <Caption center>rows = the token doing the looking (its query) · cells = weight % · × = masked future · hover any row or cell</Caption>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: 18 }}>
        <div className="stack" style={{ gap: 8 }}>
          <Label>
            <span style={{ color: ftok.apple ? C.apple : C.ink, fontWeight: 700 }}>{ftok.t}</span>&rsquo;s row = where its meaning comes from
          </Label>
          <RowBars toks={S.toks} row={row} scores={res.scaled[focus]} i={focus} />
          <div className="caption">
            biggest share: <b style={{ color: C.ink }}>{S.toks[top[1]].t}</b> ({Math.round(top[0] * 100)}%)
            {focus !== APPLE && <> · <button className="btn secondary small" style={{ padding: "1px 8px", fontSize: 11 }} onClick={() => setFocus(APPLE)}>back to apple</button></>}
          </div>
        </div>
        <div className="stack" style={{ gap: 8 }}>
          <div className="row" style={{ justifyContent: "space-between" }}>
            <Label>blending the values</Label>
            <Button variant="secondary" small onClick={() => setReplay((r) => r + 1)}>↻ replay</Button>
          </div>
          <Blend key={`${sent}-${head}-${focus}-${replay}`} toks={S.toks} row={row} i={focus} reduced={reduced} />
          <Legend items={VDIMS.map((d) => ({ label: d.label, color: d.color }))} />
        </div>
      </div>
      <Caption>
        Toy numbers: hand-set 4-number queries and keys per head, 3-number values. The weights are
        computed (q·k/√4, mask, softmax), not drawn by hand.
      </Caption>
    </div>
  );
}

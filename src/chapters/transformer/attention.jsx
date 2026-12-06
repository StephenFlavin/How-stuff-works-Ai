import { useMemo, useState } from "react";
import { C } from "../../theme.js";
import { Term, Segmented, Caption, Label, Legend, useTip, Button } from "../../ui/index.js";
import { softmax, clamp } from "../../lib/math.js";
import { useAnimationFrame, useReducedMotion, useElementWidth, useNarrow, useCoarsePointer } from "../../lib/hooks.js";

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
    about: "Uses position (via rotation, explained in the next step): each query points at position i − 1, so every token looks at its left neighbour. Handy for phrases like “an Apple”.",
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
        This is how <b style={{ color: C.apple }}>apple</b> finds out which apple it is. Each token multiplies its
        vector by three learned <Term k="weight">weight</Term> matrices (one <Term k="layer">layer</Term> each, as in the last step) to make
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

function Heatmap({ toks, res, focus, setFocus, hoverCell, setHoverCell, narrow }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const [measureRef, avail] = useElementWidth(420);
  const n = toks.length;
  // Laid out at real pixel width: labels stay 12px, cells as big as fit.
  const L = narrow ? 52 : 64, PADR = narrow ? 20 : 34, T = narrow ? 70 : 62;
  const cw = clamp((Math.min(avail, 440) - L - PADR) / n, 24, 44);
  const ch = narrow ? Math.max(cw, 38) : cw;
  const W = L + n * cw + PADR, H = T + n * ch + 4;
  const rot = narrow ? -55 : -40;
  const showNum = (i) => !narrow || i === focus;
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div ref={tipEl} style={{ position: "relative", maxWidth: W, margin: "0 auto" }} onPointerLeave={() => setHoverCell(null)}>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
          <text x={L + (n * cw) / 2} y={12} textAnchor="middle" fontSize={12} fill={C.muted}>keys: looked at →</text>
          {toks.map((x, j) => (
            <text key={j} x={L + j * cw + cw / 2 - 2} y={T - 7} fontSize={12} fill={x.apple ? C.apple : C.ink2} fontWeight={x.apple ? 700 : 400}
              transform={`rotate(${rot} ${L + j * cw + cw / 2 - 2} ${T - 7})`}>{x.t}</text>
          ))}
          {res.w.map((row, i) => {
            const isFocus = i === focus;
            return (
              <g key={i}>
                <text x={L - 7} y={T + i * ch + ch / 2 + 4} textAnchor="end" fontSize={12}
                  fill={toks[i].apple ? C.apple : isFocus ? C.ink : C.ink2} fontWeight={isFocus || toks[i].apple ? 700 : 400}>{toks[i].t}</text>
                {/* the whole label column is a tap target for the row */}
                <rect x={0} y={T + i * ch} width={L} height={ch} fill="transparent" style={{ cursor: "pointer" }}
                  onPointerEnter={(e) => { if (e.pointerType !== "touch") setFocus(i); }} onClick={() => setFocus(i)} />
                {row.map((w, j) => {
                  const masked = j > i;
                  const cx = L + j * cw, cy = T + i * ch;
                  const hov = hoverCell && hoverCell[0] === i && hoverCell[1] === j;
                  const tipContent = masked
                    ? <>{toks[i].t} → {toks[j].t}: masked (future token)</>
                    : <>{toks[i].t} → {toks[j].t} · q·k {res.raw[i][j].toFixed(2)} ÷ √{DK} = {res.scaled[i][j].toFixed(2)} · softmax <b>{(w * 100).toFixed(0)}%</b></>;
                  const tip = tipOn(tipContent);
                  return (
                    <g key={j} {...tip}
                      onPointerEnter={(e) => { tip.onPointerEnter(e); setHoverCell([i, j]); if (e.pointerType !== "touch") setFocus(i); }}
                      onClick={() => { setHoverCell([i, j]); setFocus(i); }}
                      style={{ cursor: "pointer" }}>
                      <rect x={cx + 1} y={cy + 1} width={cw - 2} height={ch - 2} rx={4}
                        fill={masked ? C.surface2 : C.violet} fillOpacity={masked ? 1 : 0.06 + 0.94 * Math.sqrt(w)}
                        stroke={hov ? C.amber : "none"} strokeWidth={2} />
                      {masked
                        ? <text x={cx + cw / 2} y={cy + ch / 2 + 4} textAnchor="middle" fontSize={12} fill={C.line}>×</text>
                        : showNum(i) && w >= 0.08 && <text x={cx + cw / 2} y={cy + ch / 2 + 4} textAnchor="middle" fontSize={narrow ? 12 : 11}
                            fill={w > 0.3 ? C.surface : C.ink} fontWeight={600}>{Math.round(w * 100)}</text>}
                    </g>
                  );
                })}
                {isFocus && <rect x={L - 1} y={T + i * ch} width={(i + 1) * cw + 2} height={ch} rx={6} fill="none"
                  stroke={toks[i].apple ? C.apple : C.ink2} strokeWidth={2} pointerEvents="none" />}
              </g>
            );
          })}
        </svg>
        {tipNode}
      </div>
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
  const narrow = useNarrow();
  const coarse = useCoarsePointer();
  const [sent, setSent] = useState("tech");
  const [head, setHead] = useState("topic");
  const [focus, setFocus] = useState(APPLE);
  const [hoverCell, setHoverCell] = useState(null);
  const [replay, setReplay] = useState(0);
  const [lower, setLower] = useState("row");
  const S = SENTENCES[sent];
  const res = useMemo(() => computeHead(S.toks, head), [S, head]);
  const row = res.w[focus];
  const ftok = S.toks[focus];
  const top = row.map((w, j) => [w, j]).filter(([, j]) => j <= focus).sort((a, b) => b[0] - a[0])[0];
  const SHORT = { tech: "“…an Apple chip…”", fruit: "“…ripe juicy apple…”" };
  const HSHORT = { topic: "topic", prev: "prev. token", sink: "sink" };

  const rowPanel = (
    <div className="stack" style={{ gap: 8 }}>
      {!narrow && <Label>
        <span style={{ color: ftok.apple ? C.apple : C.ink, fontWeight: 700 }}>{ftok.t}</span>&rsquo;s row = where its meaning comes from
      </Label>}
      <RowBars toks={S.toks} row={row} scores={res.scaled[focus]} i={focus} />
      <div className="caption" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
        <span>biggest share: <b style={{ color: C.ink }}>{S.toks[top[1]].t}</b> ({Math.round(top[0] * 100)}%)</span>
        {focus !== APPLE && <Button variant="secondary" small onClick={() => setFocus(APPLE)}>back to apple</Button>}
      </div>
    </div>
  );
  const blendPanel = (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <Label>blending the values</Label>
        <Button variant="secondary" small onClick={() => setReplay((r) => r + 1)}>↻ replay</Button>
      </div>
      <Blend key={`${sent}-${head}-${focus}-${replay}`} toks={S.toks} row={row} i={focus} reduced={reduced} />
      <Legend items={VDIMS.map((d) => ({ label: d.label, color: d.color }))} />
    </div>
  );

  return (
    <div className="stack" style={{ gap: narrow ? 12 : 16 }}>
      <div className="stack" style={{ gap: 8 }}>
        <Segmented ariaLabel="Sentence" value={sent} onChange={(v) => { setSent(v); setFocus(APPLE); }}
          options={Object.entries(SENTENCES).map(([k, s]) => ({ value: k, label: narrow ? SHORT[k] : `“${s.label}”` }))} />
        <div className="row" style={{ gap: 8 }}>
          <Label>head</Label>
          <Segmented ariaLabel="Attention head" value={head} onChange={setHead}
            options={Object.entries(HEADS).map(([k, h]) => ({ value: k, label: narrow ? HSHORT[k] : h.label }))} />
        </div>
        <div className="caption" style={{ color: C.ink2, minHeight: 34 }}>{HEADS[head].about}</div>
      </div>

      <Heatmap toks={S.toks} res={res} focus={focus} setFocus={setFocus} hoverCell={hoverCell} setHoverCell={setHoverCell} narrow={narrow} />
      <Caption center>
        {narrow
          ? <>rows = the token doing the looking · × = masked future · tap a row or cell</>
          : <>rows = the token doing the looking (its query) · cells = weight % · × = masked future · {coarse ? "tap" : "hover"} any row or cell</>}
      </Caption>

      {narrow ? (
        <div className="stack" style={{ gap: 10 }}>
          <Segmented ariaLabel="Readout" value={lower} onChange={setLower}
            options={[{ value: "row", label: `${ftok.t}’s weights` }, { value: "blend", label: "blend the values" }]} />
          {lower === "row" ? rowPanel : blendPanel}
        </div>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: 18 }}>
          {rowPanel}
          {blendPanel}
        </div>
      )}
      <Caption>
        Toy numbers: hand-set 4-number queries and keys per head, 3-number values. The weights are
        computed (q·k/√4, mask, softmax), not drawn by hand.
      </Caption>
    </div>
  );
}

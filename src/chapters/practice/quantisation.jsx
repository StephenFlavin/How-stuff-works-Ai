import { useState } from "react";
import { C } from "../../theme.js";
import { Term, Slider, Segmented, Caption, Legend, useTip } from "../../ui/index.js";
import { rng } from "../../lib/math.js";
import { useElementWidth } from "../../lib/hooks.js";
import { TOKENS, CONTEXT, DIM, RMS, P_REF, W as ROWS, stats } from "./quantisation-model.js";
import { MemoryTab, Tile } from "./quantisation-memory.jsx";

export const meta = {
  title: "Quantisation: smaller numbers",
  lede: "Store each weight with 8, 4 or even fewer bits instead of 16. The model shrinks, runs faster, and gets only a little worse.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>A trained model is its <Term k="weight">weights</Term>, and during training each one is a 16-bit number (usually the BF16 format): 2 bytes. Memory is simply <b>parameters × bits ÷ 8</b>. A 70-billion-<Term k="parameter">parameter</Term> model is about 140 GB in 16-bit, before the <Term k="KV cache">KV cache</Term> and working memory. That does not fit on one 80 GB data-centre GPU, let alone a 24 GB gaming card.</p>
      <p><Term k="quantisation">Quantisation</Term> stores each weight with fewer bits. With 4 bits there are only 2⁴ = 16 possible values, so the range of a group of weights is cut into 16 evenly spaced levels and every weight is rounded to the nearest one. What gets stored is the level number (0–15), plus a <b>scale</b> and a <b>zero point</b> per group that turn level numbers back into real values. Fewer bits means a coarser grid and bigger rounding errors: each bit you drop roughly doubles them. Drag the <b>bits</b> slider in the first tab and watch every weight snap.</p>
      <p>Why groups? Weights are bell-shaped: most are tiny, and a rare few are many times larger. With <b>one scale</b> for the whole matrix, the grid must stretch to reach those outliers, so most levels sit where almost no weights are and the crowd in the middle shares just a handful. Give each <b>block of 32–128 weights its own scale</b> and every block gets a fine grid fitted to its own range; only the block holding the outlier stays coarse. The scales cost a little: about half a bit to one bit extra per weight.</p>
      <p>The payoff is twofold. Less memory, so the same model fits on fewer, cheaper GPUs. And faster answers: during <Term k="decode">decoding</Term>, each new token needs every weight read from memory once, so speed is limited by <Term k="memory bandwidth">memory bandwidth</Term>, not arithmetic. Half the bytes, nearly twice the tokens per second. The cost is quality. As a rough guide, 8-bit is close to lossless, 4-bit usually loses a little, and 3 bits or fewer degrade noticeably. The next-word probabilities in the first tab drift in just that way.</p>
      <p>Better methods choose the roundings that change the layer’s <i>outputs</i> least, not just each weight, using a little sample text. Quantisation-aware training lets a model practise with rounded weights so it learns to cope. Newer GPUs compute directly in 8-bit and 4-bit floating-point formats (FP8, FP4), whose levels crowd near zero like the weights do. The <Term k="KV cache">KV cache</Term> can be quantised too, which matters for long contexts. And <Term k="QLoRA">QLoRA</Term>, from the <Term k="LoRA">LoRA</Term> step, freezes a 4-bit base model and trains small 16-bit adapters on top: a 70B model fine-tuned on one GPU.</p>
      <p className="aside">The 128 weights in tab 1 are a toy (4 next-word rows × 32 inputs), but every number is computed: real rounding, real softmax. In a real model, errors from hundreds of matrices add up, and some layers and the rare large activations are more sensitive than others, so mixed precision is common. Quality figures are illustrative and vary by model and method; large models usually tolerate quantisation better than small ones. Memory and speed figures in tab 2 are illustrative estimates for one request at a time.</p>
    </>
  );
}

// ---------------------------------------------------------------------------
export function Visual() {
  const [tab, setTab] = useState("round");
  return (
    <div className="stack">
      <Segmented ariaLabel="Choose view" value={tab} onChange={setTab}
        options={[{ value: "round", label: "Rounding" }, { value: "memory", label: "Memory & speed" }]} />
      {tab === "round" ? <RoundingTab /> : <MemoryTab />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab 1: snap 128 weights to a 2^bits grid.
// ---------------------------------------------------------------------------
const BITS = [2, 3, 4, 5, 6, 7, 8];
const ALL = { one: BITS.map((b) => stats(b, false)), blk: BITS.map((b) => stats(b, true)) };
const LO = -0.125, HI = 0.165; // x domain of the strip chart
const JITTER = (() => { const r = rng(3); return TOKENS.map(() => Array.from({ length: DIM }, () => r())); })();
const pct = (v) => (v >= 0.1 ? `${Math.round(v * 100)}%` : `${(v * 100).toFixed(1)}%`);

function RoundingTab() {
  const [bits, setBits] = useState(4);
  const [perBlock, setPerBlock] = useState(false);
  const [attachSize, width] = useElementWidth(560);
  const { ref: attachTip, on: tipOn, node: tipNode } = useTip();
  const s = (perBlock ? ALL.blk : ALL.one)[bits - 2];
  const meanStep = s.groups.reduce((a, g) => a + g.scale, 0) / s.groups.length;
  const sideBySide = width >= 520;
  const halfW = sideBySide ? (width - 24) / 2 : width;

  return (
    <div className="stack" style={{ gap: 12, position: "relative" }} ref={attachTip}>
      <div className="row" style={{ alignItems: "flex-end", gap: 14 }}>
        <div style={{ flex: "1 1 200px", minWidth: 0 }}>
          <Slider label="bits per weight" value={bits} min={2} max={8} step={1} onChange={setBits} color={C.apple}
            format={(v) => `${v} bits · ${2 ** v} levels`} ticks={["2", "4", "6", "8"]} />
        </div>
        <Segmented ariaLabel="Scale per" value={perBlock} onChange={setPerBlock}
          options={[{ value: false, label: "One scale" }, { value: true, label: "Scale per 32" }]} />
      </div>

      <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}>
        <Strip w={width} s={s} bits={bits} perBlock={perBlock} tipOn={tipOn} />
      </div>
      <Legend items={[{ label: "real weight", color: C.ink2 }, { label: "rounded to grid", color: C.apple }, { label: "rounding error", color: C.amber }]} />

      <div className="row" style={{ gap: 8, alignItems: "stretch" }}>
        <Tile label="grid step" value={`${(meanStep / RMS).toFixed(meanStep / RMS < 0.1 ? 2 : 1)}×`} sub="typical weight" />
        <Tile label="avg error" value={pct(s.relErr)} sub="of typical weight" />
        <Tile label="storage" value={`${bits}${perBlock ? "+1" : ""} bits`} sub={perBlock ? "+1 for block scales" : "+ one shared scale"} />
      </div>

      <div style={{ display: "flex", flexDirection: sideBySide ? "row" : "column", gap: sideBySide ? 24 : 14, alignItems: "flex-start" }}>
        <div style={sideBySide ? { flex: `0 1 ${halfW}px`, minWidth: 0 } : { width: "100%", minWidth: 0 }}>
          <Probs w={halfW} p={s.p} bits={bits} />
        </div>
        <div style={sideBySide ? { flex: `0 1 ${halfW}px`, minWidth: 0 } : { width: "100%", minWidth: 0 }}>
          <ErrBars w={halfW} bits={bits} setBits={setBits} perBlock={perBlock} tipOn={tipOn} />
          <Legend items={[{ label: "one scale", color: C.tech }, { label: "scale per 32", color: C.fruit }]} />
        </div>
      </div>
      <Caption>
        Each row is one block of 32 weights. Grid lines are the values a {bits}-bit number can take: {perBlock ? "each block's grid spans just its own range" : "one grid has to stretch from the smallest weight to the largest outlier"}. {bits >= 7 && !perBlock ? "At this many bits the lines are too close to draw one by one." : ""}
      </Caption>
      {tipNode}
    </div>
  );
}

/** Four rows of 32 weights, each with its grid of levels. */
function Strip({ w, s, bits, perBlock, tipOn }) {
  const labelW = w < 420 ? 66 : 78;
  const x0 = labelW, x1 = w - 10;
  const X = (v) => x0 + ((v - LO) / (HI - LO)) * (x1 - x0);
  const rowH = 42, top = 4, H = top + TOKENS.length * rowH + 22;
  const ticks = [-0.1, -0.05, 0, 0.05, 0.1, 0.15];
  return (
    <svg width="100%" viewBox={`0 0 ${w} ${H}`} style={{ display: "block", maxWidth: w }} role="img"
      aria-label={`128 weights in four blocks of 32, rounded to ${2 ** bits} levels with ${perBlock ? "a scale per block" : "one scale for all"}. Average rounding error ${pct(s.relErr)} of a typical weight.`}>
      <line x1={X(0)} x2={X(0)} y1={top} y2={top + TOKENS.length * rowH} stroke={C.line} />
      {TOKENS.map((tok, i) => {
        const g = s.groups[i];
        const y = top + i * rowH;
        const stepPx = g.scale * ((x1 - x0) / (HI - LO));
        const dense = stepPx < 3;
        const levels = dense ? [] : Array.from({ length: g.n + 1 }, (_, k) => g.lo + k * g.scale);
        const err = Math.sqrt(s.Q[i].reduce((a, q, j) => a + (q - ROWS[i][j]) ** 2, 0) / DIM) / RMS;
        const yb = y + rowH - 8;
        return (
          <g key={tok} {...tipOn(`“${tok.trim()}” row: grid step ${(g.scale / RMS).toFixed(2)}× a typical weight · avg error ${pct(err)}`)}>
            <rect x={0} y={y + 1} width={w} height={rowH - 2} rx={6} fill={i % 2 ? "transparent" : C.surface2} />
            <text x={6} y={y + rowH / 2 + 4} fontSize={12} fill={C.ink} fontFamily="var(--font-mono)">{tok.trim()}</text>
            {dense
              ? <rect x={X(g.lo)} y={y + 5} width={Math.max(1, X(g.hi) - X(g.lo))} height={rowH - 10} fill={C.line} opacity={0.55} />
              : levels.map((v, k) => <line key={k} x1={X(v)} x2={X(v)} y1={y + 5} y2={y + rowH - 5} stroke={C.line} strokeWidth={stepPx > 12 ? 1.2 : 1} />)}
            {/* the ends of this row's grid */}
            {[g.lo, g.hi].map((v, k) => <line key={`e${k}`} x1={X(v)} x2={X(v)} y1={y + 3} y2={y + rowH - 3} stroke={C.ink2} strokeWidth={1.2} opacity={0.6} />)}
            {ROWS[i].map((wv, j) => {
              const yo = y + 7 + JITTER[i][j] * (rowH * 0.42);
              const q = s.Q[i][j];
              return (
                <g key={j}>
                  <line x1={X(wv)} y1={yo} x2={X(q)} y2={yb} stroke={C.amber} strokeWidth={1} opacity={0.85} />
                  <circle cx={X(wv)} cy={yo} r={2.4} fill={C.surface} stroke={C.ink2} strokeWidth={1} />
                  <circle cx={X(q)} cy={yb} r={2.3} fill={C.apple} />
                </g>
              );
            })}
            {OUTLIERS.filter((o) => o.i === i).map((o) => {
              const xo = X(ROWS[i][o.j]);
              const right = xo > (x0 + x1) / 2;
              return (
                <g key={`o${o.j}`}>
                  <circle cx={xo} cy={y + 7 + JITTER[i][o.j] * (rowH * 0.42)} r={5.5} fill="none" stroke={C.amber} strokeWidth={1.4} />
                  <text x={right ? xo - 9 : xo + 9} y={y + 15} fontSize={11} fill={C.muted} textAnchor={right ? "end" : "start"}>outlier</text>
                </g>
              );
            })}
          </g>
        );
      })}
      {ticks.map((t) => (
        <text key={t} x={X(t)} y={H - 6} fontSize={11} fill={C.muted} textAnchor="middle" fontFamily="var(--font-mono)">{t === 0 ? "0" : t.toFixed(2).replace("0.", ".")}</text>
      ))}
    </svg>
  );
}

const OUTLIERS = ROWS.flatMap((row, i) => row.map((v, j) => ({ i, j, v }))).filter((o) => Math.abs(o.v) > 0.09);

/** Next-word probabilities: rounded model (bar) vs 16-bit original (tick). */
function Probs({ w, p, bits }) {
  const labelW = 76, valW = 44, barW = Math.max(60, w - labelW - valW - 8);
  const rowH = 26, top = 24, H = top + TOKENS.length * rowH + 4;
  return (
    <svg width="100%" viewBox={`0 0 ${w} ${H}`} style={{ display: "block", maxWidth: w }} role="img"
      aria-label={`Next word after “${CONTEXT}”: ${TOKENS.map((t, i) => `${t.trim()} ${pct(p[i])} (16-bit ${pct(P_REF[i])})`).join(", ")}`}>
      <text x={0} y={13} fontSize={12} fill={C.ink} fontWeight={700}>Next word after “{CONTEXT}…”</text>
      {TOKENS.map((tok, i) => {
        const y = top + i * rowH;
        const changed = Math.abs(p[i] - P_REF[i]) >= 0.02;
        return (
          <g key={tok}>
            <text x={0} y={y + 15} fontSize={12} fill={C.ink} fontFamily="var(--font-mono)">{tok.trim()}</text>
            <rect x={labelW} y={y + 4} width={barW} height={14} rx={3} fill={C.line2} />
            <rect x={labelW} y={y + 4} width={Math.max(1, p[i] * barW)} height={14} rx={3} fill={C.apple} />
            <line x1={labelW + P_REF[i] * barW} x2={labelW + P_REF[i] * barW} y1={y + 1} y2={y + 21} stroke={C.ink} strokeWidth={2} />
            <text x={w} y={y + 15} fontSize={12} fill={changed ? C.ink : C.muted} textAnchor="end" fontWeight={changed ? 700 : 400} style={{ fontVariantNumeric: "tabular-nums" }}>{pct(p[i])}</text>
          </g>
        );
      })}
      <title>{`Bars: ${bits}-bit model. Black ticks: the original 16-bit model.`}</title>
    </svg>
  );
}

/** Rounding error for every bit width, both schemes; bars double as bit buttons. */
function ErrBars({ w, bits, setBits, perBlock, tipOn }) {
  const left = 34, top = 24, ch = 62, H = top + ch + 22;
  const slot = (w - left) / BITS.length, bw = Math.min(12, (slot - 8) / 2);
  const Y = (v) => top + ch * (1 - Math.min(1, v));
  return (
    <svg width="100%" viewBox={`0 0 ${w} ${H}`} style={{ display: "block", maxWidth: w }} role="group" aria-label="Average rounding error for 2 to 8 bits; choose a bar to set the bits">
      <text x={0} y={13} fontSize={12} fill={C.ink} fontWeight={700}>avg error by bits</text>
      {[0, 0.5, 1].map((g) => (
        <g key={g}>
          <line x1={left - 2} x2={w} y1={Y(g)} y2={Y(g)} stroke={C.line2} />
          <text x={left - 6} y={Y(g) + 4} fontSize={11} fill={C.muted} textAnchor="end">{g * 100}%</text>
        </g>
      ))}
      {BITS.map((b, k) => {
        const x = left + k * slot, cx = x + slot / 2;
        const one = ALL.one[k].relErr, blk = ALL.blk[k].relErr;
        const on = b === bits;
        return (
          <g key={b} role="button" tabIndex={0} aria-label={`${b} bits`} aria-pressed={on} style={{ cursor: "pointer" }}
            onClick={() => setBits(b)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setBits(b); } }}
            {...tipOn(`${b} bits: error ${pct(one)} with one scale, ${pct(blk)} with a scale per 32`)}>
            <rect x={x} y={top - 6} width={slot} height={H - top + 6} fill={on ? C.surface2 : "transparent"} rx={4} />
            <rect x={cx - bw - 1} y={Y(one)} width={bw} height={Math.max(1.5, top + ch - Y(one))} rx={2} fill={C.tech} opacity={perBlock ? 0.45 : 1} />
            <rect x={cx + 1} y={Y(blk)} width={bw} height={Math.max(1.5, top + ch - Y(blk))} rx={2} fill={C.fruit} opacity={perBlock ? 1 : 0.45} />
            <text x={cx} y={top + ch + 16} fontSize={12} fill={on ? C.ink : C.muted} textAnchor="middle" fontWeight={on ? 700 : 400}>{b}</text>
          </g>
        );
      })}
    </svg>
  );
}

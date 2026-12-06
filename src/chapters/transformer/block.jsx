import { useEffect, useState } from "react";
import { C } from "../../theme.js";
import { Term, Segmented, Slider, Caption, Label, Legend, Button, useTip } from "../../ui/index.js";
import { clamp, softmax } from "../../lib/math.js";
import { useTween, useReducedMotion, useElementWidth, useNarrow } from "../../lib/hooks.js";

export const meta = {
  title: "The transformer block",
  lede: "Attention mixes across tokens, an MLP refines each one, and the block repeats.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>
        Follow one token, <b style={{ color: C.apple }}>Apple</b> in &ldquo;my laptop has an Apple
        chip&rdquo;. It travels up the network as a single vector called the{" "}
        <Term k="residual stream">residual stream</Term>. Nothing ever replaces it: each part of the
        block reads a copy, works out an update, and <b>adds</b> that update back on.
      </p>
      <p>
        A block has two parts. <b>Attention</b> mixes in information from other tokens (two steps
        back). The <Term k="MLP">MLP</Term> then works on each token by itself: it is the small two-layer
        network from the start of this chapter, widening the vector about 4×, bending it, and narrowing it
        back. That is where facts get recalled, like
        &ldquo;Apple next to <i>chip</i> is the company&rdquo;. Before each part, the copy is
        rescaled by <Term k="RMSNorm">RMSNorm</Term> so its size stays steady however much has been
        added.
      </p>
      <p>
        Then the same design repeats, dozens of times, each block with its own weights. Early layers
        mostly track surface patterns (which token, what&rsquo;s next to it), middle layers grammar,
        and later layers meaning and the guess for the next token. That split is a tendency seen with
        probing tools, not a hard rule.
      </p>
      <p>
        In a dense model the MLPs hold about two-thirds of all the parameters. Many large models
        swap each MLP for a <Term k="mixture of experts">mixture of experts</Term>: a small router
        picks a few expert MLPs per token, so the model stores far more knowledge while each token only
        pays for a few experts.
      </p>
      <p className="aside">
        Why add instead of overwrite? Each layer only has to learn a small correction, and the
        straight path down the stream lets the training signal reach the earliest layers. Normalising
        the <i>input</i> of each part (&ldquo;pre-norm&rdquo;) rather than the output is what keeps
        very deep stacks stable.
      </p>
    </>
  );
}

// ---------------------------------------------------------------------------
// Tab 1: walk through two blocks. Contributions are illustrative numbers on
// eight loosely-labelled directions of the stream.
// ---------------------------------------------------------------------------
const DIMS = ["is “apple”", "capitalised", "follows “an”", "is a noun", "computer topic", "fruit topic", "a company", "next: chip?"];
const SOURCES = [
  { id: "emb", label: "embedding", short: "Embedding", color: C.apple, kind: "emb",
    v: [1.6, 0.9, 0, 0.5, 0.3, 0.4, 0.2, 0],
    why: "The token starts as its embedding: a vector that says “apple, capitalised”, with both meanings faintly present." },
  { id: "a1", label: "block 1 attention", short: "Block 1 · attention", color: C.violet, kind: "attn",
    v: [0, 0, 1.1, 0.4, 0.2, 0, 0, 0],
    why: "Reads a normalised copy, looks at the previous word, and adds “follows an”. The original numbers are still there underneath." },
  { id: "m1", label: "block 1 MLP", short: "Block 1 · MLP", color: C.tech, kind: "mlp",
    v: [0, 0, 0, 0.7, 0, 0, 0.3, 0],
    why: "The MLP works on this token alone: “an” + capital letter → probably a noun, maybe a name. Added on top." },
  { id: "a2", label: "block 2 attention", short: "Block 2 · attention", color: C.violet, kind: "attn",
    v: [0, 0, 0, 0, 1.3, -0.3, 0, 0],
    why: "A topic head pulls in “laptop”: computer goes up, fruit goes slightly down. Updates can be negative too." },
  { id: "m2", label: "block 2 MLP", short: "Block 2 · MLP", color: C.tech, kind: "mlp",
    v: [0, 0, 0, 0, 0.3, -0.2, 1.3, 0.9],
    why: "Stored knowledge fires: a capitalised Apple in a computer context is the company, whose products include chips." },
];
const STEPS = [...SOURCES.map((s, i) => ({ ...s, i })), {
  id: "rest", short: "… × N blocks, then predict", i: 5,
  why: "Dozens more blocks keep adding. At the top, one last RMSNorm and the unembedding turn the stream into next-token scores.",
}];

function Diagram({ t, step }) {
  const [measureRef, vw] = useElementWidth(600);
  const k = Math.max(1, 600 / Math.max(300, vw)); // keep text >= its nominal px size when the column is narrower than 600
  // horizontal stream at y=112; four sublayer branches.
  const Y = 112, BY = 46;
  const xs = [96, 196, 316, 416];
  const branch = (bi) => {
    const x0 = xs[bi], x1 = x0 + 70, s = SOURCES[bi + 1];
    const f = clamp(t - bi, 0, 1); // progress of this branch
    const live = step === bi + 1;
    const lit = f > 0;
    // travelling dot along up-across-down path (lengths 66, 70, 66)
    const L = f * 202;
    const dot = L < 66 ? [x0, Y - L] : L < 136 ? [x0 + (L - 66), BY] : [x1, BY + (L - 136)];
    return (
      <g key={bi}>
        <path d={`M${x0},${Y} L${x0},${BY} L${x1},${BY} L${x1},${Y}`} fill="none" stroke={lit ? s.color : C.line} strokeWidth={lit ? 2 : 1.5} />
        <circle cx={x0} cy={(Y + BY) / 2 + 8} r={9} fill={C.surface} stroke={C.muted} strokeWidth={1.2} />
        <text x={x0} y={(Y + BY) / 2 + 11} textAnchor="middle" fontSize={11 * k} fill={C.muted}>N</text>
        <rect x={x0 + 8} y={BY - 16} width={54} height={32} rx={6} fill={live ? s.color : C.raised} stroke={s.color} strokeWidth={1.5} />
        <text x={x0 + 35} y={BY + 4} textAnchor="middle" fontSize={13 * k} fontWeight={700} fill={live ? C.surface : C.ink}>{s.kind === "attn" ? "Attn" : "MLP"}</text>
        <circle cx={x1} cy={Y} r={9} fill={lit ? s.color : C.surface} stroke={s.color} strokeWidth={1.5} />
        <text x={x1} y={Y + 4.5} textAnchor="middle" fontSize={13 * k} fontWeight={700} fill={lit ? C.surface : s.color}>+</text>
        {live && f > 0 && f < 1 && <circle cx={dot[0]} cy={dot[1]} r={5} fill={C.amber} stroke={C.surface} strokeWidth={2} />}
      </g>
    );
  };
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
    <svg viewBox="0 0 600 152" width="100%" style={{ display: "block" }}>
      {[0, 1].map((b) => (
        <g key={b}>
          <rect x={xs[2 * b] - 14} y={8} width={xs[2 * b + 1] + 70 - xs[2 * b] + 28} height={126} rx={10} fill="none" stroke={C.line} strokeDasharray="4 4" />
          <text x={xs[2 * b] - 6} y={23} fontSize={11.5 * k} fill={C.muted}>block {b + 1}</text>
        </g>
      ))}
      <line x1={58} y1={Y} x2={560} y2={Y} stroke={C.line} strokeWidth={6} strokeLinecap="round" />
      <line x1={58} y1={Y} x2={58 + clamp(t / 5, 0, 1) * 502} y2={Y} stroke={C.apple} strokeWidth={6} strokeLinecap="round" opacity={0.35} />
      <rect x={6} y={Y - 16} width={56} height={32} rx={6} fill={step === 0 ? C.apple : C.raised} stroke={C.apple} strokeWidth={1.5} />
      <text x={34} y={Y + 4} textAnchor="middle" fontSize={13 * k} fontWeight={700} fill={step === 0 ? C.surface : C.ink}>embed</text>
      {xs.map((_, k) => branch(k))}
      <text x={538} y={Y - 14} textAnchor="middle" fontSize={13 * k} fill={step === 5 ? C.ink : C.muted} fontWeight={700}>… ×N</text>
      <text x={584} y={Y + 4} textAnchor="middle" fontSize={16 * k} fill={C.muted}>→</text>
      <text x={300} y={Y + 34} textAnchor="middle" fontSize={12 * k} fill={C.muted}>residual stream (one token&apos;s vector) · N = RMSNorm</text>
    </svg>
    </div>
  );
}

/**
 * Phone version of the diagram: laid out at real pixel width and zoomed to the
 * block that is active (block 1 for steps 0-2, block 2 for steps 3-5). A strip
 * above shows where that block sits in the whole stack.
 */
function NarrowDiagram({ t, step }) {
  const [measureRef, W] = useElementWidth(340);
  const b = step <= 2 ? 0 : 1; // which block is shown
  const Y = 108, BY = 44, H = 150;
  const inX = 62, outX = W - 34; // stream from the input chip to the exit
  const span = outX - inX - 24;
  const bw = span / 2; // width per sublayer branch
  const xs = [inX + 18, inX + 18 + bw];
  const branch = (kk) => {
    const k = 2 * b + kk, s = SOURCES[k + 1];
    const x0 = xs[kk], x1 = x0 + bw - 22;
    const f = clamp(t - k, 0, 1);
    const live = step === k + 1;
    const lit = f > 0;
    const up = Y - BY, across = x1 - x0, total = 2 * up + across;
    const Ld = f * total;
    const dot = Ld < up ? [x0, Y - Ld] : Ld < up + across ? [x0 + (Ld - up), BY] : [x1, BY + (Ld - up - across)];
    const boxX = x0 + 10, boxW = x1 - x0 - 20;
    return (
      <g key={kk}>
        <path d={`M${x0},${Y} L${x0},${BY} L${x1},${BY} L${x1},${Y}`} fill="none" stroke={lit ? s.color : C.line} strokeWidth={lit ? 2 : 1.5} />
        <circle cx={x0} cy={(Y + BY) / 2 + 8} r={10} fill={C.surface} stroke={C.muted} strokeWidth={1.2} />
        <text x={x0} y={(Y + BY) / 2 + 12} textAnchor="middle" fontSize={11} fill={C.muted}>N</text>
        <rect x={boxX} y={BY - 17} width={boxW} height={34} rx={7} fill={live ? s.color : C.raised} stroke={s.color} strokeWidth={1.5} />
        <text x={boxX + boxW / 2} y={BY + 5} textAnchor="middle" fontSize={14} fontWeight={700} fill={live ? C.surface : C.ink}>{s.kind === "attn" ? (boxW > 76 ? "Attention" : "Attn") : "MLP"}</text>
        <circle cx={x1} cy={Y} r={11} fill={lit ? s.color : C.surface} stroke={s.color} strokeWidth={1.5} />
        <text x={x1} y={Y + 5} textAnchor="middle" fontSize={15} fontWeight={700} fill={lit ? C.surface : s.color}>+</text>
        {live && f > 0 && f < 1 && <circle cx={dot[0]} cy={dot[1]} r={5.5} fill={C.amber} stroke={C.surface} strokeWidth={2} />}
      </g>
    );
  };
  const prog = clamp((t - 2 * b) / 2, 0, 1);
  const inLabel = b === 0 ? "embed" : "block 1";
  const inLit = b === 0 ? step === 0 : false;
  const stages = [{ label: "embed", s: [0] }, { label: "block 1", s: [1, 2] }, { label: "block 2", s: [3, 4] }, { label: "… ×N", s: [5] }];
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div style={{ display: "flex", gap: 4, marginBottom: 6 }}>
        {stages.map((g) => {
          const on = g.s.includes(step), done = Math.max(...g.s) < step;
          return (
            <div key={g.label} style={{ flex: 1, textAlign: "center", fontFamily: "var(--font-mono)", fontSize: 12, padding: "4px 0", borderRadius: 6,
              background: on ? C.ink : done ? C.line2 : "transparent", color: on ? C.surface : done ? C.ink2 : C.muted,
              border: `1px solid ${on ? C.ink : C.line}`, fontWeight: on ? 700 : 400 }}>{g.label}</div>
          );
        })}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
        <rect x={inX + 4} y={8} width={outX - inX - 8} height={Y - 8 + 18} rx={10} fill="none" stroke={C.line} strokeDasharray="4 4" />
        <text x={inX + 12} y={24} fontSize={12} fill={C.muted}>block {b + 1}</text>
        <line x1={inX} y1={Y} x2={outX} y2={Y} stroke={C.line} strokeWidth={6} strokeLinecap="round" />
        <line x1={inX} y1={Y} x2={inX + prog * (outX - inX)} y2={Y} stroke={C.apple} strokeWidth={6} strokeLinecap="round" opacity={0.35} />
        <rect x={2} y={Y - 17} width={inX - 4} height={34} rx={7} fill={inLit ? C.apple : C.raised} stroke={b === 0 ? C.apple : C.line} strokeWidth={1.5} />
        <text x={inX / 2} y={Y + 4.5} textAnchor="middle" fontSize={12.5} fontWeight={700} fill={inLit ? C.surface : C.ink}>{inLabel}</text>
        {[0, 1].map(branch)}
        <text x={W - 16} y={Y + 5} textAnchor="middle" fontSize={step === 5 ? 14 : 18} fontWeight={700} fill={step === 5 ? C.ink : C.muted}>{b === 0 ? "→" : "×N"}</text>
        <text x={W / 2} y={H - 4} textAnchor="middle" fontSize={12} fill={C.muted}>residual stream · N = RMSNorm</text>
      </svg>
    </div>
  );
}

function StreamBars({ t, step }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const max = 3;
  const half = 50; // % of width for each side
  return (
    <div ref={tipEl} style={{ position: "relative" }}>
      <div style={{ display: "grid", gridTemplateColumns: "minmax(86px, auto) 1fr", gap: "6px 10px", alignItems: "center" }}>
        {DIMS.map((d, di) => {
          let pos = 0, neg = 0, net = 0;
          const segs = [];
          SOURCES.forEach((s, si) => {
            const f = clamp(t - (si - 1), 0, 1);
            const v = s.v[di] * (si === 0 ? clamp(t + 1, 0, 1) : f);
            if (Math.abs(v) < 1e-3) return;
            net += v;
            const w = (Math.abs(v) / max) * half;
            const left = v > 0 ? half + (pos / max) * half : half - ((neg + Math.abs(v)) / max) * half;
            if (v > 0) pos += v; else neg += -v;
            segs.push({ si, left, w, v, s });
          });
          return (
            <div key={d} style={{ display: "contents" }}>
              <span className="caption" style={{ textAlign: "right", color: C.ink2 }}>{d}</span>
              <div style={{ position: "relative", height: 14 }}>
                <div style={{ position: "absolute", left: 0, right: 0, top: 6, height: 2, background: C.line2, borderRadius: 1 }} />
                <div style={{ position: "absolute", left: `${half}%`, top: -2, bottom: -2, width: 1, background: C.line }} />
                {segs.map((g) => (
                  <div key={g.si} {...tipOn(<>{g.s.label}: {g.v > 0 ? "+" : ""}{g.s.v[di].toFixed(1)} on “{d}”</>)}
                    style={{ position: "absolute", left: `${g.left}%`, width: `${g.w}%`, top: 0, bottom: 0, background: g.s.color,
                      opacity: g.si === step ? 1 : 0.6, borderRadius: 4, boxShadow: `inset -2px 0 0 ${C.surface}, inset 2px 0 0 ${C.surface}`,
                      outline: g.si === step ? `2px solid ${C.amber}` : "none", outlineOffset: 1 }} />
                ))}
                {segs.length > 0 && (
                  <div title={`net ${net.toFixed(2)}`} style={{ position: "absolute", left: `calc(${half + (net / max) * half}% - 1px)`, top: -3, bottom: -3, width: 2, background: C.ink, borderRadius: 1 }} />
                )}
              </div>
            </div>
          );
        })}
      </div>
      {tipNode}
    </div>
  );
}

function ParamSplit() {
  // per block, d_model = 4096, MLP hidden 4d (or SwiGLU 3 matrices of d x 8d/3): illustrative
  const d = 4096, attn = 4 * d * d, mlp = 8 * d * d;
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const share = attn / (attn + mlp);
  return (
    <div ref={tipEl} style={{ position: "relative" }} className="stack">
      <Label>parameters in one dense block (d = 4096, illustrative)</Label>
      <div style={{ display: "flex", gap: 2, height: 22 }}>
        <div {...tipOn(<>attention: 4 × d² ≈ {(attn / 1e6).toFixed(0)}M (Q, K, V, output)</>)}
          style={{ flex: share, background: C.violet, borderRadius: "6px 0 0 6px", color: C.surface, fontSize: 11.5, fontWeight: 700, padding: "3px 8px", whiteSpace: "nowrap", overflow: "hidden" }}>
          attention ⅓
        </div>
        <div {...tipOn(<>MLP: ≈ 8 × d² ≈ {(mlp / 1e6).toFixed(0)}M (hidden layer 4× wider)</>)}
          style={{ flex: 1 - share, background: C.tech, borderRadius: "0 6px 6px 0", color: C.surface, fontSize: 11.5, fontWeight: 700, padding: "3px 8px", whiteSpace: "nowrap", overflow: "hidden" }}>
          MLP ⅔
        </div>
      </div>
      {tipNode}
    </div>
  );
}

function Walkthrough() {
  const reduced = useReducedMotion();
  const narrow = useNarrow();
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const t = useTween(step, 3.2);
  const last = STEPS.length - 1;

  const isPlaying = playing && step < last;
  useEffect(() => {
    if (!isPlaying) return;
    const id = setTimeout(() => setStep(step + 1), reduced ? 1600 : 2400);
    return () => clearTimeout(id);
  }, [isPlaying, step, reduced]);

  const cur = STEPS[step];
  return (
    <div className="stack" style={{ gap: 14 }}>
      {narrow ? <NarrowDiagram t={t} step={step} /> : <Diagram t={t} step={step} />}
      <div className="callout" style={{ "--callout": cur.color || C.ink2, minHeight: 74 }}>
        <div className="label" style={{ marginBottom: 2 }}>step {step + 1} of {STEPS.length} · {cur.short}</div>
        {cur.why}
      </div>
      <div className="row">
        <Button small onClick={() => { if (step >= last) { setStep(0); setPlaying(true); } else setPlaying(!isPlaying); }}>
           {isPlaying ? "❚❚ Pause" : step >= last ? "↻ Replay" : "▶ Play"}
        </Button>
        <Button small variant="secondary" disabled={step === 0} onClick={() => { setPlaying(false); setStep(step - 1); }}>◂ Back</Button>
        <Button small variant="secondary" disabled={step >= last} onClick={() => { setPlaying(false); setStep(step + 1); }}>Step ▸</Button>
      </div>
      <Label>Apple&rsquo;s vector on the stream (8 of thousands of directions)</Label>
      <StreamBars t={t} step={step} />
      <Legend items={[{ label: "embedding", color: C.apple }, { label: "attention adds", color: C.violet }, { label: "MLP adds", color: C.tech }, { label: "net value", color: C.ink }]} />
      <Caption>Each coloured piece is one sublayer&rsquo;s addition; earlier pieces never disappear. Outlined = just added. Numbers and labels are illustrative.</Caption>
      <ParamSplit />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab 2: depth. Illustrative "what a probe can read out" curves.
// ---------------------------------------------------------------------------
const NL = 32;
const bump = (x, mu, s) => Math.exp(-((x - mu) ** 2) / (2 * s * s));
const DEPTH_SERIES = [
  { key: "surface", label: "surface: which token, spelling", color: C.apple, f: (l) => 0.95 - 0.65 / (1 + Math.exp(-(l - 10) / 3)) },
  { key: "grammar", label: "grammar: role in the sentence", color: C.violet, f: (l) => 0.15 + 0.7 * bump(l, 13, 6) },
  { key: "meaning", label: "meaning: which apple", color: C.tech, f: (l) => 0.08 + 0.82 / (1 + Math.exp(-(l - 19) / 3.2)) },
];
const READS = [
  { upto: 6, text: "the token “Apple”, capitalised, right after “an”" },
  { upto: 14, text: "a noun, the object of “has”, part of the phrase “Apple chip”" },
  { upto: 24, text: "the computer company, not the fruit" },
  { upto: 32, text: "the next word is probably “chip” or “processor”" },
];

function Depth() {
  const [layer, setLayer] = useState(4);
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const [measureRef, W] = useElementWidth(460);
  const H = W < 400 ? 200 : 210, L = 34, R = 12, T = 12, B = 30;
  const x = (l) => L + ((l - 1) / (NL - 1)) * (W - L - R);
  const y = (v) => T + (1 - v) * (H - T - B);
  const pts = DEPTH_SERIES.map((s) => ({ ...s, d: Array.from({ length: NL }, (_, i) => `${i ? "L" : "M"}${x(i + 1).toFixed(1)},${y(s.f(i + 1)).toFixed(1)}`).join(" ") }));
  const read = READS.find((r) => layer <= r.upto);
  return (
    <div className="stack" style={{ gap: 14 }}>
      <div style={{ display: "flex", gap: 3, alignItems: "flex-end", height: 34 }} aria-hidden="true">
        {Array.from({ length: NL }, (_, i) => (
          <div key={i} onClick={() => setLayer(i + 1)} style={{ flex: 1, height: i + 1 === layer ? 34 : 22, cursor: "pointer",
            background: i + 1 === layer ? C.amber : i + 1 < layer ? C.line : C.line2, borderRadius: 3, transition: "height 0.2s" }} />
        ))}
      </div>
      <Slider label="layer" value={layer} min={1} max={NL} onChange={setLayer} color={C.amber} format={(v) => `${v} of ${NL}`} />
      <div className="callout" style={{ "--callout": C.amber }}>
        <div className="label">reading Apple&rsquo;s vector after layer {layer}</div>
        {read.text}
      </div>
      <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div ref={tipEl} style={{ position: "relative" }}>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
          {[0, 0.5, 1].map((v) => (
            <g key={v}>
              <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={C.line2} />
              <text x={L - 6} y={y(v) + 3.5} textAnchor="end" fontSize={12} fill={C.muted}>{v}</text>
            </g>
          ))}
          {[1, 8, 16, 24, 32].map((l) => <text key={l} x={x(l)} y={H - B + 14} textAnchor="middle" fontSize={12} fill={C.muted}>{l}</text>)}
          <text x={(L + W - R) / 2} y={H - 3} textAnchor="middle" fontSize={12.5} fill={C.muted}>layer</text>
          <line x1={x(layer)} x2={x(layer)} y1={T} y2={H - B} stroke={C.amber} strokeWidth={1.5} strokeDasharray="3 3" />
          {pts.map((s) => <path key={s.key} d={s.d} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" />)}
          {pts.map((s) => <circle key={s.key} cx={x(layer)} cy={y(s.f(layer))} r={4.5} fill={s.color} stroke={C.surface} strokeWidth={2} />)}
          <text x={x(2)} y={y(DEPTH_SERIES[0].f(2)) - 8} fontSize={12.5} fontWeight={700} fill={C.ink2}>surface</text>
          <text x={x(13)} y={y(DEPTH_SERIES[1].f(13)) - 8} textAnchor="middle" fontSize={12.5} fontWeight={700} fill={C.ink2}>grammar</text>
          <text x={x(32)} y={y(DEPTH_SERIES[2].f(32)) + 16} textAnchor="end" fontSize={12.5} fontWeight={700} fill={C.ink2}>meaning</text>
          {Array.from({ length: NL }, (_, i) => (
            <rect key={i} x={x(i + 1) - (W - L - R) / (NL - 1) / 2} y={T} width={(W - L - R) / (NL - 1)} height={H - T - B} fill="transparent"
              onClick={() => setLayer(i + 1)}
              {...tipOn(<>layer {i + 1} · {DEPTH_SERIES.map((s) => `${s.key} ${s.f(i + 1).toFixed(2)}`).join(" · ")}</>)} />
          ))}
        </svg>
        {tipNode}
      </div>
      </div>
      <Legend items={DEPTH_SERIES.map((s) => ({ label: s.label, color: s.color }))} />
      <Caption>How well a simple probe can read each kind of information from the stream, by layer. Illustrative shapes based on probing studies; real curves vary by model.</Caption>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab 3: mixture of experts. A router scores 8 experts per token; top-2 run.
// ---------------------------------------------------------------------------
const MOE_TOKS = [
  { t: "my", f: [1, 0, 0, 0, 0] }, { t: "laptop", f: [0, 1, 0, 0, 0.3] }, { t: "has", f: [0.5, 0, 0, 0, 1] },
  { t: "an", f: [1, 0, 0, 0, 0] }, { t: "Apple", f: [0, 0.7, 0.4, 1, 0] }, { t: "chip", f: [0, 1, 0.2, 0, 0.2] },
];
// feature order: [function word, tech noun, food, capitalised/name, verb]
const EXPERTS = [
  [2.2, 0, 0, 0, 0.4], [0, 2.0, 0, 0.3, 0], [0, 0, 2.2, 0, 0], [0.6, 0, 0, 2.0, 0],
  [0, 0.4, 0, 0, 2.0], [0.8, 0.8, 0.2, 0.2, 0.2], [0, 1.2, 0.8, 1.0, 0], [0.3, 0, 0.6, 0, 0.8],
];
const TOPK = 2;

function Moe() {
  const [ti, setTi] = useState(4);
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const tok = MOE_TOKS[ti];
  const p = softmax(EXPERTS.map((e) => 1.5 * e.reduce((s, v, i) => s + v * tok.f[i], 0)));
  const ranked = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const chosen = new Set(ranked.slice(0, TOPK).map(([, i]) => i));
  const norm = ranked.slice(0, TOPK).reduce((s, [v]) => s + v, 0);
  return (
    <div className="stack" style={{ gap: 14 }}>
      <div className="row" style={{ gap: 6 }}>
        <Label>token</Label>
        <Segmented ariaLabel="Token to route" value={ti} onChange={setTi} options={MOE_TOKS.map((x, i) => ({ value: i, label: x.t }))} />
      </div>
      <div ref={tipEl} style={{ position: "relative" }}>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(118px, 1fr))", gap: 8 }}>
          {p.map((v, i) => {
            const on = chosen.has(i);
            return (
              <div key={i} {...tipOn(<>expert {i + 1}: router {(v * 100).toFixed(1)}%{on ? ` → runs, output weight ${((v / norm) * 100).toFixed(0)}%` : " → skipped"}</>)}
                style={{ border: `1.5px solid ${on ? C.tech : C.line}`, background: on ? C.techTint : C.surface2, borderRadius: 8, padding: "8px 10px",
                  opacity: on ? 1 : 0.75, transition: "all 0.25s" }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, fontWeight: 700, color: C.ink }}>
                  <span>Expert {i + 1}</span><span style={{ color: on ? C.good : C.muted }}>{on ? "✓ on" : "idle"}</span>
                </div>
                <div style={{ height: 8, background: C.line2, borderRadius: 4, marginTop: 6 }}>
                  <div style={{ width: `${v * 100}%`, height: "100%", background: on ? C.tech : C.muted, borderRadius: 4, transition: "width 0.3s" }} />
                </div>
                <div className="caption" style={{ marginTop: 3 }}>{(v * 100).toFixed(0)}%</div>
              </div>
            );
          })}
        </div>
        {tipNode}
      </div>
      <div className="callout" style={{ "--callout": C.tech }}>
        The router sends <b>{tok.t}</b> to experts {ranked.slice(0, TOPK).map(([, i]) => i + 1).join(" and ")}. Their outputs are
        mixed by the renormalised router weights and added to the stream like a normal MLP. With 8 experts and top-2, the layer
        holds 4× the parameters of one MLP of the same size, but each token only runs 2 of them.
      </div>
      <Caption>Router scores are illustrative. Real experts don&rsquo;t split into tidy human topics; their specialities are learned and often about token types or syntax.</Caption>
    </div>
  );
}

export function Visual() {
  const narrow = useNarrow();
  const [tab, setTab] = useState("block");
  return (
    <div className="stack" style={{ gap: 16 }}>
      <Segmented ariaLabel="View" value={tab} onChange={setTab}
        options={[{ value: "block", label: "Inside a block" }, { value: "depth", label: narrow ? "Layers" : "Through the layers" }, { value: "moe", label: narrow ? "Experts" : "Mixture of experts" }]} />
      {tab === "block" && <Walkthrough />}
      {tab === "depth" && <Depth />}
      {tab === "moe" && <Moe />}
    </div>
  );
}

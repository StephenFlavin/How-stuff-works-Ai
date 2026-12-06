import { useState } from "react";
import { C } from "../../theme.js";
import { Term, Button, Segmented, Caption, Label, Callout, Legend, useTip } from "../../ui/index.js";
import { rng, fmtCompact, fmtInt } from "../../lib/math.js";
import { useAnimationFrame, useReducedMotion, useElementWidth, useNarrow } from "../../lib/hooks.js";
import { MiniLine } from "./learn-ui.jsx";
import { VOCAB, EXAMPLES, DIM, H1, H2, V, APPLE, initParams, forward, gradOne, gradBatch, meanLoss, sgd } from "./learn-net.js";

export const meta = {
  title: "Backpropagation",
  lede: "How one number, the loss, reaches every weight in the network.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>The last step nudged the output scores. But those scores are computed by layers of weights, and the inputs to those layers come from an <Term k="embedding">embedding</Term> table. Which of those many numbers should change, and by how much? <Term k="backpropagation">Backpropagation</Term> answers that for every weight at once.</p>
      <p>The <b style={{ color: C.amber }}>forward pass</b> runs the input through the network and keeps every intermediate value. The <b style={{ color: C.apple }}>backward pass</b> starts from the loss and walks the same wiring in reverse, using the chain rule: each layer passes back “how much did my inputs affect the loss?” to the layer before it. One backward pass costs about as much as two forward passes, however many weights there are.</p>
      <p>The embedding table is just another set of weights: one learned row per token, picked out by lookup. Only the rows of tokens that actually appeared get a gradient, so <b style={{ color: C.apple }}>apple</b>’s row only moves when “apple” is in the batch. Over many steps, each row drifts to wherever it best helps predict what comes next. That is where an embedding’s meaning comes from.</p>
      <p>Switch to <b>Train many steps</b> to watch a genuinely tiny model (8 tokens, two hidden layers, 137 weights) learn from three sentences. The loss falls fast, then flattens: after “she ate” the text says “a” once and “apple” once, so the best it can do there is 50/50.</p>
      <p className="aside">Scale, roughly: large models have tens to hundreds of billions of <Term k="parameter">parameters</Term>, see trillions of tokens, and average each update over a batch of millions of tokens, across thousands of GPUs for weeks or months. Compute alone can run to tens of millions of dollars (illustrative figures). The maths per weight is the same as here.</p>
    </>
  );
}

// ---------------------------------------------------------------------------
const STEP_LR = 1.0; // big, so a single step is visible
const MANY_LR = 0.3;
const MANY_STEPS = 400;
const BATCH = 3;
const REAL_TOKENS = 15e12; // illustrative size of a large pretraining run

const STEPPER = { minWidth: 40, minHeight: 40, padding: "0 10px" };

const STAGES = [
  { btn: "▸ Forward pass", note: "Press Forward pass to run the example through the network." },
  { btn: "◂ Backward pass", note: "" },
  { btn: "✓ Update weights", note: "" },
  { btn: "Next example ▸", note: "" },
];

export function Visual() {
  const [mode, setMode] = useState("step");
  const [P, setP] = useState(() => initParams(7));
  const reset = () => setP(initParams(7));
  return (
    <div className="stack">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <Segmented ariaLabel="Choose mode" value={mode} onChange={setMode}
          options={[{ value: "step", label: "One step, slowly" }, { value: "many", label: "Train many steps" }]} />
      </div>
      {mode === "step" ? <OneStep P={P} setP={setP} onReset={reset} /> : <ManySteps P={P} setP={setP} onReset={reset} />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// One training step, animated: forward → loss → backward → update.
// ---------------------------------------------------------------------------
function OneStep({ P, setP, onReset }) {
  const reduced = useReducedMotion();
  const narrow = useNarrow();
  const [exIdx, setExIdx] = useState(0);
  const [stage, setStage] = useState(0); // 0 ready, 1 forward done, 2 backward done, 3 updated
  const [anim, setAnim] = useState(null); // { dir: "fwd" | "bwd", t }
  const [snap, setSnap] = useState(null); // { f, G, sig, before, after, prevP }
  const ex = EXAMPLES[exIdx];

  useAnimationFrame((dt) => {
    const t = Math.min(1, anim.t + dt / 1.6);
    setAnim(t >= 1 ? null : { ...anim, t });
  }, !!anim);

  const pickExample = (i) => { setExIdx(i); setSnap(null); setStage(0); setAnim(null); };
  const advance = () => {
    if (stage === 0) {
      const g = gradOne(P, ex);
      setSnap({ ...g, before: g.f.loss, prevP: P });
      setStage(1);
      if (!reduced) setAnim({ dir: "fwd", t: 0 });
    } else if (stage === 1) {
      setStage(2);
      if (!reduced) setAnim({ dir: "bwd", t: 0 });
    } else if (stage === 2) {
      const next = sgd(P, snap.G, STEP_LR);
      setP(next);
      setSnap({ ...snap, after: forward(next, ex), prevP: P });
      setStage(3);
    } else {
      pickExample((exIdx + 1) % EXAMPLES.length);
    }
  };

  const f = snap?.f;
  // pulse runs -0.6 (table) .. 3 (scores)
  let pulse = null;
  if (anim) pulse = anim.dir === "fwd" ? -0.6 + anim.t * 3.8 : 3.2 - anim.t * 3.8;
  const showAct = stage >= 1 ? (anim?.dir === "fwd" ? pulse : 9) : -9;
  const showGrad = stage >= 2 ? (anim?.dir === "bwd" ? pulse : -9) : 9;
  const tableGrad = stage === 2 && showGrad <= -0.3;
  const ctxW = (i) => <b>{VOCAB[ex.ctx[i]]}</b>;

  const note = (() => {
    if (anim?.dir === "fwd") return <>Forward: look up the {ctxW(0)} and {ctxW(1)} rows of the table, then each layer computes its activations from the one before.</>;
    if (anim?.dir === "bwd") return <>Backward: the output error, p − y, flows back through the same wiring. Thicker red edges have bigger gradients.</>;
    if (stage === 0) return <>Training example: after “{ctxW(0)} {ctxW(1)}” the text says “<b style={{ color: C.apple }}>{VOCAB[ex.target]}</b>”. Run the forward pass.</>;
    if (stage === 1) return <>The model gives “{VOCAB[ex.target]}” p = {(f.p[ex.target] * 100).toFixed(0)}%, so loss = −log {f.p[ex.target].toFixed(2)} = <b>{f.loss.toFixed(2)}</b>. One number. Now send it backwards.</>;
    if (stage === 2) return <>All {WEIGHT_COUNT} weights now have a gradient, except table rows that were not looked up: only {ctxW(0)} and {ctxW(1)} get one (marked ∇).</>;
    return <>Every weight stepped against its gradient. Loss on this example: {snap.before.toFixed(2)} → <b>{snap.after.loss.toFixed(2)}</b>. Average over all 7 examples: {meanLoss(P).toFixed(2)}. Dashed ticks show old values.</>;
  })();

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: 8, flexWrap: narrow ? "nowrap" : undefined }}>
        {!narrow && <span className="label">Example {exIdx + 1}/{EXAMPLES.length}</span>}
        <Button small variant="secondary" style={STEPPER} aria-label="Previous example" onClick={() => pickExample((exIdx + EXAMPLES.length - 1) % EXAMPLES.length)} disabled={!!anim}>◂</Button>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: 14, padding: "3px 10px", borderRadius: 6, background: "var(--surface-2)", border: `1px solid ${C.line}`, flex: narrow ? "1 1 auto" : undefined, minWidth: 0, textAlign: "center", whiteSpace: "nowrap" }}>
          {VOCAB[ex.ctx[0]]} {VOCAB[ex.ctx[1]]} → <b style={{ color: C.apple }}>{VOCAB[ex.target]}</b>
          {narrow && <span className="caption" style={{ marginLeft: 8 }}>{exIdx + 1}/{EXAMPLES.length}</span>}
        </span>
        <Button small variant="secondary" style={STEPPER} aria-label="Next example" onClick={() => pickExample((exIdx + 1) % EXAMPLES.length)} disabled={!!anim}>▸</Button>
      </div>
      <NetView P={stage === 3 ? snap.prevP : P} E={P.E} prevE={stage === 3 ? snap.prevP.E : null} ex={ex} f={f} sig={snap?.sig} G={snap?.G}
        pulse={pulse} pulseDir={anim?.dir} showAct={showAct} showGrad={showGrad} probsAfter={stage === 3 ? snap.after.p : null}
        lookedOn={stage >= 1 && showAct >= -0.6} gradRows={tableGrad ? new Set(ex.ctx) : null} changedRows={stage === 3 ? new Set(ex.ctx) : null} />
      <Callout color={anim?.dir === "fwd" || stage === 1 ? C.amber : C.apple}><span aria-live="polite">{note}</span></Callout>
      <div className="row">
        <Button onClick={advance} disabled={!!anim}>{STAGES[stage].btn}</Button>
        <Button variant="secondary" onClick={() => { onReset(); pickExample(exIdx); }} disabled={!!anim}>Reset weights</Button>
        <div className="row caption" style={{ gap: 8 }}>
          {["forward", "backward", "update"].map((s, i) => (
            <span key={s} style={{ color: stage > i ? C.ink : C.muted, fontWeight: stage === i + 1 ? 700 : 400 }}>{stage > i ? "✓" : "○"} {s}</span>
          ))}
        </div>
      </div>
      <Legend items={[{ label: "forward: activations", color: C.amber }, { label: "backward: gradients", color: C.apple }, { label: "weights (thicker = larger)", color: C.muted }]} />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Many steps: live minibatch SGD with a loss curve and the apple row settling.
// ---------------------------------------------------------------------------
function freshRun(P) {
  return { step: 0, loss: [meanLoss(P)], apple: [P.E[APPLE].slice()], heat: Array(V).fill(0), batchRows: [] };
}

function trainSteps(state, params, n) {
  let p = params, s = state;
  for (let k = 0; k < n && s.step < MANY_STEPS; k++) {
    const r = rng(1000 + s.step);
    const batch = EXAMPLES.map((e) => [r(), e]).sort((a, b) => a[0] - b[0]).slice(0, BATCH).map((x) => x[1]);
    p = sgd(p, gradBatch(p, batch).G, MANY_LR);
    const touched = new Set(batch.flatMap((e) => e.ctx));
    s = {
      step: s.step + 1,
      loss: [...s.loss, meanLoss(p)],
      apple: [...s.apple, p.E[APPLE].slice()],
      heat: s.heat.map((h, i) => h * 0.92 + (touched.has(i) ? 0.08 : 0)),
      batchRows: [...touched],
    };
  }
  return [s, p];
}

function ManySteps({ P, setP, onReset }) {
  const reduced = useReducedMotion();
  const narrow = useNarrow();
  const [pane, setPane] = useState("curves");
  const [run, setRun] = useState(() => freshRun(P));
  const [running, setRunning] = useState(false);

  useAnimationFrame(() => {
    const [s, p] = trainSteps(run, P, 1);
    setRun(s); setP(p);
    if (s.step >= MANY_STEPS) setRunning(false);
  }, running);

  const start = () => {
    if (reduced) { const [s, p] = trainSteps(run, P, MANY_STEPS); setRun(s); setP(p); return; }
    setRunning(!running);
  };
  const reset = () => { setRunning(false); onReset(); setRun(freshRun(initParams(7))); };

  const frac = run.step / MANY_STEPS;
  const L = run.loss[run.loss.length - 1];
  const appleSeries = [0, 1, 2].map((d) => run.apple.map((r) => r[d]));
  const n = run.apple.length;
  const moved = n > 10 ? Math.hypot(...run.apple[n - 1].map((v, d) => v - run.apple[n - 11][d])) : null;
  const yAbs = Math.max(1.4, ...run.apple.flat().map(Math.abs));

  const net = (
    <>
      <NetView P={P} E={P.E} ex={EXAMPLES[0]} f={forward(P, EXAMPLES[0])} showAct={9} showGrad={9} quiet
        heat={run.heat} batchRows={run.step ? new Set(run.batchRows) : null} />
      <Caption center>Weights after {run.step} steps (shown on “a ripe → apple”). Rows glow when their token is in the batch; “pie” and “phone” only ever appear as answers, so their rows never get a gradient.</Caption>
    </>
  );
  const charts = (
    <div className="row" style={{ alignItems: "flex-start", gap: 16 }}>
      <div style={{ flex: "1 1 220px", minWidth: 0 }}>
        <Label>Average loss, all 7 examples</Label>
        <MiniLine w={270} h={narrow ? 120 : 130} xMax={MANY_STEPS} yMax={2.4} yTicks={[0, 1, 2]} fmtY={(t) => t.toFixed(0)} xLabel="training step"
          series={[{ values: run.loss, color: C.ink2 }]} tipAt={(i) => `step ${i}: loss ${run.loss[i].toFixed(3)}`} ariaLabel="Average loss over training steps"
          marker={({ Y, x0, x1 }) => <line x1={x0} x2={x1} y1={Y(0.198)} y2={Y(0.198)} stroke={C.muted} strokeDasharray="3 3" />} />
        <Caption>dashed: best possible (0.20). “she ate” is followed by “a” once and “apple” once.</Caption>
      </div>
      <div style={{ flex: "1 1 220px", minWidth: 0 }}>
        <Label><b style={{ color: C.apple }}>apple</b>’s embedding row</Label>
        <MiniLine w={270} h={narrow ? 120 : 130} xMax={MANY_STEPS} yMin={-yAbs} yMax={yAbs} yTicks={[-1, 0, 1]} fmtY={(t) => t.toFixed(0)} xLabel="training step" directLabels
          series={appleSeries.map((v, d) => ({ values: v, color: C.apple, opacity: [1, 0.7, 0.45][d], label: `d${d + 1}` }))} ariaLabel="apple's embedding row over training steps"
          tipAt={(i) => `step ${i}: [${run.apple[i].map((v) => v.toFixed(2)).join(", ")}]`} />
        <Caption>{moved == null ? "moves while it is useful, then settles" : `moved ${moved.toFixed(3)} in the last 10 steps`}</Caption>
      </div>
    </div>
  );
  const stats = (
    <div className="row" style={{ gap: narrow ? 14 : 20, rowGap: 8 }}>
      <Stat label="step" value={`${run.step} / ${MANY_STEPS}`} />
      <Stat label="loss" value={L.toFixed(3)} />
      <Stat label="predictions (toy)" value={fmtInt(run.step * BATCH)} />
      <Stat label="a large run, same point*" value={`${fmtCompact(frac * REAL_TOKENS)} tokens`} />
    </div>
  );
  const buttons = (
    <div className="row">
      <Button onClick={start} disabled={run.step >= MANY_STEPS}>{running ? "Pause" : run.step >= MANY_STEPS ? "Done ✓" : run.step ? "Resume ▸" : "Train ▸"}</Button>
      <Button variant="secondary" onClick={reset} disabled={running}>Reset</Button>
      <span className="caption">random batches of {BATCH} examples · learning rate {MANY_LR} · *illustrative, ~15T-token run</span>
    </div>
  );

  // Phones: controls and the two charts first, so the loss is visible while it trains; the weights follow.
  return narrow ? (
    <div className="stack" style={{ gap: 12 }}>
      {buttons}
      {stats}
      <Segmented ariaLabel="Show" value={pane} onChange={setPane}
        options={[{ value: "curves", label: "Loss & apple row" }, { value: "weights", label: "Weights" }]} />
      {pane === "curves" ? charts : net}
    </div>
  ) : (
    <div className="stack" style={{ gap: 12 }}>
      {net}
      {charts}
      {stats}
      {buttons}
    </div>
  );
}

function Stat({ label, value }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 1 }}>
      <span className="label">{label}</span>
      <b style={{ fontFamily: "var(--font-mono)", fontSize: 15 }}>{value}</b>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Drawing: embedding table (rows) + lookup + 6 → 5 → 5 → 8 network.
// Wide containers get one SVG with lookup arrows; narrow ones stack two SVGs.
// ---------------------------------------------------------------------------
const WEIGHT_COUNT = V * DIM + (H1 * DIM * 2 + H1) + (H2 * H1 + H2) + (V * H2 + V);
const ROW0 = 30, ROWH = 34;
const rowMid = (r) => ROW0 + r * ROWH + 14;
const SIDE_MIN = 520; // below this the table and the network stack

/**
 * Network geometry in real pixels for a drawing area `W` wide.
 * Outputs sit at outTop + i*outGap (in the side-by-side layout they line up with the table rows).
 */
function netGeo(W, quiet, outTop, outGap) {
  const barW = W < 360 ? 40 : 48;
  const c0 = 30, c3 = W - (13 + 60 + barW + 4);
  const gap = (c3 - c0) / 3;
  const mid = outTop + (outGap * (V - 1)) / 2;
  const hg = Math.min(48, outGap * 1.5);
  const ys = [
    [mid - 80, mid - 56, mid - 32, mid + 32, mid + 56, mid + 80],
    Array.from({ length: H1 }, (_, i) => mid + (i - (H1 - 1) / 2) * hg),
    Array.from({ length: H2 }, (_, i) => mid + (i - (H2 - 1) / 2) * hg),
    Array.from({ length: V }, (_, i) => outTop + i * outGap),
  ];
  const bottom = outTop + outGap * (V - 1) + 14;
  const h = quiet ? bottom : bottom + 24;
  return { colx: [c0, c0 + gap, c0 + 2 * gap, c3], ys, w: W, h, barX: c3 + 13 + 60, barW, short: gap < 72 };
}

function NetView(props) {
  const [measureRef, width] = useElementWidth(300);
  const side = width >= SIDE_MIN;
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const { ex, lookedOn, gradRows, pulseDir, pulse, quiet } = props;
  const arrowCol = gradRows ? C.apple : lookedOn ? C.amber : C.muted;
  const W = Math.max(280, width);
  const tableH = ROW0 + V * ROWH;
  const lit = lookedOn || gradRows;
  const lookupPulse = pulse != null && pulse < 0;
  const pulseCol = pulseDir === "fwd" ? C.amber : C.apple;

  if (!side) {
    const geo = netGeo(W, quiet, 42, 29);
    return (
      <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
        <div ref={tipEl} className="stack" style={{ position: "relative", gap: 4 }}>
          <svg width={W} height={tableH} viewBox={`0 0 ${W} ${tableH}`} style={{ display: "block" }} role="img" aria-label="Embedding table">
            {lookupPulse && <rect x={0} y={ROW0 - 4} width={W} height={tableH - ROW0 + 2} rx={10} fill={pulseCol} opacity={0.12} />}
            <TableG {...props} w={W} tipOn={tipOn} />
          </svg>
          {!quiet && (
            <div className="caption" style={{ textAlign: "center", color: arrowCol, fontWeight: lit ? 700 : 400 }}>
              {gradRows ? <>▲ gradients reach the “{VOCAB[ex.ctx[0]]}” and “{VOCAB[ex.ctx[1]]}” rows</> : <>▼ rows “{VOCAB[ex.ctx[0]]}” and “{VOCAB[ex.ctx[1]]}” feed the inputs</>}
            </div>
          )}
          <svg width={W} height={geo.h} viewBox={`0 0 ${W} ${geo.h}`} style={{ display: "block" }} role="img" aria-label="Network: inputs, two hidden layers, output scores">
            <NetG {...props} geo={geo} tipOn={tipOn} />
          </svg>
          {tipNode}
        </div>
      </div>
    );
  }

  const TW = Math.round(Math.min(260, Math.max(200, W * 0.38))), GAP = 22;
  const geo = netGeo(W - TW - GAP, quiet, rowMid(0), ROWH);
  const H = Math.max(tableH + 4, geo.h);
  const nx = TW + GAP;
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div ref={tipEl} style={{ position: "relative" }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="img" aria-label="Embedding table feeding a small network">
          {lookupPulse && <rect x={TW - 46} y={22} width={70} height={tableH - 18} rx={14} fill={pulseCol} opacity={0.12} />}
          <TableG {...props} w={TW} tipOn={tipOn} title="EMBEDDING TABLE" />
          {!quiet && [0, 1].map((g) => {
            const y1 = rowMid(ex.ctx[g]), x1 = TW + 2;
            const ys = geo.ys[0].slice(g * 3, g * 3 + 3), y2 = (ys[0] + ys[2]) / 2, x2 = nx + geo.colx[0] - 14;
            return (
              <path key={g} d={`M${x1},${y1} C${x1 + 22},${y1} ${x2 - 22},${y2} ${x2},${y2}`} fill="none" stroke={arrowCol}
                strokeWidth={lit ? 2 : 1.2} strokeDasharray={lit ? undefined : "3 3"} opacity={lit ? 0.9 : 0.7} />
            );
          })}
          <g transform={`translate(${nx} 0)`}><NetG {...props} geo={geo} tipOn={tipOn} /></g>
        </svg>
        {tipNode}
      </div>
    </div>
  );
}

function TableG({ E, prevE, ex, w, lookedOn, gradRows, changedRows, G, heat, batchRows, tipOn, title = "EMBEDDING TABLE · one row per token" }) {
  const labelW = 56, markW = 16;
  const cw = (w - labelW - markW) / DIM;
  const R = 1.3;
  return (
    <g>
      <text x={0} y={14} fontSize={11} fill={C.muted}>{title}</text>
      {VOCAB.map((tok, r) => {
        const y = ROW0 + r * ROWH;
        const looked = (lookedOn && ex.ctx.includes(r)) || (batchRows && batchRows.has(r));
        const hasGrad = gradRows?.has(r);
        const isApple = r === APPLE;
        const bg = hasGrad ? C.appleTint : looked ? C.amberTint : "transparent";
        const heatOp = heat ? Math.min(1, heat[r] * 2.2) : 0;
        const tipText = `${tok}: [${E[r].map((v) => v.toFixed(2)).join(", ")}]` +
          (hasGrad && G ? ` · gradient [${G.E[r].map((v) => v.toFixed(2)).join(", ")}]` : gradRows ? " · no gradient (not looked up)" : "");
        return (
          <g key={tok} {...tipOn(tipText)}>
            <rect x={0} y={y} width={w} height={ROWH - 4} rx={6} fill={bg} />
            {heat && <rect x={0} y={y} width={w} height={ROWH - 4} rx={6} fill={C.amberTint} opacity={heatOp} />}
            <text x={6} y={y + 19} fontSize={13} fontWeight={isApple ? 700 : 400} fill={isApple ? C.apple : C.ink}>{tok}</text>
            {E[r].map((v, d) => {
              const x = labelW + d * cw, cx = x + cw / 2 - 1;
              const half = cw / 2 - 6;
              const bw = (Math.min(R, Math.abs(v)) / R) * half;
              const pv = prevE?.[r][d];
              const changed = changedRows?.has(r) && pv != null && Math.abs(pv - v) > 0.003;
              const pvx = pv != null ? cx + (Math.sign(pv) * Math.min(R, Math.abs(pv)) / R) * half : 0;
              return (
                <g key={d}>
                  <rect x={x + 1} y={y + 2} width={cw - 4} height={ROWH - 8} rx={4} fill={C.raised} stroke={changed ? C.apple : C.line2} />
                  <text x={cx} y={y + 15} fontSize={12} fill={C.ink} textAnchor="middle">{v.toFixed(2)}</text>
                  <line x1={x + 6} x2={x + cw - 8} y1={y + 22} y2={y + 22} stroke={C.line2} strokeWidth={3} strokeLinecap="round" />
                  <rect x={v < 0 ? cx - bw : cx} y={y + 20.5} width={Math.max(1, bw)} height={3} rx={1.5} fill={isApple ? C.apple : C.ink2} />
                  {changed && <line x1={pvx} x2={pvx} y1={y + 18} y2={y + 26} stroke={C.ink} strokeWidth={1.2} strokeDasharray="1.5 1.5" />}
                </g>
              );
            })}
            {hasGrad && <text x={w - 3} y={y + 19} fontSize={13} fontWeight={700} fill={C.apple} textAnchor="end">∇</text>}
          </g>
        );
      })}
    </g>
  );
}

function NetG({ P, ex, f, sig, G, pulse, pulseDir, showAct, showGrad, probsAfter, quiet, tipOn, geo }) {
  const { colx: COLX, ys: LAYER_YS, w: NET_W, h: NET_H } = geo;
  const fs = 11, fsOut = 12;
  const Ws = [P.W1, P.W2, P.W3];
  const Gs = G ? [G.W1, G.W2, G.W3] : null;
  const acts = f ? [f.x, f.h1, f.h2, f.p] : null;
  const deltas = sig ? [sig.dx, sig.da1, sig.da2, sig.dz] : null;
  const maxAbs = (arrs) => Math.max(1e-9, ...arrs.flat(2).map(Math.abs));
  const gmax = Gs ? maxAbs(Gs) : 1;
  const wmax = maxAbs(Ws);
  const dmax = deltas ? maxAbs(deltas) : 1;
  const bandX = pulse != null && pulse >= 0 ? COLX[0] + Math.min(3, pulse) * (COLX[1] - COLX[0]) : null;
  const probs = probsAfter || f?.p;
  const R = 8;
  return (
    <g>
      {(geo.short ? ["inputs", "layer 1", "layer 2", "scores"] : ["inputs", "hidden 1", "hidden 2", "scores"]).map((t, i) => (
        <text key={t} x={COLX[i]} y={14} fontSize={fs} fill={C.muted} textAnchor="middle">{t.toUpperCase()}</text>
      ))}
      {bandX != null && <rect x={bandX - 18} y={22} width={36} height={NET_H - (quiet ? 26 : 48)} rx={14} fill={pulseDir === "fwd" ? C.amber : C.apple} opacity={0.14} />}
      {Ws.map((M, li) => M.map((row, b) => row.map((w, a) => {
        const gradOn = Gs && showGrad <= li + 0.5;
        const fwdOn = !quiet && acts && pulseDir === "fwd" && pulse >= li && pulse <= li + 1.3;
        const mag = Math.abs(w) / wmax;
        let stroke = C.muted, width = 0.4 + 2.4 * mag, op = quiet ? 0.2 + 0.55 * mag : 0.25;
        if (fwdOn) { const c = Math.min(1, Math.abs(w * acts[li][a])); stroke = C.amber; op = 0.3 + 0.7 * c; width = 0.6 + 2 * c; }
        if (gradOn) { const g = Math.sqrt(Math.abs(Gs[li][b][a]) / gmax); stroke = C.apple; width = 0.3 + 3.6 * g; op = 0.12 + 0.85 * g; }
        return (
          <line key={`${li}-${a}-${b}`} x1={COLX[li]} y1={LAYER_YS[li][a]} x2={COLX[li + 1]} y2={LAYER_YS[li + 1][b]}
            stroke={stroke} strokeWidth={width} opacity={op} strokeLinecap="round" />
        );
      })))}
      {[0, 1].map((g) => (
        <text key={g} x={COLX[0]} y={LAYER_YS[0][g * 3] - 15} fontSize={fsOut} fill={C.ink} textAnchor="middle" fontWeight={700}>“{VOCAB[ex.ctx[g]]}”</text>
      ))}
      {LAYER_YS.map((ys, li) => ys.map((y, i) => {
        const a = acts && showAct >= li ? acts[li][i] : null;
        const d = deltas && showGrad <= li ? deltas[li][i] : null;
        const isOut = li === 3;
        const r = isOut ? 7 : R;
        const fillOp = a == null ? 0 : isOut ? Math.min(1, a * 1.4) : Math.min(1, Math.abs(a));
        const label = isOut ? `${VOCAB[i]}: p = ${probs && a != null ? (probs[i] * 100).toFixed(1) + "%" : "?"}`
          : `${li === 0 ? "input" : `hidden ${li}`} #${i + 1}${a != null ? `: activation ${a.toFixed(2)}` : ""}`;
        return (
          <g key={`${li}-${i}`} {...tipOn(label + (d != null ? ` · gradient ${d.toFixed(3)}` : ""))}>
            <circle cx={COLX[li]} cy={y} r={r + 4} fill="transparent" />
            <circle cx={COLX[li]} cy={y} r={r} fill={C.raised} stroke={C.line} />
            {a != null && <circle cx={COLX[li]} cy={y} r={r} fill={C.amber} opacity={fillOp} />}
            {d != null && !quiet && <circle cx={COLX[li]} cy={y} r={r + 2.5} fill="none" stroke={C.apple} strokeWidth={0.8 + 2.6 * Math.sqrt(Math.abs(d) / dmax)} />}
          </g>
        );
      }))}
      {LAYER_YS[3].map((y, i) => {
        const isT = i === ex.target;
        const p = probs && showAct >= 3 ? probs[i] : null;
        const bx = geo.barX, bw = geo.barW;
        return (
          <g key={`o${i}`}>
            <text x={COLX[3] + 13} y={y + 4} fontSize={fsOut} fill={isT ? C.apple : C.ink2} fontWeight={isT ? 700 : 400}>{VOCAB[i]}{isT ? " ✓" : ""}</text>
            <rect x={bx} y={y - 4} width={bw} height={8} rx={4} fill={C.line2} />
            {p != null && <rect x={bx} y={y - 4} width={Math.max(4, p * bw)} height={8} rx={4} fill={isT ? C.apple : C.ink2} opacity={isT ? 1 : 0.5} />}
            {p != null && probsAfter && f && Math.abs(probsAfter[i] - f.p[i]) > 0.004 && (
              <line x1={bx + f.p[i] * bw} x2={bx + f.p[i] * bw} y1={y - 7} y2={y + 7} stroke={C.ink} strokeWidth={1.2} strokeDasharray="2 1.5" />
            )}
          </g>
        );
      })}
      {f && showAct >= 3 && !quiet && (
        <text x={NET_W - 2} y={NET_H - 6} fontSize={fsOut} fill={C.ink} textAnchor="end" fontWeight={700}>
          loss {(probsAfter ? -Math.log(probsAfter[ex.target]) : f.loss).toFixed(2)}
        </text>
      )}
      {pulseDir && (
        <text x={2} y={NET_H - 6} fontSize={fsOut} fontWeight={700} fill={pulseDir === "fwd" ? C.amber : C.apple} textAnchor="start">
          {pulseDir === "fwd" ? "forward: activations →" : "← backward: gradients"}
        </text>
      )}
    </g>
  );
}

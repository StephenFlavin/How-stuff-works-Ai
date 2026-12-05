import { useState } from "react";
import { C } from "../../theme.js";
import { Term, Button, Slider, Segmented, Caption, Label, Callout, Legend, useTip } from "../../ui/index.js";
import { softmax, rng } from "../../lib/math.js";
import { useAnimationFrame, useReducedMotion } from "../../lib/hooks.js";
import { useTweenArray, MiniLine } from "./learn-ui.jsx";

export const meta = {
  title: "Learning from mistakes",
  lede: "Guess the next token, measure how wrong the guess was, nudge every weight downhill. Repeat a few trillion times.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>A fresh model has random weights, so its guesses are noise. Training fixes that one prediction at a time. Take real text, hide the next <Term k="token">token</Term>, and ask the model what comes after <i>“She picked a ripe”</i>. It answers with a probability for every token it knows.</p>
      <p>The score for that guess is the <Term k="loss">loss</Term>: <b>−log p(the correct token)</b>, called <Term k="cross-entropy">cross-entropy</Term>. Give <b style={{ color: C.apple }}>apple</b> 100% and the loss is 0; give it 1% and the loss is 4.6. The <Term k="gradient">gradient</Term> then says which way to nudge each number to lower the loss. For the output scores it is beautifully simple: <i>probability − 1</i> for the right token, <i>probability</i> for every other. Push the right answer up, and push the rest down in proportion to how much they were wrongly favoured.</p>
      <p>Every weight takes a small step against its gradient: <Term k="gradient descent">gradient descent</Term>. The step size, the <Term k="learning rate">learning rate</Term>, matters a lot. Too small and training crawls; too big and it overshoots the valley and can blow up. Try both tabs.</p>
      <p><Term k="pretraining">Pretraining</Term> is this loop run over trillions of tokens. Each step averages the gradient over a batch of millions of tokens from many documents, then updates every weight once. The documents are never stored: only the weights change, so what survives is a compressed trace of the patterns in all that text.</p>
      <p className="aside">Why does such a plain objective teach so much? To keep the loss low across everything people write, the model has to pick up grammar, facts, style, and some reasoning, because all of those help predict the next word. Real runs use refinements of plain gradient descent (such as the Adam optimiser and learning-rate schedules), but the idea is the one shown here.</p>
    </>
  );
}

export function Visual() {
  const [tab, setTab] = useState("predict");
  return (
    <div className="stack">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <Segmented ariaLabel="Choose view" value={tab} onChange={setTab}
          options={[{ value: "predict", label: "1 · One prediction" }, { value: "descent", label: "2 · Walking downhill" }]} />
      </div>
      {tab === "predict" ? <OnePrediction /> : <Downhill />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Part A: one next-token prediction, real softmax + cross-entropy gradient.
// ---------------------------------------------------------------------------
const CANDS = ["apple", "pear", "plum", "tomato", "car", "idea"];
const TARGET = 0;
const START_LOGITS = [0.2, 1.1, 0.6, 0.3, -0.8, -1.2];
const ETA = 1; // learning rate for the demo
const pct = (p) => `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
const sgn = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);

function OnePrediction() {
  const [logits, setLogits] = useState(START_LOGITS);
  const [history, setHistory] = useState([]); // [{p, loss, delta}]
  const probs = softmax(logits);
  const shown = useTweenArray(probs);
  const grad = probs.map((p, i) => p - (i === TARGET ? 1 : 0));
  const p = probs[TARGET];
  const loss = -Math.log(p);
  const last = history[history.length - 1];

  const step = () => {
    const delta = grad.map((g) => -ETA * g);
    setHistory([...history, { p, loss, delta }]);
    setLogits(logits.map((z, i) => z + delta[i]));
  };
  const reset = () => { setLogits(START_LOGITS); setHistory([]); };
  const nextP = softmax(logits.map((z, i) => z - ETA * grad[i]))[TARGET];

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div style={{ fontFamily: "var(--font-serif)", fontSize: 20, lineHeight: 1.3 }}>
        She picked a ripe{" "}
        <span style={{ display: "inline-block", minWidth: 70, borderBottom: `2px dashed ${C.apple}`, textAlign: "center", color: C.muted }}>?</span>
        <span className="caption" style={{ marginLeft: 10 }}>actual next token: <b style={{ color: C.apple }}>apple</b></span>
      </div>
      <div className="row" style={{ alignItems: "flex-start", gap: 16 }}>
        <div style={{ flex: "1.6 1 300px", minWidth: 0 }}>
          <ProbBars shown={shown} probs={probs} logits={logits} grad={grad} delta={last?.delta} />
        </div>
        <div style={{ flex: "1 1 170px", minWidth: 0, maxWidth: 260, margin: "0 auto" }}>
          <LossCurve p={shown[TARGET]} history={history} />
        </div>
      </div>
      <Callout color={C.apple}>
        {history.length === 0 ? (
          <>The model gives <b>apple</b> only {pct(p)} and prefers <b>pear</b>. Loss = −log {p.toFixed(2)} = <b>{loss.toFixed(2)}</b>. Press <b>Train step</b> to nudge the scores against the gradient.</>
        ) : p > 0.97 ? (
          <>Step {history.length}: p(apple) = {pct(p)}, loss <b>{loss.toFixed(3)}</b>. The gradient is now almost zero, so the steps become tiny. This example is learned; in real training millions of other examples pull the weights in other directions too.</>
        ) : (
          <>Step {history.length}: apple’s score moved <b>{sgn(last.delta[TARGET])}</b>, every other score moved down in proportion to its probability. p(apple) {pct(last.p)} → <b>{pct(p)}</b>, loss {last.loss.toFixed(2)} → <b>{loss.toFixed(2)}</b>.</>
        )}
      </Callout>
      <div className="row">
        <Button onClick={step} disabled={p > 0.995}>Train step ▸</Button>
        <Button variant="secondary" onClick={reset} disabled={!history.length}>Reset</Button>
        <span className="caption">step {history.length} · learning rate {ETA} · next step would give p(apple) ≈ {pct(nextP)}</span>
      </div>
      <p className="caption" style={{ margin: 0 }}>Real vocabularies hold ~100k tokens, not six, and the scores come out of the whole network. The next step shows how the gradient flows back into all of those weights.</p>
    </div>
  );
}

function ProbBars({ shown, probs, logits, grad, delta }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const W = 370, rowH = 31, top = 30, H = top + CANDS.length * rowH + 4;
  const pb = { x: 122, w: 80 };
  const gc = 294, gh = 34;
  return (
    <div style={{ position: "relative" }} ref={tipEl}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }} role="img" aria-label="Predicted probabilities and gradients">
        <text x={4} y={14} fontSize={10} fill={C.muted}>TOKEN</text>
        <text x={104} y={14} fontSize={10} fill={C.muted} textAnchor="end">SCORE</text>
        <text x={pb.x} y={14} fontSize={10} fill={C.muted}>PROBABILITY</text>
        <text x={gc + 6} y={14} fontSize={10} fill={C.muted} textAnchor="middle">GRADIENT p − y</text>
        <line x1={gc} x2={gc} y1={top - 6} y2={H - 2} stroke={C.line} strokeWidth={1} />
        {CANDS.map((c, i) => {
          const y = top + i * rowH;
          const isT = i === TARGET;
          const col = isT ? C.apple : C.ink2;
          const g = grad[i];
          const gw = Math.abs(g) * gh;
          const d = delta?.[i];
          return (
            <g key={c} {...tipOn(`${c}: score ${logits[i].toFixed(2)} · p ${pct(probs[i])} · gradient ${sgn(g)}`)}>
              <rect x={0} y={y - 4} width={W} height={rowH - 2} fill={isT ? C.appleTint : "transparent"} rx={6} />
              <text x={8} y={y + 15} fontSize={13} fontWeight={isT ? 700 : 400} fill={isT ? C.apple : C.ink}>{c}{isT ? " ✓" : ""}</text>
              <text x={104} y={y + 15} fontSize={12} fill={C.ink} textAnchor="end">{logits[i].toFixed(2)}</text>
              {d != null && Math.abs(d) > 0.005 && (
                <text x={107} y={y + 14} fontSize={8} fill={C.muted}>{d > 0 ? "▲" : "▼"}</text>
              )}
              <rect x={pb.x} y={y + 6} width={pb.w} height={10} rx={5} fill={C.line2} />
              <rect x={pb.x} y={y + 6} width={Math.max(5, shown[i] * pb.w)} height={10} rx={5} fill={col} opacity={isT ? 1 : 0.55} />
              <text x={pb.x + pb.w + 6} y={y + 15} fontSize={11} fill={C.ink}>{pct(shown[i])}</text>
              <rect x={g < 0 ? gc - gw : gc} y={y + 6} width={Math.max(2, gw)} height={10} rx={3} fill={col} opacity={isT ? 1 : 0.55} />
              <text x={W - 2} y={y + 15} fontSize={11} fill={isT ? C.apple : C.ink2} fontWeight={isT ? 700 : 400} textAnchor="end">{sgn(g)}</text>
            </g>
          );
        })}
      </svg>
      {tipNode}
      <Caption style={{ marginTop: 4 }}>y = 1 for the correct token, 0 otherwise. Update: score ← score − η × gradient, so <b style={{ color: C.apple }}>apple</b> rises and the rest fall.</Caption>
    </div>
  );
}

function LossCurve({ p, history }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const W = 230, H = 210, pad = { l: 30, r: 12, t: 22, b: 30 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b, YM = 4;
  const X = (q) => pad.l + q * iw;
  const Y = (l) => pad.t + ih - (Math.min(YM, l) / YM) * ih;
  const pts = [];
  for (let q = Math.exp(-YM); q <= 1.0001; q += 0.01) pts.push(`${X(q).toFixed(1)},${Y(-Math.log(q)).toFixed(1)}`);
  const l = -Math.log(Math.max(1e-6, p));
  const cx = X(p), cy = Y(l);
  return (
    <div style={{ position: "relative" }} ref={tipEl}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }} role="img" aria-label="Loss as a function of the probability of the correct token">
        {[1, 2, 3, 4].map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke={C.line2} />
            <text x={pad.l - 6} y={Y(t) + 3.5} fontSize={10} fill={C.muted} textAnchor="end">{t}</text>
          </g>
        ))}
        <line x1={pad.l} x2={W - pad.r} y1={Y(0)} y2={Y(0)} stroke={C.line} />
        {[0, 0.5, 1].map((t) => <text key={t} x={X(t)} y={Y(0) + 13} fontSize={10} fill={C.muted} textAnchor="middle">{t}</text>)}
        <text x={pad.l + iw / 2} y={H - 4} fontSize={10} fill={C.muted} textAnchor="middle">p(apple)</text>
        <text x={4} y={12} fontSize={10} fill={C.muted}>loss = −log p</text>
        <polyline points={pts.join(" ")} fill="none" stroke={C.ink2} strokeWidth={2} strokeLinecap="round" />
        {history.map((h, i) => (
          <circle key={i} cx={X(h.p)} cy={Y(h.loss)} r={5} fill={C.surface} stroke={C.muted} strokeWidth={1.5}
            {...tipOn(`step ${i}: p ${pct(h.p)} · loss ${h.loss.toFixed(2)}`)} />
        ))}
        <line x1={cx} x2={cx} y1={cy} y2={Y(0)} stroke={C.apple} strokeDasharray="3 3" strokeWidth={1} />
        <line x1={pad.l} x2={cx} y1={cy} y2={cy} stroke={C.apple} strokeDasharray="3 3" strokeWidth={1} />
        <circle cx={cx} cy={cy} r={7} fill={C.apple} stroke={C.surface} strokeWidth={2} {...tipOn(`now: p ${pct(p)} · loss ${l.toFixed(2)}`)} />
        <text x={Math.min(cx + 10, W - 62)} y={Math.max(cy - 10, pad.t + 4)} fontSize={11} fontWeight={700} fill={C.apple}>loss {l.toFixed(2)}</text>
      </svg>
      {tipNode}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Part B: gradient descent on a 2-weight loss landscape.
// L(w) = ½(λ1·u² + λ2·v²), (u,v) = w − w* rotated by θ. A stretched valley:
// steep across (λ2), shallow along (λ1). GD oscillates for η > 1/λ2 and
// diverges for η > 2/λ2.
// ---------------------------------------------------------------------------
const TH = Math.PI / 6, L1 = 1, L2 = 8, CX = 0.6, CY = -0.5;
const cos = Math.cos(TH), sin = Math.sin(TH);
const toUV = (x, y) => { const dx = x - CX, dy = y - CY; return [cos * dx + sin * dy, -sin * dx + cos * dy]; };
const fromUV = (u, v) => [CX + cos * u - sin * v, CY + sin * u + cos * v];
const lossAt = (x, y) => { const [u, v] = toUV(x, y); return 0.5 * (L1 * u * u + L2 * v * v); };
const gradAt = (x, y) => { const [u, v] = toUV(x, y); return [L1 * u * cos - L2 * v * sin, L1 * u * sin + L2 * v * cos]; };
const MAX_STEPS = 60;
const DOM = 3; // plot shows -3..3 on both axes
const START = fromUV(-3.2, 0.6);
const LEVELS = [0.1, 0.4, 1, 2, 3.5, 5.5, 8, 11, 15, 20];
const PRESETS = [
  { lr: 0.02, label: "too small" },
  { lr: 0.1, label: "steady" },
  { lr: 0.235, label: "near the edge" },
  { lr: 0.26, label: "too big" },
];
const offMap = ([x, y]) => Math.abs(x) > DOM + 0.8 || Math.abs(y) > DOM + 0.8;
const nextPoint = ([x, y], eta) => { const [gx, gy] = gradAt(x, y); return [x - eta * gx, y - eta * gy]; };
const done = (pts) => pts.length > MAX_STEPS || offMap(pts[pts.length - 1]) || lossAt(...pts[pts.length - 1]) < 1e-5;
const fullPath = (s, eta) => {
  const out = [s];
  while (!done(out)) out.push(nextPoint(out[out.length - 1], eta));
  return out;
};

function ticksFor(L0) {
  const st = L0 > 12 ? 5 : L0 > 4 ? 2 : L0 > 1.5 ? 0.5 : 0.2;
  const out = [];
  for (let t = 0; t <= L0 * 1.12; t += st) out.push(+t.toFixed(2));
  return out;
}

function verdict(path, lr) {
  const ls = path.map(([x, y]) => lossAt(x, y));
  const last = ls[ls.length - 1];
  if (!isFinite(last) || last > ls[0] * 1.05 || offMap(path[path.length - 1])) return { text: "✗ diverging: overshoots more each step", color: C.bad };
  if (last < 0.01) return { text: `✓ converged in ${ls.findIndex((l) => l < 0.01)} steps`, color: C.good };
  if (path.length < 2) return { text: "ready: press Run", color: C.muted };
  if (lr > 1 / L2) return { text: "zig-zagging across the valley", color: C.amber };
  if (lr < 0.05) return { text: "crawling: steps are tiny", color: C.amber };
  return { text: "heading downhill…", color: C.ink2 };
}

function Downhill() {
  const reduced = useReducedMotion();
  const [lr, setLr] = useState(0.1);
  const [start, setStart] = useState(START);
  const [path, setPath] = useState(() => (reduced ? fullPath(START, 0.1) : [START]));
  const [running, setRunning] = useState(!reduced); // play once on arrival
  const [acc, setAcc] = useState(0);
  const [seed, setSeed] = useState(1);


  useAnimationFrame((dt) => {
    const t = acc + dt;
    if (t < 1 / 14) { setAcc(t); return; }
    setAcc(0);
    const next = [...path, nextPoint(path[path.length - 1], lr)];
    setPath(next);
    if (done(next)) setRunning(false);
  }, running);

  const run = (s = start, eta = lr) => {
    if (reduced) { setPath(fullPath(s, eta)); setRunning(false); return; }
    setPath([s]); setAcc(0); setRunning(true);
  };
  const changeLr = (v) => { setLr(v); run(start, v); };
  const randomise = () => {
    const r = rng(seed * 7919 + 13); setSeed(seed + 1);
    let s;
    for (let k = 0; k < 20; k++) {
      const u = (r() < 0.5 ? -1 : 1) * (2 + r() * 1.3), v = (r() < 0.5 ? -1 : 1) * (0.3 + r() * 0.6);
      s = fromUV(u, v);
      if (Math.abs(s[0]) < DOM - 0.2 && Math.abs(s[1]) < DOM - 0.2) break;
    }
    setStart(s); run(s, lr);
  };
  const stepOnce = () => { setRunning(false); if (!done(path)) setPath([...path, nextPoint(path[path.length - 1], lr)]); };

  const losses = path.map(([x, y]) => lossAt(x, y));
  const L0 = losses[0];
  const v = verdict(path, lr);

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ alignItems: "flex-start", gap: 18 }}>
        <div style={{ flex: "1 1 270px", minWidth: 0, maxWidth: 340, margin: "0 auto" }}>
          <Landscape path={path} />
        </div>
        <div className="stack" style={{ flex: "1 1 220px", minWidth: 0, gap: 10 }}>
          <div>
            <Label>Loss over steps</Label>
            <MiniLine w={260} h={130} xMax={MAX_STEPS} yMax={L0 * 1.15} yTicks={ticksFor(L0)} fmtY={(t) => (Number.isInteger(t) ? t.toFixed(0) : t.toFixed(1))}
              xLabel="step" series={[{ values: losses, color: C.apple }]}
              tipAt={(i) => `step ${i}: loss ${isFinite(losses[i]) && losses[i] < 1e4 ? losses[i].toFixed(3) : "off the chart"}`} />
          </div>
          <div>
            <div style={{ fontSize: 14, fontWeight: 600, color: v.color }} aria-live="polite">{v.text}</div>
            <div className="caption">step {path.length - 1} · loss {losses[losses.length - 1] < 1e4 ? losses[losses.length - 1].toFixed(3) : "huge"}</div>
          </div>
          <Slider label="learning rate η" value={lr} min={0.01} max={0.3} step={0.005} onChange={changeLr} color={C.amber}
            format={(x) => x.toFixed(3)} ticks={["0.01", "0.30"]} />
          <div className="row" style={{ gap: 6 }}>
            {PRESETS.map((p) => (
              <Button key={p.label} small variant={lr === p.lr ? "primary" : "secondary"} aria-pressed={lr === p.lr} onClick={() => changeLr(p.lr)}>{p.label}</Button>
            ))}
          </div>
        </div>
      </div>
      <div className="row">
        <Button onClick={() => run()}>{running ? "Restart" : "Run ▸"}</Button>
        <Button variant="secondary" onClick={stepOnce} disabled={done(path)}>One step</Button>
        <Button variant="secondary" onClick={randomise}>Randomise start</Button>
      </div>
      <p className="caption" style={{ margin: 0 }}>Each step: w ← w − η × ∇L. The valley is steep across and shallow along, as real loss surfaces are in many directions. The steep direction sets the speed limit: the fastest learning rate sits just below the one that blows up, which is why it needs tuning. A real model has billions of weights, not two, but the same rule moves all of them.</p>
    </div>
  );
}

function Landscape({ path }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const S = 300, k = S / (2 * DOM);
  const sx = (x) => (x + DOM) * k, sy = (y) => (DOM - y) * k;
  const deg = (-TH * 180) / Math.PI;
  const inside = (p) => Math.abs(p[0]) <= DOM && Math.abs(p[1]) <= DOM;
  const ball = path[path.length - 1];
  const off = !inside(ball);
  const bx = Math.max(6, Math.min(S - 6, sx(ball[0]))), by = Math.max(6, Math.min(S - 6, sy(ball[1])));
  const shown = path.map((p) => [Math.max(-DOM * 3, Math.min(DOM * 3, p[0])), Math.max(-DOM * 3, Math.min(DOM * 3, p[1]))]);
  return (
    <div style={{ position: "relative" }} ref={tipEl}>
      <svg viewBox={`-2 -2 ${S + 4} ${S + 4}`} width="100%" style={{ display: "block", touchAction: "pan-y" }} role="img" aria-label="Contour map of the loss over two weights, with the path taken by gradient descent">
        <defs><clipPath id="learn-land"><rect x={0} y={0} width={S} height={S} rx={8} /></clipPath></defs>
        <rect x={0} y={0} width={S} height={S} rx={8} fill={C.surface2} stroke={C.line} />
        <g clipPath="url(#learn-land)">
          {[...LEVELS].reverse().map((c, i) => (
            <ellipse key={c} cx={sx(CX)} cy={sy(CY)} rx={Math.sqrt((2 * c) / L1) * k} ry={Math.sqrt((2 * c) / L2) * k}
              transform={`rotate(${deg} ${sx(CX)} ${sy(CY)})`} fill={C.amber} fillOpacity={0.05 + i * 0.005} stroke={C.muted} strokeOpacity={0.45} strokeWidth={1} />
          ))}
          <polyline points={shown.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ")} fill="none" stroke={C.apple} strokeWidth={2} strokeLinejoin="round" opacity={0.85} />
          {shown.map((p, i) => i < path.length - 1 && (
            <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={3} fill={C.apple} opacity={0.6}
              {...tipOn(`step ${i}: w = (${path[i][0].toFixed(2)}, ${path[i][1].toFixed(2)}) · loss ${lossAt(...path[i]).toFixed(3)}`)} />
          ))}
        </g>
        <g transform={`translate(${sx(CX)} ${sy(CY)})`}>
          <line x1={-5} x2={5} y1={-5} y2={5} stroke={C.ink} strokeWidth={2} />
          <line x1={-5} x2={5} y1={5} y2={-5} stroke={C.ink} strokeWidth={2} />
          <text x={8} y={16} fontSize={10} fill={C.ink2}>lowest loss</text>
        </g>
        <circle cx={sx(path[0][0])} cy={sy(path[0][1])} r={5} fill="none" stroke={C.ink2} strokeWidth={1.5} />
        <text x={sx(path[0][0])} y={sy(path[0][1]) - 9} fontSize={10} fill={C.ink2} textAnchor="middle">start</text>
        <circle cx={bx} cy={by} r={8} fill={C.apple} stroke={C.surface} strokeWidth={2.5} />
        {off && <text x={Math.min(S - 60, Math.max(60, bx))} y={by < S / 2 ? by + 24 : by - 22} textAnchor="middle" fontSize={11} fontWeight={700} fill={C.bad}>✗ off the map</text>}
        <text x={S - 6} y={S - 8} fontSize={10} fill={C.muted} textAnchor="end">weight 1 →</text>
        <text x={10} y={14} fontSize={10} fill={C.muted}>↑ weight 2</text>
      </svg>
      {tipNode}
      <div style={{ marginTop: 6 }}><Legend items={[{ label: "equal-loss contours", color: C.amber }, { label: "weights’ path", color: C.apple }]} /></div>
    </div>
  );
}

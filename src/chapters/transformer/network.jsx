import { useState } from "react";
import { C } from "../../theme.js";
import { Term, Button, Slider, Segmented, Caption, Label, Legend } from "../../ui/index.js";
import { useAnimationFrame, useReducedMotion, useElementWidth } from "../../lib/hooks.js";
import { DATA, MAX_HIDDEN, initNet, forward, evaluate, step } from "./network-net.js";
import { NeuronTab } from "./network-neuron.jsx";
import { MatrixTab } from "./network-matrix.jsx";

export const meta = {
  title: "What a neural network does",
  lede: "Weighted sums, a bend, and layers of them. The building block of everything inside the model.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>Embeddings turned each token into a <Term k="vector">vector</Term>. Everything the model does from here on is arithmetic on vectors like that, organised as a <Term k="neural network">neural network</Term>. Its basic unit is the <Term k="neuron">neuron</Term>: multiply each input by a <Term k="weight">weight</Term>, add the results up, add a <Term k="bias">bias</Term>, then pass the total through a <Term k="nonlinearity">nonlinearity</Term>. The usual one, ReLU, keeps positive totals and turns negative ones into 0 (GELU, used in most language models, is a smoothed version).</p>
      <p>That makes a neuron a <b>detector</b> for one pattern. The weighted sum is a <Term k="dot product">dot product</Term>: it is large when the inputs line up with the weights, and only then does the neuron switch on. In the first tab, a neuron reads a few features of <b style={{ color: C.apple }}>apple</b> in context and fires for the <b style={{ color: C.tech }}>tech</b> sense, not the <b style={{ color: C.fruit }}>fruit</b> one. The weights and biases are the model’s learned numbers, its <Term k="parameter">parameters</Term>. Nobody sets them by hand: training does, covered in <a href="#/learning">How it learns</a>. Here you can play trainer with the sliders.</p>
      <p>A <Term k="layer">layer</Term> is many neurons reading the same input, each with its own weights. Stack every neuron’s weights as the rows of a grid and the whole layer is one matrix multiplication: input vector × weight matrix, plus a vector of biases. Stack layers, and the neurons of the next layer read the detections of the one before, so they can detect <i>combinations</i>: “near tech words <i>and</i> capitalised <i>and not</i> near food words”.</p>
      <p>Why the bend? Without it, a weighted sum of weighted sums is just another weighted sum: any stack of layers collapses into one linear function, which can only ever split the space with a straight line. In the second tab, switch the nonlinearity off and train: no number of neurons helps. Switch it back on and each ReLU neuron adds a fold along its own line. With enough neurons, folds can carve out almost any shape, and in principle approximate almost any function.</p>
      <p>Every part of a transformer is built from these pieces. In the next step, <Term k="attention">attention</Term> makes its query, key and value vectors by multiplying each token’s vector by learned weight matrices. The <Term k="MLP">MLP</Term> inside each transformer block is exactly a two-layer network like the one here: it widens the vector about 4× (say 4,096 numbers to 16,384), applies the nonlinearity, then narrows it back, separately for each token. When a model is said to have “7 billion parameters”, that means 7 billion weights and biases like the ones on these sliders.</p>
      <p className="aside">Real neurons rarely detect one tidy, nameable thing: a model has to track far more patterns than it has neurons, so most patterns are spread across many neurons and each neuron takes part in many. The name comes from a loose analogy with brain cells. Our features, the 2D plane and its points are illustrative; real inputs have thousands of dimensions. The training in tab 2 is real gradient descent on this toy data.</p>
    </>
  );
}

// ---------------------------------------------------------------------------
const STEPS_PER_FRAME = 2;
const MAX_STEPS = 1500;
const LR = 0.5;
const LO = -1.15, HI = 1.15; // plane extent

export function Visual() {
  const [tab, setTab] = useState("neuron");
  const net = useNetState();
  return (
    <div className="stack">
      <Segmented ariaLabel="Choose view" value={tab} onChange={(t) => { setTab(t); net.pause(); }}
        options={[{ value: "neuron", label: "One neuron" }, { value: "net", label: "A network" }, { value: "matrix", label: "As a matrix" }]} />
      {tab === "neuron" && <NeuronTab />}
      {tab === "net" && <NetworkTab net={net} />}
      {tab === "matrix" && <MatrixTab net={net} />}
    </div>
  );
}

/** All the state of the trainable network, shared by tabs 2 and 3. */
function useNetState() {
  const reduced = useReducedMotion();
  const [n, setNState] = useState(4);
  const [bend, setBendState] = useState(true);
  const [P, setP] = useState(() => initNet(4));
  const [steps, setSteps] = useState(0);
  const [hist, setHist] = useState(() => [evaluate(initNet(4), true).loss]);
  const [training, setTraining] = useState(false);
  const [sel, setSel] = useState(null);
  const [probe, setProbe] = useState({ x: 0.42, y: 0.3 });

  const restart = (nn, bb) => {
    const Q = initNet(nn);
    setP(Q); setSteps(0); setHist([evaluate(Q, bb).loss]); setTraining(false);
  };
  const setN = (v) => { setNState(v); if (sel !== null && sel >= v) setSel(null); restart(v, bend); };
  const setBend = (b) => { setBendState(b); restart(n, b); };

  // Advance k steps from (P, steps, hist); returns the new state and whether to stop.
  const advance = (Q, s, h, k) => {
    let q = Q, ss = s, hh = h, stop = false;
    for (let i = 0; i < k; i++) {
      q = step(q, bend, LR); ss++;
      if (ss % 4 === 0) {
        const L = evaluate(q, bend).loss;
        hh = [...hh, L];
        const back = hh.length > 26 ? hh[hh.length - 26] : Infinity; // ~100 steps ago
        if (L < 0.02 || ss >= MAX_STEPS || back - L < 5e-4) { stop = true; break; }
      }
    }
    return { q, ss, hh, stop };
  };

  useAnimationFrame(() => {
    const r = advance(P, steps, hist, STEPS_PER_FRAME);
    setP(r.q); setSteps(r.ss); setHist(r.hh);
    if (r.stop) setTraining(false);
  }, training);

  const train = () => {
    if (training) { setTraining(false); return; }
    const fresh = steps >= MAX_STEPS || evaluate(P, bend).loss < 0.02;
    const Q = fresh ? initNet(n) : P, s0 = fresh ? 0 : steps, h0 = fresh ? [evaluate(Q, bend).loss] : hist;
    if (reduced) {
      const r = advance(Q, s0, h0, MAX_STEPS);
      setP(r.q); setSteps(r.ss); setHist(r.hh);
      return;
    }
    if (fresh) { setP(Q); setSteps(0); setHist(h0); }
    setTraining(true);
  };

  const ev = evaluate(P, bend);
  return { n, setN, bend, setBend, P, steps, hist, training, train, reset: () => restart(n, bend), pause: () => setTraining(false), sel, setSel, probe, setProbe, ev };
}

// ---------------------------------------------------------------------------
// Tab 2: a 2 -> N -> 1 network learning to split tech from fruit on a plane.
// ---------------------------------------------------------------------------
function NetworkTab({ net }) {
  const [attachSize, width] = useElementWidth(600);
  const W = Math.max(260, width);
  const side = W >= 520;
  const diagW = side ? 168 : W;
  const S = side ? Math.min(420, W - diagW - 16) : Math.min(W, 380);
  const { n, bend, P, ev, sel, steps, training } = net;
  const verdict = !bend
    ? "Nonlinearity off: whatever you train, the boundary stays one straight line."
    : steps === 0
      ? "Press Train. The shading is the network’s current guess for the whole plane. Tap a hidden neuron to see its line, or the plane to move the apple point."
      : n < 3 && ev.acc < 0.99
        ? `${n === 1 ? "One neuron gives one fold" : "Two folds"}: not enough to wrap around the tech cluster. Add neurons.`
        : ev.acc >= 0.99 ? "Every point on the right side. The bent boundary comes from the neurons’ folds added together." : "Training…";
  const selInfo = sel !== null && sel < n ? neuronInfo(P, sel, bend) : null;

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}>
        <div style={{ display: "flex", flexDirection: side ? "row" : "column", gap: side ? 16 : 8, alignItems: side ? "center" : "stretch" }}>
          <Diagram net={net} w={diagW} h={side ? S : 136} vertical={!side} />
          <Plane net={net} size={S} />
        </div>
      </div>
      <div className="row" style={{ gap: 10 }}>
        <Button onClick={net.train}>{training ? "❚❚ Pause" : steps > 0 && ev.loss >= 0.02 && steps < MAX_STEPS ? "▶ Keep training" : "▶ Train"}</Button>
        <Button variant="secondary" small onClick={net.reset} disabled={steps === 0 && !training}>Reset</Button>
        <Readout net={net} />
      </div>
      <div style={{ minHeight: 54 }}>
        <Caption style={{ color: C.ink2 }}>{selInfo || verdict}</Caption>
      </div>
      <div className="row" style={{ gap: 12, alignItems: "flex-end" }}>
        <div style={{ flex: "1 1 170px", minWidth: 150 }}>
          <Slider label="hidden neurons" value={n} min={1} max={MAX_HIDDEN} step={1} onChange={net.setN} color={C.violet} />
        </div>
        <div className="row" style={{ gap: 8 }}>
          <Label>bend</Label>
          <Segmented ariaLabel="Nonlinearity" value={bend} onChange={net.setBend}
            options={[{ value: true, label: "ReLU on" }, { value: false, label: "off" }]} />
        </div>
      </div>
      <Legend items={[{ label: "tech sense", color: C.tech }, { label: "fruit sense", color: C.fruit }, { label: "+ weight", color: C.violet }, { label: "− weight", color: C.amber }]} />
    </div>
  );
}

function neuronInfo(P, i, bend) {
  const [a, b] = P.W1[i];
  const out = P.w2[i];
  const f = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);
  return (
    <>
      <b style={{ color: C.ink }}>Neuron {i + 1}</b>: {f(a)}·x₁ {f(b)}·x₂ {f(P.b1[i])}.{" "}
      {bend ? "Switches on in the shaded half, off (0) beyond the line" : "No bend: it just passes its sum on, so it adds a straight ramp"}; its output weight {f(out)} {out >= 0 ? "pushes towards tech" : "pushes towards fruit"}.
    </>
  );
}

function Readout({ net }) {
  const { steps, ev, hist } = net;
  const w = 96, h = 34;
  const max = Math.max(0.8, ...hist);
  const pts = hist.map((L, i) => `${(hist.length < 2 ? 0 : (i / (hist.length - 1)) * w).toFixed(1)},${(2 + (1 - L / max) * (h - 4)).toFixed(1)}`).join(" ");
  return (
    <div className="row" style={{ gap: 10, marginLeft: "auto", fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted }} aria-live="polite">
      <svg width={w} height={h} role="img" aria-label={`loss curve, now ${ev.loss.toFixed(2)}`} style={{ display: "block" }}>
        <line x1={0} x2={w} y1={h - 1} y2={h - 1} stroke={C.line} />
        <polyline points={pts} fill="none" stroke={C.ink2} strokeWidth={1.6} strokeLinejoin="round" />
      </svg>
      <span>step <b style={{ color: C.ink }}>{steps}</b><br />loss <b style={{ color: C.ink }}>{ev.loss.toFixed(2)}</b> · <b style={{ color: C.ink }}>{Math.round(ev.acc * 100)}%</b> right</span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Network diagram: inputs -> hidden -> output, edges = weights.
// ---------------------------------------------------------------------------
function Diagram({ net, w, h, vertical }) {
  const { n, P, bend, probe, sel, setSel } = net;
  const f = forward(P, probe.x, probe.y, bend);
  const maxH = Math.max(1e-6, ...f.h.map(Math.abs));
  const maxW1 = Math.max(1e-6, ...P.W1.flat().map(Math.abs));
  const maxW2 = Math.max(1e-6, ...P.w2.map(Math.abs));
  const r = 14;
  // positions
  let inPos, hidPos, outPos, labels;
  if (vertical) {
    const left = 58, span = w - left;
    const yIn = 22, yHid = h / 2 + 4, yOut = h - 20;
    const spread = (k, gap) => Array.from({ length: k }, (_, i) => left + span / 2 + (i - (k - 1) / 2) * gap);
    const gap = Math.min(46, span / n);
    inPos = spread(2, 80).map((x) => ({ x, y: yIn }));
    hidPos = spread(n, gap).map((x) => ({ x, y: yHid }));
    outPos = { x: left + span / 2, y: yOut };
    labels = [{ x: 0, y: yIn + 4, t: "inputs" }, { x: 0, y: yHid + 4, t: "hidden" }, { x: 0, y: yOut + 4, t: "output" }];
  } else {
    const top = 26, span = h - top - 6;
    const spread = (k, gap) => Array.from({ length: k }, (_, i) => top + span / 2 + (i - (k - 1) / 2) * gap);
    const gap = Math.min(46, span / n);
    inPos = spread(2, 90).map((y) => ({ x: 20, y }));
    hidPos = spread(n, gap).map((y) => ({ x: w / 2, y }));
    outPos = { x: w - 22, y: top + span / 2 };
    labels = [{ x: 4, y: 13, t: "in" }, { x: w / 2, y: 13, t: "hidden", mid: true }, { x: w, y: 13, t: "out", end: true }];
  }
  const edge = (a, b, wt, max, key) => (
    <line key={key} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={wt >= 0 ? C.violet : C.amber}
      strokeWidth={0.7 + 4.5 * Math.min(1, Math.abs(wt) / max)} strokeOpacity={0.75} strokeLinecap="round" />
  );
  const toggle = (i) => setSel(sel === i ? null : i);
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} style={{ display: "block", flex: "0 0 auto", maxWidth: "100%" }}
      role="group" aria-label={`Network diagram: 2 inputs, ${n} hidden neurons, 1 output. Edge thickness is weight size; violet positive, amber negative.`}>
      {labels.map((l) => (
        <text key={l.t} x={l.x} y={l.y} fontSize={11.5} fill={C.muted} textAnchor={l.mid ? "middle" : l.end ? "end" : "start"}>{l.t}</text>
      ))}
      <g aria-hidden="true">
        {hidPos.map((hp, i) => [0, 1].map((j) => edge(inPos[j], hp, P.W1[i][j], maxW1, `a${i}${j}`)))}
        {hidPos.map((hp, i) => edge(hp, outPos, P.w2[i], maxW2, `b${i}`))}
      </g>
      {inPos.map((p, j) => (
        <g key={j} aria-hidden="true">
          <circle cx={p.x} cy={p.y} r={r} fill={C.surface} stroke={C.ink2} strokeWidth={1.3} />
          <text x={p.x} y={p.y + 4} textAnchor="middle" fontSize={12} fill={C.ink} fontWeight={700}>x{j === 0 ? "₁" : "₂"}</text>
        </g>
      ))}
      {hidPos.map((p, i) => {
        const a = f.h[i], on = sel === i;
        const rr = Math.sqrt(Math.min(1, Math.abs(a) / maxH)) * (r - 2);
        return (
          <g key={i} role="button" tabIndex={0} aria-pressed={on} style={{ cursor: "pointer", outline: "none" }}
            aria-label={`Hidden neuron ${i + 1}, output ${a.toFixed(2)} for the apple point. ${on ? "Selected." : "Select to show its line."}`}
            onClick={() => toggle(i)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(i); } }}>
            <rect x={p.x - 17} y={p.y - 17} width={34} height={34} fill="transparent" />
            <circle cx={p.x} cy={p.y} r={r} fill={C.surface} stroke={on ? C.ink : C.ink2} strokeWidth={on ? 2.6 : 1.3} />
            {rr > 0.5 && <circle cx={p.x} cy={p.y} r={rr} fill={a >= 0 ? C.apple : C.muted} fillOpacity={0.45} />}
            <text x={p.x} y={p.y + 4} textAnchor="middle" fontSize={11.5} fill={C.ink} fontWeight={on ? 700 : 400}>{i + 1}</text>
          </g>
        );
      })}
      <g aria-hidden="true">
        <circle cx={outPos.x} cy={outPos.y} r={r + 1} fill={f.p > 0.5 ? C.techTint : C.fruitTint} stroke={f.p > 0.5 ? C.tech : C.fruit} strokeWidth={2} />
        <text x={outPos.x} y={outPos.y + 4} textAnchor="middle" fontSize={11} fill={C.ink} fontWeight={700}>{Math.round(f.p * 100)}</text>
      </g>
      {vertical && (
        <text x={outPos.x + r + 8} y={outPos.y + 4} fontSize={11.5} fill={C.ink2}>% tech</text>
      )}
    </svg>
  );
}

// ---------------------------------------------------------------------------
// The plane: shaded decision regions, the 0.5 boundary, data, neuron lines.
// ---------------------------------------------------------------------------
function Plane({ net, size }) {
  const { n, P, bend, probe, setProbe, sel } = net;
  const S = size, pad = 0;
  const X = (x) => pad + ((x - LO) / (HI - LO)) * S;
  const Y = (y) => pad + ((HI - y) / (HI - LO)) * S;
  const G = S < 340 ? 28 : 34;
  const cs = S / G;
  // network output at grid corners
  const vals = [];
  for (let i = 0; i <= G; i++) {
    const row = [];
    const y = HI - (i / G) * (HI - LO);
    for (let j = 0; j <= G; j++) row.push(forward(P, LO + (j / G) * (HI - LO), y, bend).out);
    vals.push(row);
  }
  const cells = [];
  for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
    const v = (vals[i][j] + vals[i][j + 1] + vals[i + 1][j] + vals[i + 1][j + 1]) / 4;
    const p = 1 / (1 + Math.exp(-v));
    const op = Math.min(1, Math.abs(p - 0.5) * 2) * 0.32 + 0.04;
    const x0 = Math.round(j * cs), y0 = Math.round(i * cs);
    cells.push(<rect key={`${i}-${j}`} x={x0} y={y0} width={Math.round((j + 1) * cs) - x0} height={Math.round((i + 1) * cs) - y0} fill={p > 0.5 ? C.tech : C.fruit} fillOpacity={op} />);
  }
  const boundary = contour(vals, G, cs);

  const lines = P.W1.slice(0, n).map((w, i) => clipLine(w[0], w[1], P.b1[i]));
  const selPoly = sel !== null && sel < n ? halfPlane(P.W1[sel][0], P.W1[sel][1], P.b1[sel]) : null;

  const place = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = LO + ((e.clientX - r.left) / r.width) * (HI - LO);
    const y = HI - ((e.clientY - r.top) / r.height) * (HI - LO);
    setProbe({ x: Math.max(LO, Math.min(HI, x)), y: Math.max(LO, Math.min(HI, y)) });
  };
  const onKey = (e) => {
    const d = 0.08;
    const m = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, d], ArrowDown: [0, -d] }[e.key];
    if (!m) return;
    e.preventDefault(); e.stopPropagation();
    setProbe({ x: Math.max(LO, Math.min(HI, probe.x + m[0])), y: Math.max(LO, Math.min(HI, probe.y + m[1])) });
  };
  const fp = forward(P, probe.x, probe.y, bend);
  const wrong = DATA.map((d) => (forward(P, d.x, d.y, bend).p > 0.5 ? 1 : 0) !== d.c);

  return (
    <svg width={S} height={S} viewBox={`0 0 ${S} ${S}`} tabIndex={0} onPointerDown={place} onKeyDown={onKey}
      style={{ display: "block", touchAction: "pan-y", cursor: "crosshair", borderRadius: 6, border: `1px solid ${C.line}`, background: C.surface2, maxWidth: "100%", flex: "0 0 auto", alignSelf: "center", boxSizing: "content-box" }}
      role="application" aria-label={`Decision plane. The network says ${Math.round(fp.p * 100)}% tech at the apple point (${probe.x.toFixed(2)}, ${probe.y.toFixed(2)}). Tap or use arrow keys to move the point.`}>
      <g aria-hidden="true" shapeRendering="crispEdges">{cells}</g>
      {selPoly && <polygon points={selPoly.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} fill={C.amber} fillOpacity={0.16} aria-hidden="true" />}
      {lines.map((L, i) => L && (
        <line key={i} x1={X(L[0][0])} y1={Y(L[0][1])} x2={X(L[1][0])} y2={Y(L[1][1])} aria-hidden="true"
          stroke={sel === i ? C.amber : C.muted} strokeWidth={sel === i ? 2.4 : 1} strokeDasharray={sel === i ? "6 4" : "3 4"} strokeOpacity={sel === i ? 1 : 0.6} />
      ))}
      <path d={boundary} fill="none" stroke={C.ink} strokeWidth={2.2} strokeLinecap="round" aria-hidden="true" />
      <g aria-hidden="true">
        {DATA.map((d, i) => (
          <circle key={i} cx={X(d.x)} cy={Y(d.y)} r={wrong[i] ? 5.5 : 4.5} fill={d.c ? C.tech : C.fruit}
            stroke={wrong[i] ? C.ink : C.surface} strokeWidth={wrong[i] ? 2 : 1.2} />
        ))}
      </g>
      <g aria-hidden="true" transform={`translate(${X(probe.x)},${Y(probe.y)})`}>
        <rect x={-7} y={-7} width={14} height={14} transform="rotate(45)" fill={C.apple} stroke={C.surface} strokeWidth={1.6} />
      </g>
      <text x={S - 6} y={S - 7} textAnchor="end" fontSize={11} fill={C.muted} aria-hidden="true">dim 1 →</text>
      <text x={6} y={15} fontSize={11} fill={C.muted} aria-hidden="true">↑ dim 2</text>
    </svg>
  );
}

// Clip the line a·x + b·y + c = 0 to the plane square. Returns two points or null.
function clipLine(a, b, c) {
  const pts = [];
  const add = (x, y) => { if (x >= LO - 1e-9 && x <= HI + 1e-9 && y >= LO - 1e-9 && y <= HI + 1e-9) pts.push([x, y]); };
  if (Math.abs(b) > 1e-9) { add(LO, -(a * LO + c) / b); add(HI, -(a * HI + c) / b); }
  if (Math.abs(a) > 1e-9) { add(-(b * LO + c) / a, LO); add(-(b * HI + c) / a, HI); }
  if (pts.length < 2) return null;
  pts.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  return [pts[0], pts[pts.length - 1]];
}

// The part of the plane square where a·x + b·y + c > 0 (Sutherland–Hodgman, one edge).
function halfPlane(a, b, c) {
  const sq = [[LO, LO], [HI, LO], [HI, HI], [LO, HI]];
  const val = (p) => a * p[0] + b * p[1] + c;
  const out = [];
  for (let i = 0; i < 4; i++) {
    const p = sq[i], q = sq[(i + 1) % 4];
    const vp = val(p), vq = val(q);
    if (vp > 0) out.push(p);
    if ((vp > 0) !== (vq > 0)) { const t = vp / (vp - vq); out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]); }
  }
  return out.length >= 3 ? out : null;
}

// Marching squares for the 0-level (p = 0.5) of a (G+1)×(G+1) grid of values.
function contour(v, G, cs) {
  let d = "";
  const lerpT = (a, b) => a / (a - b);
  for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
    const tl = v[i][j], tr = v[i][j + 1], br = v[i + 1][j + 1], bl = v[i + 1][j];
    const pts = [];
    if ((tl > 0) !== (tr > 0)) pts.push([(j + lerpT(tl, tr)) * cs, i * cs]);
    if ((tr > 0) !== (br > 0)) pts.push([(j + 1) * cs, (i + lerpT(tr, br)) * cs]);
    if ((bl > 0) !== (br > 0)) pts.push([(j + lerpT(bl, br)) * cs, (i + 1) * cs]);
    if ((tl > 0) !== (bl > 0)) pts.push([j * cs, (i + lerpT(tl, bl)) * cs]);
    for (let k = 0; k + 1 < pts.length; k += 2) d += `M${pts[k][0].toFixed(1)} ${pts[k][1].toFixed(1)}L${pts[k + 1][0].toFixed(1)} ${pts[k + 1][1].toFixed(1)}`;
  }
  return d;
}

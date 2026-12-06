// Tab 1 of "What a neural network does": a single neuron, computed live.
import { useState } from "react";
import { C, FONT } from "../../theme.js";
import { Button, Slider, Segmented, Caption, Label } from "../../ui/index.js";
import { useElementWidth } from "../../lib/hooks.js";

// Three illustrative features of "apple" in context, read from its vector.
const FEATURES = ["near “laptop”", "near “ripe”", "capitalised"];
const CONTEXTS = [
  { id: "laptop", label: "Apple laptop", pre: "my new ", word: "Apple", post: " laptop", x: [0.9, 0.0, 1.0], sense: "tech" },
  { id: "pie", label: "apple pie", pre: "a ripe ", word: "apple", post: " pie", x: [0.0, 0.9, 0.0], sense: "fruit" },
  { id: "tart", label: "Apple tart", pre: "", word: "Apple", post: " tart, served warm", x: [0.1, 0.6, 1.0], sense: "fruit" },
];
const TECH_DETECTOR = { w: [1.5, -1.2, 0.6], b: -0.8 };

const relu = (z) => Math.max(0, z);
const gelu = (z) => 0.5 * z * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3)));
const num = (v) => (v < -0.005 ? "−" : "") + Math.abs(v).toFixed(2);
const sgn = (v) => (v < -0.005 ? "−" : "+") + Math.abs(v).toFixed(2);

export function NeuronTab() {
  const [attachSize, width] = useElementWidth(600);
  const W = Math.max(260, width);
  const side = W >= 560;
  const [ctxId, setCtxId] = useState("laptop");
  const [w, setW] = useState(TECH_DETECTOR.w);
  const [b, setB] = useState(TECH_DETECTOR.b);
  const [act, setAct] = useState("relu");
  const ctx = CONTEXTS.find((c) => c.id === ctxId);
  const prods = ctx.x.map((x, i) => x * w[i]);
  const z = prods.reduce((s, v) => s + v, b);
  const a = act === "relu" ? relu(z) : gelu(z);
  const fires = a > 0.05;
  // how each preset fares with the current weights (so the reader can aim for "tech only")
  const all = CONTEXTS.map((c) => { const zz = c.x.reduce((s, x, i) => s + x * w[i], b); return act === "relu" ? relu(zz) : gelu(zz); });
  const isTechDetector = all.every((v, i) => (CONTEXTS[i].sense === "tech" ? v > 0.3 : v < 0.05));

  const barsW = side ? Math.round(W * 0.56) : W;
  const curveW = side ? W - barsW - 18 : W;
  const setWi = (i) => (v) => setW(w.map((x, j) => (j === i ? v : x)));

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="stack" style={{ gap: 6 }}>
        <Label>apple in context</Label>
        <Segmented ariaLabel="Choose a context" value={ctxId} onChange={setCtxId}
          options={CONTEXTS.map((c) => ({ value: c.id, label: c.label }))} />
      </div>
      <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}>
        <div style={{ display: "flex", flexDirection: side ? "row" : "column", gap: side ? 18 : 10, alignItems: "flex-start" }}>
          <Bars w={barsW} ctx={ctx} wts={w} b={b} prods={prods} z={z} />
          <Curve h={side ? 184 : 160} w={curveW} z={z} a={a} act={act} fires={fires} />
        </div>
      </div>
      <div className="callout" style={{ "--callout": fires ? C.tech : C.line, fontSize: 14.5, padding: "8px 12px" }} aria-live="polite">
        <span style={{ fontFamily: FONT.serif }}>“{ctx.pre}<b style={{ color: C.apple }}>{ctx.word}</b>{ctx.post}”</span>
        {" → "}
        {fires
          ? <><b style={{ color: C.tech }}>fires</b> ({num(a)}): a “tech” signal for the next layer.</>
          : <><b>silent</b> ({num(a)}): this neuron has nothing to say here.</>}
      </div>
      <Label>weights (training sets these)</Label>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "4px 16px", marginTop: -6 }}>
        {FEATURES.map((f, i) => (
          <Slider key={f} label={f} ariaLabel={`weight for ${f}`} value={w[i]} min={-2} max={2} step={0.1} onChange={setWi(i)}
            color={w[i] >= 0 ? C.violet : C.amber} format={sgn} />
        ))}
        <Slider label="bias" value={b} min={-2} max={2} step={0.1} onChange={setB} color={C.ink2} format={sgn} />
      </div>
      <div className="row" style={{ justifyContent: "space-between", gap: 10 }}>
        <div className="row" style={{ gap: 8 }}>
          <Label>bend</Label>
          <Segmented ariaLabel="Nonlinearity" value={act} onChange={setAct}
            options={[{ value: "relu", label: "ReLU" }, { value: "gelu", label: "GELU" }]} />
        </div>
        <Button variant="secondary" small onClick={() => { setW(TECH_DETECTOR.w); setB(TECH_DETECTOR.b); }}
          disabled={w.every((v, i) => v === TECH_DETECTOR.w[i]) && b === TECH_DETECTOR.b}>Reset weights</Button>
      </div>
      <Caption>
        {isTechDetector
          ? "These weights make a tech detector: it fires for the laptop, stays silent for both desserts, even the capitalised “Apple tart”."
          : "Try to make it fire for the laptop only. Training finds weights like that automatically, for billions of neurons at once."}
      </Caption>
    </div>
  );
}

/** input × weight bars, the bias, and their sum. */
function Bars({ w, ctx, wts, b, prods, z }) {
  const max = 3;
  const cx = w / 2, half = w / 2 - 4;
  const X = (v) => cx + (Math.max(-max, Math.min(max, v)) / max) * half;
  const rows = [
    ...FEATURES.map((f, i) => ({ label: f, eq: `${ctx.x[i].toFixed(1)} × ${sgn(wts[i])}`, v: prods[i] })),
    { label: "bias", eq: "", v: b },
  ];
  const rowH = 37, top = 16;
  const sumY = top + rows.length * rowH + 10;
  const H = sumY + 44;
  const bar = (v, y, hgt, color) => (
    <rect x={Math.min(cx, X(v))} y={y} width={Math.max(1.5, Math.abs(X(v) - cx))} height={hgt} rx={2} fill={color} />
  );
  return (
    <svg width={w} height={H} viewBox={`0 0 ${w} ${H}`} style={{ display: "block", flex: "0 0 auto" }} role="img"
      aria-label={`Weighted sum: ${rows.map((r) => `${r.label} ${r.v.toFixed(2)}`).join(", ")}; total ${z.toFixed(2)}.`}>
      <text x={0} y={10} fontSize={11} fill={C.muted}>input × weight</text>
      <text x={w} y={10} fontSize={11} fill={C.muted} textAnchor="end">= adds</text>
      <line x1={cx} x2={cx} y1={top} y2={sumY + 34} stroke={C.line} strokeWidth={1} />
      {rows.map((r, i) => {
        const y = top + i * rowH;
        return (
          <g key={r.label}>
            <text x={0} y={y + 14} fontSize={12} fill={C.ink}>{r.label}</text>
            <text x={w} y={y + 14} fontSize={12} fill={C.muted} textAnchor="end">
              {r.eq && <tspan>{r.eq} = </tspan>}<tspan fill={C.ink} fontWeight={700}>{sgn(r.v)}</tspan>
            </text>
            <rect x={0} y={y + 21} width={w} height={10} rx={2} fill={C.surface2} />
            {bar(r.v, y + 21, 10, r.v >= 0 ? C.violet : C.amber)}
          </g>
        );
      })}
      <line x1={0} x2={w} y1={sumY - 4} y2={sumY - 4} stroke={C.line} />
      <text x={0} y={sumY + 12} fontSize={12.5} fill={C.ink} fontWeight={700}>sum z</text>
      <text x={w} y={sumY + 12} fontSize={12.5} fill={C.ink} fontWeight={700} textAnchor="end">{sgn(z)}</text>
      <rect x={0} y={sumY + 19} width={w} height={14} rx={3} fill={C.surface2} />
      {bar(z, sumY + 19, 14, C.ink2)}
    </svg>
  );
}

/** The activation function, with the neuron's operating point marked. */
function Curve({ w, h, z, a, act, fires }) {
  const H = h, padL = 30, padR = 8, padT = 22, padB = 38;
  const zMin = -3.5, zMax = 3.5, yMin = -0.5, yMax = 3.5;
  const X = (v) => padL + ((v - zMin) / (zMax - zMin)) * (w - padL - padR);
  const Y = (v) => padT + ((yMax - v) / (yMax - yMin)) * (H - padT - padB);
  const f = act === "relu" ? relu : gelu;
  const pts = Array.from({ length: 71 }, (_, i) => { const v = zMin + (i / 70) * (zMax - zMin); return `${X(v).toFixed(1)},${Y(Math.min(yMax, f(v))).toFixed(1)}`; }).join(" ");
  const zc = Math.max(zMin, Math.min(zMax, z)), ac = Math.min(yMax, a);
  const pc = fires ? C.tech : C.muted;
  return (
    <svg width={w} height={H} viewBox={`0 0 ${w} ${H}`} style={{ display: "block", flex: "0 0 auto" }} role="img"
      aria-label={`${act === "relu" ? "ReLU" : "GELU"}: sum ${z.toFixed(2)} becomes output ${a.toFixed(2)}.`}>
      <text x={0} y={12} fontSize={11.5} fill={C.ink} fontWeight={700}>then bend: {act === "relu" ? "ReLU" : "GELU"}</text>
      <text x={w} y={12} fontSize={11} fill={C.muted} textAnchor="end">{act === "relu" ? "negatives → 0" : "smooth ReLU"}</text>
      {[0, 1, 2, 3].map((t) => (
        <g key={t}>
          <line x1={padL} x2={w - padR} y1={Y(t)} y2={Y(t)} stroke={t === 0 ? C.line : C.line2} />
          <text x={padL - 5} y={Y(t) + 4} fontSize={11} fill={C.muted} textAnchor="end">{t}</text>
        </g>
      ))}
      <line x1={X(0)} x2={X(0)} y1={padT} y2={H - padB} stroke={C.line} />
      {[-3, 0, 3].map((t) => <text key={t} x={X(t)} y={H - padB + 15} fontSize={11} fill={C.muted} textAnchor="middle">{t === 0 ? "0" : t > 0 ? `+${t}` : `−${-t}`}</text>)}
      <text x={w - padR} y={H - 3} fontSize={11} fill={C.muted} textAnchor="end">sum z →</text>
      <polyline points={pts} fill="none" stroke={C.ink2} strokeWidth={2.2} strokeLinejoin="round" />
      <line x1={X(zc)} x2={X(zc)} y1={Y(0)} y2={Y(ac)} stroke={pc} strokeDasharray="3 3" strokeWidth={1.5} />
      <line x1={padL} x2={X(zc)} y1={Y(ac)} y2={Y(ac)} stroke={pc} strokeDasharray="3 3" strokeWidth={1.5} />
      <circle cx={X(zc)} cy={Y(ac)} r={6} fill={pc} stroke={C.surface} strokeWidth={2} />
      <text x={X(zc) + (zc < -1.8 ? 10 : -10)} y={Y(ac) - 9} fontSize={12} fill={C.ink} fontWeight={700} textAnchor={zc < -1.8 ? "start" : "end"}>out {num(a)}</text>
    </svg>
  );
}

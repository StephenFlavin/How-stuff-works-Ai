// LoRA, part 2: what it saves. Trainable parameter count and training memory
// for full fine-tuning vs LoRA vs QLoRA on an illustrative decoder-only model.
import { useState } from "react";
import { useWidth } from "./lora-matrices.jsx";
import { C } from "../../theme.js";
import { fmtCompact } from "../../lib/math.js";
import { Slider, Segmented, Caption, Legend, Label, useTip } from "../../ui/index.js";

const MODELS = {
  small: { d: 2048, L: 16, name: "~1B" },
  mid: { d: 4096, L: 32, name: "~7B" },
  big: { d: 8192, L: 80, name: "~65B" },
};
const VOCAB = 32000;
const FFN = 2.6875; // MLP width as a multiple of d (e.g. 11008 / 4096)
const RANKS = [1, 2, 4, 8, 16, 32, 64];

export function countParams(d, L) {
  // per layer: q,k,v,o (4 d^2) + gated MLP (3 matrices of d x 2.69d) ; plus embedding + unembedding
  return L * (4 * d * d + 3 * d * FFN * d) + 2 * VOCAB * d;
}
export function loraParams(d, L, r, target) {
  // a LoRA pair on a (d_in x d_out) matrix adds r*(d_in + d_out) numbers
  const sq = r * (d + d);
  const mlp = r * (d + FFN * d);
  const perLayer = target === "qv" ? 2 * sq : target === "attn" ? 4 * sq : 4 * sq + 3 * mlp;
  return L * perLayer;
}

const GB = (bytes) => bytes / 1e9;
const fmtGB = (g) => (g >= 1000 ? `${(g / 1000).toFixed(1)} TB` : g >= 100 ? `${Math.round(g)} GB` : g >= 10 ? `${g.toFixed(0)} GB` : g >= 1 ? `${g.toFixed(1)} GB` : `${(g * 1000).toFixed(0)} MB`);
const fmtPct = (p) => (p >= 1 ? `${p.toFixed(1)}%` : p >= 0.1 ? `${p.toFixed(2)}%` : `${p.toFixed(3)}%`);

function Waffle({ share }) {
  // 50 x 50 grid: each square = 1/2,500 of the model's weights (0.04%)
  const n = 50, cell = 4, pad = 10, size = n * cell;
  const lit = share * n * n; // may be fractional
  const whole = Math.floor(lit), frac = lit - whole;
  const rows = Math.floor(whole / n), rest = whole % n;
  const few = lit < 40;
  const cx = pad + (rows ? (n * cell) / 2 : Math.max(lit, 1) * cell / 2), cy = pad + (rows ? ((rows + 1) * cell) / 2 : cell / 2);
  return (
    <svg viewBox={`0 0 ${size + 2 * pad} ${size + 2 * pad}`} width="100%" style={{ maxWidth: 220, display: "block" }} role="img"
      aria-label={`Adapter is ${fmtPct(share * 100)} of the model: ${lit.toFixed(1)} of 2,500 squares`}>
      <defs>
        <pattern id="lora-waffle" x={pad} y={pad} width={cell} height={cell} patternUnits="userSpaceOnUse">
          <rect x={0.5} y={0.5} width={cell - 1} height={cell - 1} rx={0.8} fill={C.line} />
        </pattern>
      </defs>
      <rect x={pad} y={pad} width={size} height={size} fill="url(#lora-waffle)" />
      {Array.from({ length: rows }, (_, i) => <rect key={i} x={pad} y={pad + i * cell + 0.5} width={size} height={cell - 1} rx={0.8} fill={C.violet} />)}
      {rest > 0 && <rect x={pad} y={pad + rows * cell + 0.5} width={rest * cell - 0.5} height={cell - 1} rx={0.8} fill={C.violet} />}
      {frac > 0.05 && <rect x={pad + rest * cell + 0.5} y={pad + rows * cell + 0.5} width={Math.max(0.6, frac * (cell - 1))} height={cell - 1} rx={0.5} fill={C.violet} />}
      {few && <ellipse cx={cx} cy={cy} rx={Math.max(9, (Math.max(lit, 1) * cell) / 2 + 6)} ry={9} fill="none" stroke={C.violet} strokeWidth={1.5} />}
    </svg>
  );
}

export function BudgetPanel() {
  const [model, setModel] = useState("mid");
  const [target, setTarget] = useState("qv");
  const [ri, setRi] = useState(3);
  const [quant, setQuant] = useState(false);
  const { ref: attachTip, on: tipOn, node: tipNode } = useTip();
  const { d, L } = MODELS[model];
  const r = RANKS[ri];
  const P = countParams(d, L);
  const a = loraParams(d, L, r, target);
  const share = a / P;

  // training memory, weights + gradients + Adam state (activations excluded)
  const full = { weights: GB(P * 2), opt: GB(P * 14), adapter: 0 };
  const lora = { weights: GB(P * (quant ? 0.55 : 2)), opt: 0, adapter: GB(a * 16) };
  const bars = [
    { name: "Full fine-tune", ...full },
    { name: quant ? "QLoRA" : "LoRA", ...lora },
  ];
  const max = full.weights + full.opt;
  const [attachSize, width] = useWidth();
  const narrow = width < 470;
  const W = narrow ? 340 : 520, x0 = narrow ? 78 : 104, barW = W - x0 - (narrow ? 52 : 64), bh = 22;
  const gpus = [24, 80];
  const sx = (g) => x0 + (g / max) * barW;

  return (
    <div className="stack">
      <div className="row" style={{ gap: 14 }}>
        <div className="stack" style={{ gap: 4 }}>
          <Label>model</Label>
          <Segmented ariaLabel="model size" value={model} onChange={setModel}
            options={Object.entries(MODELS).map(([k, m]) => ({ value: k, label: `${m.name} · d=${m.d}` }))} />
        </div>
        <div className="stack" style={{ gap: 4 }}>
          <Label>adapt which matrices</Label>
          <Segmented ariaLabel="which matrices get adapters" value={target} onChange={setTarget}
            options={[{ value: "qv", label: "q, v" }, { value: "attn", label: "q, k, v, o" }, { value: "all", label: "all linear" }]} />
        </div>
      </div>
      <Slider label="rank r" value={ri} min={0} max={RANKS.length - 1} step={1} onChange={setRi} color={C.violet}
        format={(i) => RANKS[i]} ticks={RANKS.map(String)} ariaLabel="rank r" />

      <div style={{ display: "flex", flexWrap: "wrap", gap: 18, alignItems: "center" }}>
        <div style={{ flex: "0 1 200px", minWidth: 140 }}><Waffle share={share} /></div>
        <div className="stack" style={{ gap: 8, flex: "1 1 230px" }}>
          <div>
            <Label>trainable</Label>
            <div style={{ fontFamily: "var(--font-serif)", fontSize: 30, fontWeight: 700, lineHeight: 1.1 }}>
              <span style={{ color: C.violet }}>{fmtCompact(a)}</span>
              <span style={{ fontSize: 17, color: C.muted, fontWeight: 400 }}> of {fmtCompact(P)}</span>
            </div>
            <div style={{ fontSize: 15, color: C.ink2 }}><b>{fmtPct(share * 100)}</b> of the weights get gradients</div>
          </div>
          <div className="caption">
            {L} layers × {target === "qv" ? "2" : target === "attn" ? "4" : "7"} matrices × r·(d<sub>in</sub>+d<sub>out</sub>).
            Adapter file ≈ {fmtGB(GB(a * 2))} vs {fmtGB(GB(P * 2))} for the model.
          </div>
          <div className="caption">each square = 1/2,500 of the model; <span style={{ color: C.violet, fontWeight: 700 }}>violet</span> = adapter</div>
        </div>
      </div>

      <div>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
          <Label>training memory (weights + gradients + Adam)</Label>
          <Segmented ariaLabel="base model precision" value={quant} onChange={setQuant}
            options={[{ value: false, label: "16-bit base" }, { value: true, label: "4-bit base (QLoRA)" }]} />
        </div>
        <div ref={attachSize}><div style={{ position: "relative" }} ref={attachTip}>
          <svg viewBox={`0 0 ${W} ${bars.length * 40 + 34}`} width="100%" role="img"
            aria-label={`Full fine-tuning needs about ${fmtGB(max)}; ${bars[1].name} needs about ${fmtGB(lora.weights + lora.adapter)}.`}>
            {gpus.filter((g) => g < max * 1.02).map((g, i) => (
              <g key={g}>
                <line x1={sx(g)} x2={sx(g)} y1={4} y2={bars.length * 40 + 8 + i * 12} stroke={C.muted} strokeDasharray="3 3" />
                <text x={sx(g) + 3} y={bars.length * 40 + 16 + i * 12} fontSize={10} fill={C.muted}>{g} GB GPU</text>
              </g>
            ))}
            {bars.map((b, i) => {
              const y = 10 + i * 40;
              const segs = [
                { v: b.weights, c: C.muted, t: `${b.name} · ${i === 1 && quant ? "4-bit" : "16-bit"} weights: ${fmtGB(b.weights)}` },
                { v: b.opt, c: C.amber, t: `gradients + Adam state for every weight: ${fmtGB(b.opt)}` },
                { v: b.adapter, c: C.violet, t: `adapter + its gradients + Adam: ${fmtGB(b.adapter)}` },
              ];
              let acc = 0;
              const total = b.weights + b.opt + b.adapter;
              return (
                <g key={b.name}>
                  <text x={x0 - 8} y={y + bh / 2 + 4} fontSize={11.5} fill={C.ink} textAnchor="end" fontWeight={600}>{narrow && i === 0 ? "Full FT" : b.name}</text>
                  <rect x={x0} y={y} width={barW} height={bh} rx={5} fill={C.line2} />
                  {segs.map((s, k) => {
                    if (s.v <= 0) return null;
                    const x = sx(acc); acc += s.v;
                    const w = Math.max(2, (s.v / max) * barW);
                    return <rect key={k} x={x} y={y} width={w} height={bh} rx={Math.min(5, w / 2)} fill={s.c} {...tipOn(s.t)} />;
                  })}
                  <text x={Math.min(sx(total) + 6, W - 2)} y={y + bh / 2 + 4} fontSize={12} fill={C.ink} fontWeight={700}
                    textAnchor={sx(total) + 60 > W ? "end" : "start"}>{fmtGB(total)}</text>
                </g>
              );
            })}
          </svg>
          {tipNode}
        </div></div>
        <Legend items={[{ label: "frozen/base weights", color: C.muted }, { label: "gradients + optimiser state", color: C.amber }, { label: "adapter (all of it)", color: C.violet }]} />
      </div>
      <Caption>
        Illustrative: a generic decoder with a 32k vocabulary. Full fine-tuning in mixed precision with Adam ≈ 16 bytes per weight
        (16-bit weight + gradient, 32-bit master copy + two Adam moments). Activations, which grow with batch and sequence length, are left out.
      </Caption>
    </div>
  );
}

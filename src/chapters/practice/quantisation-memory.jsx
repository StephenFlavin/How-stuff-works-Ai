// Quantisation, tab 2: what the bits buy. Memory for weights + KV cache at
// 16/8/4-bit against GPU sizes, and a bandwidth ceiling on decoding speed.
// All figures are illustrative estimates (Llama-like shapes, one request).
import { useState } from "react";
import { C } from "../../theme.js";
import { Slider, Segmented, Caption, Legend } from "../../ui/index.js";
import { useElementWidth } from "../../lib/hooks.js";

// KV cache bytes per token at 16-bit = 2 (K and V) x layers x KV heads x head dim x 2 bytes
const MODELS = [
  { id: "8B", params: 8e9, kvTok: 2 * 32 * 8 * 128 * 2, other: 1.5e9 },
  { id: "70B", params: 70e9, kvTok: 2 * 80 * 8 * 128 * 2, other: 3e9 },
  { id: "400B", params: 400e9, kvTok: 2 * 126 * 8 * 128 * 2, other: 6e9 },
];
// 8- and 4-bit carry block scales: about half a bit extra per weight
const PRECS = [
  { id: 16, label: "16-bit", eff: 16 },
  { id: 8, label: "8-bit", eff: 8.5 },
  { id: 4, label: "4-bit", eff: 4.5 },
];
const CTX = [1024, 4096, 8192, 16384, 32768, 65536, 131072];
const ctxLabel = (n) => `${n / 1024}k`;
const GPU = 80, CONSUMER = 24, BANDWIDTH = 3e12; // GB, GB, bytes/s
const gb = (b) => b / 1e9;
const fmtGB = (v) => (v >= 100 ? `${Math.round(v)}` : v.toFixed(1));

function sizes(model, prec, ctx, kvBits) {
  const weights = gb((model.params * prec.eff) / 8);
  const kv = gb(model.kvTok * ctx * (kvBits / 16));
  const other = gb(model.other);
  const total = weights + kv + other;
  const read = weights + kv; // bytes streamed from memory for every new token
  return { weights, kv, other, total, read, gpus: Math.ceil(total / GPU), tps: BANDWIDTH / (read * 1e9) };
}

export function MemoryTab() {
  const [modelId, setModelId] = useState("70B");
  const [precId, setPrecId] = useState(4);
  const [ctxIdx, setCtxIdx] = useState(2);
  const [kvBits, setKvBits] = useState(16);
  const [attachSize, width] = useElementWidth(560);
  const model = MODELS.find((m) => m.id === modelId);
  const ctx = CTX[ctxIdx];
  const rows = PRECS.map((p) => ({ p, ...sizes(model, p, ctx, kvBits) }));
  const sel = rows.find((r) => r.p.id === precId);
  const base = rows[0];

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: 10 }}>
        <Segmented ariaLabel="Model size" value={modelId} onChange={setModelId}
          options={MODELS.map((m) => ({ value: m.id, label: m.id }))} />
        <Segmented ariaLabel="KV cache precision" value={kvBits} onChange={setKvBits}
          options={[{ value: 16, label: "KV 16-bit" }, { value: 8, label: "KV 8-bit" }]} />
      </div>
      <Slider label="context length" value={ctxIdx} min={0} max={CTX.length - 1} step={1} onChange={setCtxIdx} color={C.violet}
        format={(i) => `${ctxLabel(CTX[i])} tokens · KV ${fmtGB(rows[0].kv)} GB`} ticks={CTX.map(ctxLabel).filter((_, i) => i % 2 === 0)}
        ariaLabel="context length" />
      <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}>
        <Bars w={width} rows={rows} precId={precId} setPrecId={setPrecId} modelId={modelId} />
      </div>
      <Legend items={[{ label: "weights", color: C.apple }, { label: "KV cache", color: C.violet }, { label: "activations etc.", color: C.amber }]} />

      <div className="row" style={{ gap: 8, alignItems: "stretch" }}>
        <Tile label="fits on" value={sel.total <= CONSUMER ? "1 × 24 GB" : `${sel.gpus} × 80 GB`}
          sub={sel.total <= CONSUMER ? "gaming card" : sel.gpus === 1 ? "one data-centre GPU" : "data-centre GPUs"} />
        <Tile label="read per token" value={`${fmtGB(sel.read)} GB`} sub="weights + KV cache" />
        <Tile label="speed ceiling" value={`~${sel.tps >= 10 ? Math.round(sel.tps) : sel.tps.toFixed(1)} tok/s`}
          sub={sel.p.id === 16 ? "at ~3 TB/s" : `${(sel.tps / base.tps).toFixed(1)}× 16-bit`} />
      </div>
      <Caption>
        Tap a row to pick a precision. Dashed lines: one 80 GB data-centre GPU each; dotted: a 24 GB gaming card. Every new token reads all the weights and the KV cache once, so fewer bytes means more tokens per second (ceiling = bandwidth ÷ bytes). Illustrative: Llama-like shapes, ~3 TB/s, one request at a time; 8- and 4-bit include ~0.5 bit per weight for block scales.
      </Caption>
    </div>
  );
}

export function Tile({ label, value, sub }) {
  return (
    <div style={{ flex: "1 1 96px", minWidth: 0, background: C.surface2, border: `1px solid ${C.line2}`, borderRadius: 8, padding: "7px 10px" }}>
      <div className="label">{label}</div>
      <div style={{ fontSize: 18, fontWeight: 700, color: C.ink, fontVariantNumeric: "tabular-nums", lineHeight: 1.3 }}>{value}</div>
      <div className="caption" style={{ fontSize: 11 }}>{sub}</div>
    </div>
  );
}

function Bars({ w, rows, precId, setPrecId, modelId }) {
  const x0 = 4, x1 = w - 6;
  const max = Math.max(GPU * 1.1, rows[0].total * 1.04);
  const X = (v) => x0 + (v / max) * (x1 - x0);
  const top = 20, rowH = 50, barH = 16, H = top + rows.length * rowH + 20;
  const gpuLines = [];
  for (let k = 1; k * GPU <= max; k++) gpuLines.push(k);
  const every = Math.ceil(36 / (X(GPU) - X(0))); // label spacing in GPUs
  return (
    <svg width="100%" viewBox={`0 0 ${w} ${H}`} style={{ display: "block", maxWidth: w }} role="group"
      aria-label={`Memory for a ${modelId} model at 16, 8 and 4 bits against 80 GB GPUs`}>
      {rows.map((r, i) => r.p.id === precId && (
        <rect key={r.p.id} x={0} y={top + i * rowH} width={w} height={rowH - 4} rx={6} fill={C.surface2} stroke={C.line} />
      ))}
      {/* GPU capacity lines */}
      {gpuLines.map((k) => (
        <g key={k}>
          <line x1={X(k * GPU)} x2={X(k * GPU)} y1={top - 4} y2={H - 18} stroke={C.muted} strokeDasharray="4 3" opacity={0.6} />
          {(k === 1 || k % every === 0) && (
            <text x={X(k * GPU)} y={12} fontSize={11} fill={C.muted} textAnchor={X(k * GPU) > w - 40 ? "end" : "middle"} fontFamily="var(--font-mono)">
              {k === 1 ? "80 GB" : `${k * GPU}`}
            </text>
          )}
        </g>
      ))}
      <line x1={X(CONSUMER)} x2={X(CONSUMER)} y1={top - 4} y2={H - 18} stroke={C.ink2} strokeDasharray="1.5 2.5" strokeWidth={1.4} />
      <text x={X(CONSUMER) + (X(CONSUMER) < 40 ? -2 : 0)} y={H - 4} fontSize={11} fill={C.muted} textAnchor={X(CONSUMER) < 40 ? "start" : "middle"} fontFamily="var(--font-mono)">
        {X(CONSUMER) - x0 < 40 ? "24 GB card" : "24 GB"}
      </text>
      {rows.map((r, i) => {
        const y = top + i * rowH;
        const on = r.p.id === precId;
        const segs = [[r.weights, C.apple], [r.kv, C.violet], [r.other, C.amber]];
        let acc = 0;
        const label = `${fmtGB(r.total)} GB · ${r.total <= CONSUMER ? "fits a 24 GB card" : `${r.gpus} GPU${r.gpus > 1 ? "s" : ""}`}`;
        return (
          <g key={r.p.id} role="button" tabIndex={0} aria-pressed={on} aria-label={`${r.p.label}: ${label}`} style={{ cursor: "pointer" }}
            onClick={() => setPrecId(r.p.id)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setPrecId(r.p.id); } }}>
            <rect x={0} y={y} width={w} height={rowH - 4} fill="transparent" />
            <text x={x0 + 4} y={y + 15} fontSize={12} fill={C.ink} fontWeight={on ? 700 : 600} stroke={on ? C.surface2 : C.surface} strokeWidth={4} paintOrder="stroke">{r.p.label}</text>
            <text x={x1 - 2} y={y + 15} fontSize={12} fill={on ? C.ink : C.ink2} textAnchor="end" fontWeight={on ? 700 : 400} stroke={on ? C.surface2 : C.surface} strokeWidth={4} paintOrder="stroke" style={{ fontVariantNumeric: "tabular-nums" }}>{label}</text>
            {segs.map(([v, col], k) => {
              const xs = X(acc);
              acc += v;
              return <rect key={k} x={xs} y={y + 22} width={Math.max(0.5, X(acc) - xs)} height={barH} fill={col} opacity={on ? 1 : 0.55} />;
            })}
          </g>
        );
      })}
    </svg>
  );
}

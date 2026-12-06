// Retrieval, tab 2: choosing an embedding model (illustrative model cards and
// the storage / cost / quality arithmetic), and why documents and queries must
// be embedded by the same model.
import { useState } from "react";
import { C } from "../../theme.js";
import { Slider, Segmented, Caption, Legend } from "../../ui/index.js";
import { useElementWidth } from "../../lib/hooks.js";
import { fmtCompact } from "../../lib/math.js";

const MODELS = [
  { id: "small", name: "small-en", dims: 384, maxIn: 512, score: 56, price: 0.02, lang: "English only" },
  { id: "multi", name: "base-multi", dims: 1024, maxIn: 8192, score: 63, price: 0.1, lang: "100+ languages" },
  { id: "large", name: "large-mrl", dims: 3072, maxIn: 8192, score: 66, price: 0.13, lang: "multilingual", mrl: true },
  { id: "code", name: "code-embed", dims: 1536, maxIn: 16384, score: 58, price: 0.12, lang: "code + English, best at code search" },
];
const MRL_DIMS = [256, 512, 1024, 2048, 3072];
const FORMATS = [
  { value: "f32", label: "float32", bytes: 4, loss: 0 },
  { value: "i8", label: "int8", bytes: 1, loss: 0.3 },
  { value: "bin", label: "1-bit", bytes: 1 / 8, loss: 3 },
];
const CHUNK_TOK = 300;

function fmtBytes(b) {
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (b >= 1000 && i < u.length - 1) { b /= 1000; i++; }
  return `${b >= 100 ? Math.round(b) : b.toFixed(1)} ${u[i]}`;
}
const fmtMoney = (d) => (d < 1 ? `$${d.toFixed(2)}` : `$${fmtCompact(d)}`);

function Bar({ label, value, max, text, on, color }) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "82px 1fr auto", gap: 8, alignItems: "center", fontFamily: "var(--font-mono)", fontSize: 12 }}>
      <span style={{ color: on ? C.ink : C.muted, fontWeight: on ? 700 : 400, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{label}</span>
      <span style={{ height: 10, background: C.line2, borderRadius: 5, overflow: "hidden" }}>
        <span style={{ display: "block", height: 10, width: `${(value / max) * 100}%`, background: on ? color : C.line, borderRadius: 5 }} />
      </span>
      <span style={{ color: on ? C.ink : C.muted, minWidth: 56, textAlign: "right" }}>{text}</span>
    </div>
  );
}

function ChooseModel() {
  const [mid, setMid] = useState("multi");
  const [exp, setExp] = useState(6);
  const [fmt, setFmt] = useState("f32");
  const [mrlDim, setMrlDim] = useState(4);
  const n = Math.round(Math.pow(10, exp));
  const F = FORMATS.find((f) => f.value === fmt);
  const dimsOf = (m) => (m.mrl ? MRL_DIMS[mrlDim] : m.dims);
  const scoreOf = (m) => (m.mrl ? m.score - 4 * Math.log2(3072 / dimsOf(m)) / Math.log2(12) : m.score) - F.loss;
  const storeOf = (m) => n * dimsOf(m) * F.bytes;
  const m = MODELS.find((x) => x.id === mid);
  const maxStore = Math.max(...MODELS.map(storeOf));
  const cost = (n * CHUNK_TOK / 1e6) * m.price;

  return (
    <div className="stack" style={{ gap: 12 }}>
      <Segmented ariaLabel="Embedding model" value={mid} onChange={setMid} options={MODELS.map((x) => ({ value: x.id, label: x.name }))} />
      <div style={{ background: C.surface2, borderRadius: 8, padding: "8px 12px", display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))", gap: 8, fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted }}>
        <div>dimensions<br /><b style={{ color: C.ink, fontSize: 14 }}>{dimsOf(m)}</b>{m.mrl && <span> of 3072</span>}</div>
        <div>max input<br /><b style={{ color: C.ink, fontSize: 14 }}>{m.maxIn.toLocaleString("en-GB")} tok</b></div>
        <div>price<br /><b style={{ color: C.ink, fontSize: 14 }}>${m.price.toFixed(2)}</b> / M tok</div>
        <div style={{ gridColumn: "1 / -1" }}>languages: <span style={{ color: C.ink }}>{m.lang}</span></div>
      </div>
      <div className="row" style={{ gap: 14, alignItems: "flex-end" }}>
        <div style={{ flex: "1 1 180px" }}>
          <Slider label="chunks stored" value={exp} min={4} max={8} step={0.5} onChange={setExp} color={C.violet} format={() => fmtCompact(n)} />
        </div>
        {m.mrl && (
          <div style={{ flex: "1 1 160px" }}>
            <Slider label="keep first … dims" value={mrlDim} min={0} max={MRL_DIMS.length - 1} step={1} onChange={setMrlDim} color={C.violet} format={(i) => MRL_DIMS[i]} />
          </div>
        )}
      </div>
      <div className="row" style={{ gap: 8 }}>
        <span className="label">stored as</span>
        <Segmented ariaLabel="Vector number format" value={fmt} onChange={setFmt} options={FORMATS.map(({ value, label }) => ({ value, label }))} />
      </div>

      <div className="stack" style={{ gap: 6 }}>
        <div className="label">vector storage · {fmtCompact(n)} chunks × dims × {F.bytes >= 1 ? `${F.bytes} B` : "⅛ B"}</div>
        {MODELS.map((x) => <Bar key={x.id} label={x.name} value={storeOf(x)} max={maxStore} text={fmtBytes(storeOf(x))} on={x.id === mid} color={C.violet} />)}
      </div>
      <div className="stack" style={{ gap: 6 }}>
        <div className="label">retrieval benchmark score (illustrative, 0–100)</div>
        {MODELS.map((x) => <Bar key={x.id} label={x.name} value={scoreOf(x)} max={100} text={scoreOf(x).toFixed(1)} on={x.id === mid} color={C.fruit} />)}
      </div>
      <Caption style={{ color: C.ink2 }} >
        Embedding {fmtCompact(n)} chunks of ~{CHUNK_TOK} tokens with {m.name} costs about {fmtMoney(cost)}; an exact search then does {fmtCompact(n * dimsOf(m))} multiply-adds per question.
        {m.id === "small" && " Its 512-token limit means longer chunks get cut off before embedding."}
        {m.mrl && " This model is trained so the first dimensions carry the most meaning (Matryoshka), so you can keep fewer and lose a little quality."}
      </Caption>
      <Caption>Model names, scores and prices are invented but in realistic ranges. Storage counts vectors only, not the chunk text or the index.</Caption>
    </div>
  );
}

// ---- mismatch: query embedded by a different model ----
const PTS = [
  { label: "Pie tips", x: 0.2, y: 0.2, t: "fruit" },
  { label: "Bramley", x: 0.1, y: 0.42, t: "fruit" },
  { label: "Granny Smith", x: 0.24, y: 0.6, t: "fruit" },
  { label: "Orchard care", x: 0.12, y: 0.84, t: "fruit" },
  { label: "AAPL shares", x: 0.88, y: 0.2, t: "tech" },
  { label: "iPhone guide", x: 0.74, y: 0.46, t: "tech" },
  { label: "Mac chips", x: 0.9, y: 0.66, t: "tech" },
  { label: "Founded 1976", x: 0.68, y: 0.86, t: "tech" },
];
const QA = { x: 0.27, y: 0.36 }; // the pie question, embedded by the same model
const QB = { x: 0.8, y: 0.36 }; // the same text from another model, read as if it were in this space

function Mismatch() {
  const [same, setSame] = useState(true);
  const [attach, width] = useElementWidth(520);
  const w = width, h = Math.round(Math.min(250, Math.max(190, w * 0.5)));
  const pad = 14;
  const X = (x) => pad + x * (w - 2 * pad), Y = (y) => pad + y * (h - 2 * pad);
  const q = same ? QA : QB;
  const ranked = PTS.map((p) => ({ ...p, d: Math.hypot(p.x - q.x, p.y - q.y) })).sort((a, b) => a.d - b.d).slice(0, 3);
  const top = new Set(ranked.map((p) => p.label));

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: 8 }}>
        <span className="label">query embedded with</span>
        <Segmented ariaLabel="Which model embeds the query" value={same} onChange={setSame}
          options={[{ value: true, label: "same model" }, { value: false, label: "another model" }]} />
      </div>
      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.ink2 }}>Question: <b style={{ color: C.ink }}>Which apple keeps its shape in a pie?</b></div>
      <div ref={attach} style={{ width: "100%", minWidth: 0 }}>
        <svg width={w} height={h} style={{ display: "block", background: C.surface, borderRadius: 8, border: `1px solid ${C.line}` }} role="img"
          aria-label={`Document chunks embedded by model A. The query lands near ${ranked.map((p) => p.label).join(", ")}.`}>
          {ranked.map((p) => <line key={p.label} x1={X(q.x)} y1={Y(q.y)} x2={X(p.x)} y2={Y(p.y)} stroke={C.apple} strokeWidth={1.3} strokeDasharray="4 3" />)}
          {PTS.map((p) => {
            const right = p.x < 0.5;
            const on = top.has(p.label);
            return (
              <g key={p.label}>
                <circle cx={X(p.x)} cy={Y(p.y)} r={on ? 6.5 : 5} fill={p.t === "fruit" ? C.fruit : C.tech} stroke={on ? C.ink : "none"} strokeWidth={1.5} />
                <text x={X(p.x) + (right ? 10 : -10)} y={Y(p.y) + 4} fontSize={12} textAnchor={right ? "start" : "end"} fill={on ? C.ink : C.ink2} fontWeight={on ? 700 : 400}>{p.label}</text>
              </g>
            );
          })}
          <path d={star(X(q.x), Y(q.y), 9, 4)} fill={C.apple} stroke={C.surface} strokeWidth={1.2} />
        </svg>
      </div>
      <Legend items={[{ label: "fruit chunks", color: C.fruit }, { label: "company chunks", color: C.tech }, { label: "query", color: C.apple }]} />
      <div style={{ borderLeft: `3px solid ${same ? C.good : C.bad}`, background: C.surface2, borderRadius: "0 8px 8px 0", padding: "8px 12px", fontSize: 14, color: C.ink }} aria-live="polite">
        <b>Nearest 3: {ranked.map((p) => p.label).join(", ")}.</b>{" "}
        {same
          ? "Same model, same space: the pie question sits among the pie chunks."
          : "Each model invents its own coordinates, so another model's vector, read in this space, points at nonsense. Switching models means re-embedding every chunk."}
      </div>
      <Caption>A 2D sketch of spaces that really have hundreds or thousands of dimensions; positions are illustrative.</Caption>
    </div>
  );
}

function star(cx, cy, R, r) {
  let d = "";
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r : R;
    d += `${i ? "L" : "M"}${(cx + rr * Math.cos(a)).toFixed(1)},${(cy + rr * Math.sin(a)).toFixed(1)}`;
  }
  return d + "Z";
}

export function EmbedPanel() {
  const [sub, setSub] = useState("choose");
  return (
    <div className="stack" style={{ gap: 12 }}>
      <Segmented ariaLabel="Embedding view" value={sub} onChange={setSub}
        options={[{ value: "choose", label: "Pick a model" }, { value: "mismatch", label: "Mixing models" }]} />
      {sub === "choose" ? <ChooseModel /> : <Mismatch />}
    </div>
  );
}

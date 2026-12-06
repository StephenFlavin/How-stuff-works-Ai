import { useEffect, useState } from "react";
import { C, FONT } from "../../theme.js";
import { Term, Button, Slider, Segmented, Legend, Label, useTip } from "../../ui/index.js";
import { useReducedMotion, useElementWidth, useCoarsePointer } from "../../lib/hooks.js";
import { fmtCompact, fmtInt } from "../../lib/math.js";
import { Ticks } from "./gen-hooks.js";

export const meta = {
  title: "How much it can see",
  lede: "Why long context is expensive, and what the KV cache saves.",
  layout: "wide",
};

export function Body() {
  return (
    <>
      <p>
        The <Term k="context window">context window</Term> is everything the model can attend to at once: prompt
        plus answer so far. Outside it, nothing exists; there is no other built-in memory.
      </p>
      <p>
        Why not make it enormous? In full <Term k="attention">attention</Term> every token compares itself with every
        earlier token, so the number of comparisons grows with the <b>square</b> of the length: double the context,
        quadruple the work. <b>Sliding-window</b> attention caps how far back each token looks (w tokens), so the
        cost grows only linearly, at the price of not seeing further back directly.
      </p>
      <p>
        During generation, the keys and values of earlier tokens never change, so the model stores them in a{" "}
        <Term k="KV cache">KV cache</Term> and only computes the <b>new row</b> each step. That turns a full
        recompute into a small update, but the cache lives in memory and grows with every token. At long lengths it
        can rival the model’s own weights. Providers can even keep the cache of a repeated prompt between requests,
        which is why cached tokens are cheaper (see <a href="#/cost">What a request costs</a>).
      </p>
      <p className="aside">
        Tricks that help: <Term def="Several query heads share one key/value head, so the cache stores fewer K/V heads (e.g. 8 instead of 32) with little loss in quality.">grouped-query attention</Term>{" "}
        shrinks the cache, and <Term k="RoPE">RoPE</Term> scaling (stretching the rotation angles, then briefly
        fine-tuning) lets a model trained on shorter text work at longer lengths. Many models mix full-attention
        and sliding-window layers.
      </p>
    </>
  );
}

export function Visual() {
  // When the two panels can't sit side by side (phones, phone landscape, small
  // tablets) show one scale at a time behind tabs instead of a long stack.
  const [measure, W] = useElementWidth(1000);
  const tabs = W < 768;
  const [tab, setTab] = useState("toy");
  return (
    <div ref={measure} style={{ width: "100%", minWidth: 0 }}>
      {tabs ? (
        <div className="stack" style={{ gap: 12 }}>
          <Segmented ariaLabel="which scale" value={tab} onChange={setTab}
            options={[{ value: "toy", label: "A · toy scale" }, { value: "real", label: "B · real scale" }]} />
          {tab === "toy" ? <ToyGrid tabbed /> : <RealScale tabbed />}
        </div>
      ) : (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 28, alignItems: "flex-start" }}>
          <div style={{ flex: "1 1 340px", minWidth: 0 }}><ToyGrid /></div>
          <div style={{ flex: "1 1 400px", minWidth: 0 }}><RealScale /></div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// A. Toy scale: the attention matrix grows as tokens are generated.
// ---------------------------------------------------------------------------
const MAXN = 24;
const WIN = 6;
const pairsFull = (n) => (n * (n + 1)) / 2;
const pairsWin = (n, w) => (n <= w ? pairsFull(n) : pairsFull(w) + (n - w) * w);

function ToyGrid({ tabbed = false }) {
  const [n, setN] = useState(10);
  const [mode, setMode] = useState("full");
  const [cache, setCache] = useState(true);
  const [flash, setFlash] = useState(0); // a counter; >0 means the latest step is highlighted
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const [measure, mW] = useElementWidth(340);

  const win = mode === "window";
  const visible = (i, j) => j <= i && (!win || j > i - WIN);
  const rowPairs = (i) => (win ? Math.min(i + 1, WIN) : i + 1);
  const totalPairs = win ? pairsWin(n, WIN) : pairsFull(n);

  const step = () => {
    if (n >= MAXN) return;
    setN(n + 1);
    setFlash((f) => f + 1);
  };
  useEffect(() => {
    if (!flash) return;
    const id = setTimeout(() => setFlash(0), reduced ? 0 : 650);
    return () => clearTimeout(id);
  }, [flash, reduced]);
  useEffect(() => {
    if (!playing) return;
    const id = setTimeout(() => { if (n >= MAXN) setPlaying(false); else { setN(n + 1); setFlash((f) => f + 1); } }, 750);
    return () => clearTimeout(id);
  }, [playing, n]);

  const lit = (i) => flash > 0 && (cache ? i === n - 1 : true);
  // lay the grid out at the real measured width so labels stay 11px on phones
  const gridW = Math.max(220, Math.min(mW, 420));
  const pad = 22;
  const CELL = (gridW - pad - 4) / MAXN;
  const size = MAXN * CELL;
  const workCached = rowPairs(n - 1);
  const workRecompute = totalPairs;

  return (
    <div className="stack" style={{ gap: 12 }}>
      {!tabbed && <Label>A · toy scale: one row per token</Label>}
      <div className="row" style={{ justifyContent: "space-between" }}>
        <Segmented ariaLabel="attention pattern" value={mode} onChange={setMode}
          options={[{ value: "full", label: "full attention" }, { value: "window", label: `sliding window w=${WIN}` }]} />
        <Segmented ariaLabel="KV cache" value={cache} onChange={setCache}
          options={[{ value: true, label: "KV cache on" }, { value: false, label: "off" }]} />
      </div>

      <div ref={measure} style={{ width: "100%", minWidth: 0, contain: "inline-size" }}>
      <div ref={tipEl} style={{ position: "relative", width: gridW, margin: "0 auto" }}>
        <svg width={gridW} height={size + pad + 36} viewBox={`0 0 ${gridW} ${size + pad + 36}`} style={{ display: "block" }} role="img"
          aria-label={`${win ? "Sliding-window" : "Full causal"} attention over ${n} tokens: ${totalPairs} comparisons`}>
          <text x={pad + size / 2} y={11} fontSize={11} fill={C.muted} textAnchor="middle">keys: earlier tokens it can look at →</text>
          <text x={10} y={pad + size / 2} fontSize={11} fill={C.muted} textAnchor="middle" transform={`rotate(-90 10 ${pad + size / 2})`}>queries: each token ↓</text>
          {/* the capacity of the window */}
          <rect x={pad - 1} y={pad - 1} width={size + 2} height={size + 2} rx={4} fill="none" stroke={C.line} strokeDasharray="3 3" />
          <text x={pad + size - 4} y={pad + size - 6} fontSize={11} fill={C.muted} textAnchor="end">context limit: {MAXN} tokens</text>
          {Array.from({ length: n }, (_, i) => Array.from({ length: i + 1 }, (_, j) => {
            const on = visible(i, j);
            const hot = on && lit(i);
            return (
              <rect key={`${i}-${j}`} x={pad + j * CELL + 1} y={pad + i * CELL + 1} width={CELL - 2} height={CELL - 2} rx={2}
                style={{ fill: hot ? C.amber : on ? C.violet : C.line2, opacity: on ? (hot ? 1 : 0.75) : 1, transition: "fill 0.45s" }} />
            );
          }))}
          {Array.from({ length: n }, (_, i) => (
            <rect key={`row${i}`} x={pad} y={pad + i * CELL} width={(i + 1) * CELL} height={CELL} fill="transparent"
              {...tipOn(`token ${i + 1} attends to ${rowPairs(i)} key${rowPairs(i) > 1 ? "s" : ""}`)} />
          ))}
          {/* KV cache strip */}
          <text x={pad - 4} y={size + pad + 23} fontSize={11} fill={C.muted} textAnchor="end">KV</text>
          {Array.from({ length: n }, (_, j) => {
            const evicted = win && j <= n - 1 - WIN;
            const fresh = flash > 0 && j === n - 1;
            const redo = flash > 0 && !cache && !evicted;
            return (
              <rect key={`kv${j}`} x={pad + j * CELL + 1} y={size + pad + 12} width={CELL - 2} height={14} rx={2}
                style={{ fill: fresh || redo ? C.amber : evicted ? "transparent" : C.violet, stroke: evicted ? C.muted : "none", strokeDasharray: "2 2", transition: "fill 0.45s" }}
                {...tipOn(evicted ? `token ${j + 1}: outside the window, K/V can be dropped` : `token ${j + 1}: K and V ${fresh ? "just computed" : cache ? "read from cache" : "recomputed"}`)} />
            );
          })}
        </svg>
        {tipNode}
      </div>
      </div>

      <Slider label="tokens so far" value={n} min={1} max={MAXN} step={1} onChange={(v) => { setN(v); setFlash(0); }} color={C.violet} format={(v) => `${v} / ${MAXN}`} />

      <div className="caption" style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px" }}>
        <span><i style={{ display: "inline-block", width: 9, height: 9, background: C.violet, borderRadius: 2, marginRight: 5 }} />done in earlier steps</span>
        <span><i style={{ display: "inline-block", width: 9, height: 9, background: C.amber, borderRadius: 2, marginRight: 5 }} />work this step</span>
        {win && <span><i style={{ display: "inline-block", width: 9, height: 9, background: C.line2, border: `1px solid ${C.line}`, borderRadius: 2, marginRight: 5 }} />outside window (skipped)</span>}
        {win && <span><i style={{ display: "inline-block", width: 9, height: 9, border: `1px dashed ${C.muted}`, borderRadius: 2, marginRight: 5 }} />K/V dropped</span>}
      </div>

      <div className="callout" style={{ "--callout": C.amber, fontSize: 13.5 }}>
        <b>Last step’s work:</b>{" "}
        {cache
          ? <>only the new token’s row: <b>{workCached}</b> comparison{workCached > 1 ? "s" : ""} and one new K/V pair.</>
          : <>recompute every row: <b>{workRecompute}</b> comparisons and all {n} K/V pairs, versus {workCached} with a cache.</>}
        <div className="caption" style={{ marginTop: 4 }}>
          whole matrix so far: {totalPairs} comparisons ({win ? `≈ n × ${WIN}, linear` : "n(n+1)/2, quadratic"})
        </div>
      </div>

      <div className="row">
        <Button onClick={() => { setPlaying(false); step(); }} disabled={n >= MAXN}>Generate next ▸</Button>
        <Button variant="secondary" onClick={() => { if (n >= MAXN) setN(1); setPlaying((p) => !p); }}>{playing ? "⏸ Pause" : "▶ Play"}</Button>
        <Button variant="secondary" onClick={() => { setPlaying(false); setN(1); setFlash(0); }}>↻ Reset</Button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// B. Real scale: cost curves and KV-cache memory for an illustrative model.
// ---------------------------------------------------------------------------
const XMAX = 131072;
const RWIN = 4096;
const LAYERS = 32, HEAD_DIM = 128, BYTES = 2, WEIGHTS_GB = 16, MEM_GB = 80;
const fmtTok = (t) => (t >= 1024 ? `${Math.round(t / 1024)}k` : String(t));

function RealScale({ tabbed = false }) {
  const [lg, setLg] = useState(15); // log2 tokens
  const [kvHeads, setKvHeads] = useState(8);
  const [hover, setHover] = useState(null);
  const [measure, mW] = useElementWidth(460);
  const W = Math.max(240, mW);
  const coarse = useCoarsePointer();
  const tokens = Math.round(2 ** lg);

  const bytesPerTok = 2 * LAYERS * kvHeads * HEAD_DIM * BYTES;
  const kvGB = (bytesPerTok * tokens) / 2 ** 30;
  const total = WEIGHTS_GB + kvGB;
  const fits = total < MEM_GB - 0.5;
  const full_ = Math.abs(total - MEM_GB) <= 0.5;

  // chart geometry
  const H = 210, L = 40, R = 14, T = 14, B = 30;
  const iw = W - L - R, ih = H - T - B;
  const YMAX = 9e9;
  const x = (t) => L + (t / XMAX) * iw;
  const y = (v) => T + ih - (v / YMAX) * ih;
  const pts = Array.from({ length: 65 }, (_, i) => (i / 64) * XMAX);
  const path = (f) => pts.map((t, i) => `${i ? "L" : "M"}${x(t).toFixed(1)},${y(f(t)).toFixed(1)}`).join(" ");
  const full = (t) => pairsFull(t);
  const winF = (t) => pairsWin(t, RWIN);
  const probe = hover ?? tokens;

  const onMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const t = Math.max(0, Math.min(XMAX, ((e.clientX - r.left - L) / iw) * XMAX));
    if (e.pointerType === "mouse") { setHover(t); return; }
    // touch / pen: no hover, so tapping or dragging along the chart sets the context length
    if (e.type === "pointermove" && !e.buttons) return;
    setLg(Math.min(17, Math.max(10, Math.round(Math.log2(Math.max(t, 1024)) * 4) / 4)));
  };

  return (
    <div className="stack" style={{ gap: 12 }}>
      {!tabbed && <Label>B · real scale (illustrative model)</Label>}
      <div className="stack" style={{ gap: 4 }}>
        <Slider label="context length" value={lg} min={10} max={17} step={0.25} onChange={setLg} color={C.apple}
          format={() => `${fmtInt(tokens)} tokens`} />
        {/* log2 slider: place each tick where its value actually sits */}
        <Ticks items={["1k", "8k", "32k", "128k"]} at={[0, 3 / 7, 5 / 7, 1]} />
      </div>

      <div>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
          <span className="caption" style={{ color: C.ink2 }}>attention comparisons per head, per layer</span>
          <Legend items={[{ label: "full", color: C.apple }, { label: `window ${fmtTok(RWIN)}`, color: C.tech }]} />
        </div>
        <div ref={measure} style={{ position: "relative", width: "100%", minWidth: 0, contain: "inline-size" }}>
          <svg width={W} height={H} style={{ display: "block", touchAction: "pan-y" }} onPointerDown={onMove} onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
            {[0, 2e9, 4e9, 6e9, 8e9].map((v) => (
              <g key={v}>
                <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={C.line2} />
                <text x={L - 6} y={y(v) + 4} fontSize={11} fill={C.muted} textAnchor="end">{v ? fmtCompact(v) : "0"}</text>
              </g>
            ))}
            {[0, 32768, 65536, 98304, 131072].map((t) => (
              <text key={t} x={x(t)} y={H - 10} fontSize={11} fill={C.muted} textAnchor={t === 0 ? "start" : t === XMAX ? "end" : "middle"}>{t ? fmtTok(t) : "0"}</text>
            ))}
            <line x1={L} x2={W - R} y1={y(0)} y2={y(0)} stroke={C.line} />
            <path d={path(full)} fill="none" stroke={C.apple} strokeWidth={2} />
            <path d={path(winF)} fill="none" stroke={C.tech} strokeWidth={2} />
            <text x={x(XMAX * 0.72)} y={y(full(XMAX * 0.72)) - 8} fontSize={11} fill={C.ink} textAnchor="end" fontWeight={700}>full · n²</text>
            <text x={x(XMAX * 0.62)} y={y(winF(XMAX * 0.62)) - 8} fontSize={11} fill={C.ink} textAnchor="middle" fontWeight={700}>window · n×w</text>
            {/* current length */}
            <line x1={x(probe)} x2={x(probe)} y1={T} y2={y(0)} stroke={hover != null ? C.muted : C.amber} strokeDasharray={hover != null ? "3 3" : "none"} />
            <circle cx={x(probe)} cy={y(full(probe))} r={4.5} fill={C.apple} stroke={C.surface} strokeWidth={2} />
            <circle cx={x(probe)} cy={y(winF(probe))} r={4.5} fill={C.tech} stroke={C.surface} strokeWidth={2} />
          </svg>
          {hover != null && (
            <div className="chart-tip" style={{ left: Math.min(Math.max(x(probe), 80), W - 80), top: T, transform: "translate(-50%, 0)" }}>
              {fmtTok(Math.round(probe))} · full {fmtCompact(full(probe))} · window {fmtCompact(winF(probe))}
            </div>
          )}
        </div>
        <div className="caption" style={{ marginTop: 2 }}>
          at {fmtInt(tokens)} tokens: full <b style={{ color: C.ink }}>{fmtCompact(full(tokens))}</b> vs window <b style={{ color: C.ink }}>{fmtCompact(winF(tokens))}</b>
          {tokens <= RWIN
            ? `. Shorter than the window (${fmtTok(RWIN)}), so both are the same.`
            : ` (${(full(tokens) / winF(tokens)).toFixed(1)}× fewer). Doubling the length: full ×4, window ≈ ×2.`}
          {coarse && " Tap or drag along the chart to change the length."}
        </div>
      </div>

      <div className="stack" style={{ gap: 8 }}>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <span className="caption" style={{ color: C.ink2 }}>KV-cache memory</span>
          <Segmented ariaLabel="key/value heads" value={kvHeads} onChange={setKvHeads}
            options={[{ value: 8, label: "8 KV heads (GQA)" }, { value: 32, label: "32 (one per head)" }]} />
        </div>
        <div style={{ fontFamily: FONT.mono, fontSize: 12, color: C.ink2, background: C.surface2, borderRadius: 6, padding: "8px 10px", lineHeight: 1.7 }}>
          2 (K and V) × {LAYERS} layers × {kvHeads} KV heads × {HEAD_DIM} dims × {BYTES} bytes
          {" "}= <b style={{ color: C.ink }}>{fmtInt(bytesPerTok / 1024)} KB per token</b>
          <br />× {fmtInt(tokens)} tokens = <b style={{ color: C.ink }}>{kvGB < 10 ? kvGB.toFixed(1) : Math.round(kvGB)} GB</b>
        </div>
        <MemBar kvGB={kvGB} />
        <div className="caption" style={{ color: C.ink2 }}>
          {fits ? "✓" : "✗"} weights {WEIGHTS_GB} GB + cache {kvGB < 10 ? kvGB.toFixed(1) : Math.round(kvGB)} GB = {Math.round(total)} GB
          {fits ? ` fits on one ${MEM_GB} GB accelerator` : full_ ? ` fills one ${MEM_GB} GB accelerator completely` : ` exceeds one ${MEM_GB} GB accelerator`} (one request; each extra user needs their own cache).
        </div>
      </div>
    </div>
  );
}

function MemBar({ kvGB }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const scale = Math.max(MEM_GB, WEIGHTS_GB + kvGB);
  const wPct = (WEIGHTS_GB / scale) * 100;
  const kPct = (kvGB / scale) * 100;
  const capPct = (MEM_GB / scale) * 100;
  return (
    <div ref={tipEl} style={{ position: "relative" }}>
      <div style={{ position: "relative", height: 22, background: C.line2, borderRadius: 5, display: "flex", gap: 2, overflow: "hidden" }}>
        <div {...tipOn(`model weights · ${WEIGHTS_GB} GB (8B params × 2 bytes)`)} style={{ width: `${wPct}%`, background: C.ink2, borderRadius: "5px 0 0 5px" }} />
        <div {...tipOn(`KV cache · ${kvGB.toFixed(1)} GB`)} style={{ width: `${kPct}%`, background: C.violet, borderRadius: "0 4px 4px 0", transition: "width 0.25s" }} />
      </div>
      <div style={{ position: "absolute", left: `calc(${capPct}% - 1px)`, top: -4, height: 30, borderLeft: `2px solid ${C.ink}` }} />
      <div className="row caption" style={{ justifyContent: "space-between", marginTop: 4 }}>
        <Legend items={[{ label: "weights", color: C.ink2 }, { label: "KV cache", color: C.violet }]} />
        <span>| = {MEM_GB} GB memory</span>
      </div>
      {tipNode}
    </div>
  );
}

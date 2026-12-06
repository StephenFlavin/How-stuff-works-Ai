// Cost, tabs 2 and 3: prefill vs decode, and why output tokens cost more.
// A simple roofline model of one illustrative GPU serving an 8B-parameter
// model: each pass over the model costs max(time to read the bytes, time to
// do the arithmetic). All numbers are computed here; all are illustrative.
import { useState } from "react";
import { C } from "../../theme.js";
import { Button, Slider, Segmented, Caption, Legend, Meter } from "../../ui/index.js";
import { useAnimationFrame, useReducedMotion, useElementWidth } from "../../lib/hooks.js";
import { fmtInt, fmtCompact } from "../../lib/math.js";

// --- the illustrative machine ---------------------------------------------
const PARAMS = 8e9;                 // 8B-parameter model
const LAYERS = 32, D_MODEL = 4096;
const KV_BYTES = LAYERS * 8 * 128 * 2 * 2; // bytes of K+V per token (8 KV heads of 128, 16-bit) = 128 KiB
const BW = 3.3e12;                  // memory bandwidth, bytes/s
const FLOPS = 5e14;                 // usable arithmetic, FLOP/s (about half of peak)
const MEM = 80e9;                   // GPU memory, bytes

const weightBytes = (bits) => PARAMS * bits / 8;
/** FLOPs to push one token through the model when it attends over `ctx` earlier tokens. */
const flopsPerToken = (ctx) => 2 * PARAMS + 4 * LAYERS * D_MODEL * ctx;

/** Seconds to prefill a prompt of n tokens: one pass, compute-bound for any real prompt. */
export function prefillTime(n, bits = 16) {
  const flops = n * flopsPerToken(n / 2);
  return Math.max(weightBytes(bits) / BW, flops / FLOPS);
}
/** Seconds for one decode step for `batch` users, each with `ctx` tokens of context. */
export function decodeStep(ctx, batch = 1, bits = 16) {
  const bytes = weightBytes(bits) + batch * ctx * KV_BYTES;
  return Math.max(bytes / BW, (batch * flopsPerToken(ctx)) / FLOPS);
}
/** Seconds to generate `out` tokens after a prompt of `prompt` tokens (alone on the GPU). */
export function decodeTime(prompt, out, bits = 16) {
  // average context during the answer is prompt + out/2
  return out * decodeStep(prompt + out / 2, 1, bits);
}

const fmtS = (s) => (s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(s < 10 ? 1 : 0)} s`);
const fmtMs = (s) => { const ms = s * 1000; return ms < 0.1 ? `${(ms * 1000).toFixed(0)} µs` : ms < 10 ? `${ms.toFixed(2)} ms` : `${ms.toFixed(0)} ms`; };

// ---------------------------------------------------------------------------
// Tab 2: prefill vs decode
// ---------------------------------------------------------------------------
const N_PROMPT = 16, N_ANS = 8;
const T_PRE = 1.0, T_DEC = 0.55;
const T_END = T_PRE + N_ANS * T_DEC + 0.2;
const ANS_WORDS = ["Bram", "ley", " is", " the", " classic", " cooking", " apple", "."];

export function PrefillDecodeTab() {
  const reduced = useReducedMotion();
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [prompt, setPrompt] = useState(4000);
  const [out, setOut] = useState(500);
  useAnimationFrame((dt) => {
    const n = Math.min(T_END, t + dt);
    setT(n);
    if (n >= T_END) setPlaying(false);
  }, playing);
  const play = () => {
    if (playing) { setPlaying(false); return; }
    if (reduced) { setT(T_END); return; }
    if (t >= T_END) setT(0);
    setPlaying(true);
  };

  const pre = prefillTime(prompt), dec = decodeTime(prompt, out);
  const perIn = pre / prompt, perOut = dec / out;
  return (
    <div className="stack" style={{ gap: 12 }}>
      <PassAnim t={t} />
      <div className="row" style={{ gap: 10 }}>
        <Button onClick={play}>{playing ? "❚❚ Pause" : t >= T_END ? "↺ Replay" : t > 0 ? "▶ Resume" : "▶ Play"}</Button>
        <Caption style={{ flex: "1 1 200px", color: C.ink2 }}>
          <span aria-live="polite">{passNote(t)}</span>
        </Caption>
      </div>
      <div style={{ borderTop: `1px solid ${C.line2}`, paddingTop: 12 }} className="stack">
        <Caption style={{ color: C.ink2 }}>Real-sized request, one user alone on an illustrative GPU, 8B-parameter model:</Caption>
        <Timeline pre={pre} dec={dec} />
        <div className="row" style={{ gap: 14, alignItems: "flex-end" }}>
          <div style={{ flex: "1 1 160px", minWidth: 140 }}>
            <Slider label="prompt tokens" value={prompt} min={500} max={100000} step={500} onChange={setPrompt} color={C.tech} format={fmtInt} />
          </div>
          <div style={{ flex: "1 1 160px", minWidth: 140 }}>
            <Slider label="answer tokens" value={out} min={50} max={4000} step={50} onChange={setOut} color={C.apple} format={fmtInt} />
          </div>
        </div>
        <Caption style={{ color: C.ink2 }}>
          Per token: prompt <b style={{ color: C.ink }}>{fmtMs(perIn)}</b>, answer <b style={{ color: C.ink }}>{fmtMs(perOut)}</b>, about{" "}
          <b style={{ color: C.ink }}>{fmtInt(perOut / perIn)}×</b> slower. A {fmtCompact(prompt)}-token prompt is ready in {fmtS(pre)}; {fmtInt(out)} answer tokens take {fmtS(dec)}.
        </Caption>
      </div>
    </div>
  );
}

function passNote(t) {
  if (t <= 0) return "Press Play. The bar on top is the model’s weights; every pass has to read all of them from memory.";
  if (t < T_PRE) return "Prefill: all 16 prompt tokens go through in one pass. The weights are read once and used 16 times.";
  const k = Math.min(N_ANS, Math.floor((t - T_PRE) / T_DEC) + 1);
  if (t < T_PRE + N_ANS * T_DEC) return `Decode: answer token ${k} needs its own full pass, because it depends on token ${k - 1}. ${1 + k} passes so far.`;
  return `Done: 1 pass for 16 prompt tokens, ${N_ANS} passes for ${N_ANS} answer tokens. Each decode pass reads every weight to produce just one token.`;
}

function PassAnim({ t }) {
  const [attach, width] = useElementWidth(560);
  const W = Math.max(260, width);
  const labW = 62;
  const avail = W - labW;
  const gap = 3;
  const sq = Math.max(11, Math.min(26, (avail - gap * (N_PROMPT - 1)) / N_PROMPT));
  // which pass is running and how far through it
  let pass = -1, frac = 0;
  if (t > 0 && t < T_PRE) { pass = 0; frac = t / T_PRE; } else if (t >= T_PRE && t < T_PRE + N_ANS * T_DEC) {
    const u = (t - T_PRE) / T_DEC; pass = 1 + Math.floor(u); frac = u - Math.floor(u);
  }
  const promptState = t <= 0 ? "idle" : t < T_PRE ? "busy" : "done";
  const answered = t < T_PRE ? 0 : Math.min(N_ANS, Math.floor((t - T_PRE) / T_DEC));
  const busyAns = pass >= 1 ? pass - 1 : -1;
  const yW = 22, hW = 26, yP = 70, yA = yP + sq + 16;
  const H = yA + sq + 22;
  return (
    <div ref={attach} style={{ width: "100%", minWidth: 0 }}>
      <svg width={W} height={H} style={{ display: "block" }} role="img"
        aria-label={`Animation of passes over the weights. ${promptState === "idle" ? "Not started." : `Prompt processed in one pass; ${answered} of ${N_ANS} answer tokens generated, one pass each.`}`}>
        <text x={0} y={yW - 7} fontSize={11.5} fill={C.muted}>{W < 420 ? "weights, read every pass" : "weights · read in full on every pass"}</text>
        <rect x={0} y={yW} width={W} height={hW} rx={5} fill={C.surface2} stroke={C.line} />
        {/* weight "matrix" texture */}
        {Array.from({ length: Math.floor(W / 9) }, (_, i) => (
          <line key={i} x1={4 + i * 9} x2={4 + i * 9} y1={yW + 5} y2={yW + hW - 5} stroke={C.line} strokeWidth={1} />
        ))}
        {pass >= 0 && (
          <rect x={0} y={yW} width={W * frac} height={hW} rx={5} fill={pass === 0 ? C.tech : C.apple} fillOpacity={0.28} />
        )}
        {pass >= 0 && <line x1={W * frac} x2={W * frac} y1={yW - 2} y2={yW + hW + 2} stroke={pass === 0 ? C.tech : C.apple} strokeWidth={2} />}
        <text x={W} y={yW - 7} textAnchor="end" fontSize={11.5} fill={C.ink2}>passes: {pass < 0 ? (t > 0 ? 1 + answered : 0) : pass + 1}</text>

        <text x={0} y={yP + sq / 2 + 4} fontSize={11.5} fill={C.muted}>prompt</text>
        {Array.from({ length: N_PROMPT }, (_, i) => (
          <g key={i}>
            <rect x={labW + i * (sq + gap)} y={yP} width={sq} height={sq} rx={3}
              fill={promptState === "idle" ? C.surface2 : C.tech} fillOpacity={promptState === "busy" ? 0.35 + 0.65 * frac : promptState === "done" ? 0.85 : 1}
              stroke={promptState === "busy" ? C.tech : C.line} strokeWidth={1} />
          </g>
        ))}
        {promptState !== "idle" && (
          <path d={`M${labW + (N_PROMPT * (sq + gap)) / 2} ${yW + hW + 3} L${labW + (N_PROMPT * (sq + gap)) / 2} ${yP - 4}`} stroke={C.tech} strokeOpacity={promptState === "busy" ? 0.8 : 0.25} strokeWidth={1.4} strokeDasharray="3 3" />
        )}
        <text x={0} y={yA + sq / 2 + 4} fontSize={11.5} fill={C.muted}>answer</text>
        {Array.from({ length: N_ANS }, (_, i) => {
          const x = labW + i * (sq + gap);
          const done = i < answered, busy = i === busyAns;
          return (
            <g key={i}>
              <rect x={x} y={yA} width={sq} height={sq} rx={3} fill={done ? C.apple : busy ? C.apple : C.surface2}
                fillOpacity={done ? 0.85 : busy ? 0.2 + 0.5 * frac : 1} stroke={busy ? C.apple : C.line} strokeDasharray={done || busy ? undefined : "2 2"} />
              {busy && <path d={`M${x + sq / 2} ${yW + hW + 3} L${x + sq / 2} ${yA - 4}`} stroke={C.apple} strokeWidth={1.4} strokeDasharray="3 3" />}
            </g>
          );
        })}
        {answered > 0 && (
          <text x={labW} y={yA + sq + 15} fontSize={11.5} fill={C.ink2}>{fitTail(`“${ANS_WORDS.slice(0, answered).join("")}`, Math.floor(avail / 7))}</text>
        )}
      </svg>
    </div>
  );
}

/** Keep the end of a string that must fit in `n` characters. */
const fitTail = (str, n) => (str.length <= n ? str : "…" + str.slice(str.length - n + 1));

function Timeline({ pre, dec }) {
  const [attach, width] = useElementWidth(560);
  const W = Math.max(260, width);
  const total = pre + dec;
  const step = niceStep(total / 4);
  const ticks = [];
  for (let v = 0; v <= total + 1e-9; v += step) ticks.push(v);
  const max = Math.max(total, ticks[ticks.length - 1]);
  const X = (s) => (s / max) * (W - 2) + 1;
  const H = 66, y = 16, h = 22;
  const preLabelInside = X(pre) > 120;
  return (
    <div ref={attach} style={{ width: "100%", minWidth: 0 }}>
      <svg width={W} height={H} style={{ display: "block" }} role="img"
        aria-label={`Timeline: prefill ${fmtS(pre)} then decode ${fmtS(dec)}. Time to first token ${fmtS(pre)}.`}>
        <rect x={X(0)} y={y} width={Math.max(2, X(pre) - X(0))} height={h} fill={C.tech} rx={2} />
        <rect x={X(pre)} y={y} width={Math.max(1, X(total) - X(pre))} height={h} fill={C.apple} fillOpacity={0.85} rx={2} />
        <line x1={X(pre)} x2={X(pre)} y1={y - 6} y2={y + h} stroke={C.ink} strokeWidth={1.2} />
        <text x={Math.min(X(pre) + 4, W - 150)} y={y - 5} fontSize={11.5} fill={C.ink}>first token at {fmtS(pre)}</text>
        {preLabelInside && <text x={X(pre) - 6} y={y + 15} textAnchor="end" fontSize={11.5} fill={C.onAccent}>prefill</text>}
        {X(total) - X(pre) > 70 && <text x={X(pre) + 6} y={y + 15} fontSize={11.5} fill={C.onAccent}>decode {fmtS(dec)}</text>}
        {ticks.map((v) => (
          <g key={v}>
            <line x1={X(v)} x2={X(v)} y1={y + h} y2={y + h + 4} stroke={C.muted} />
            <text x={X(v)} y={y + h + 16} fontSize={11} fill={C.muted} textAnchor={v === 0 ? "start" : X(v) > W - 20 ? "end" : "middle"}>{v === 0 ? "0" : fmtTick(v)}</text>
          </g>
        ))}
      </svg>
      <Legend items={[{ label: "prefill (whole prompt, in parallel)", color: C.tech }, { label: "decode (one token at a time)", color: C.apple }]} />
    </div>
  );
}

function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(x)));
  const m = x / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}
const fmtTick = (s) => (s < 1 ? `${+(s * 1000).toPrecision(3)} ms` : `${+s.toPrecision(3)} s`);

// ---------------------------------------------------------------------------
// Tab 3: why output costs more - batching shares the weight reads
// ---------------------------------------------------------------------------
const BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256];
const CTXS = [1000, 2000, 4000, 8000, 16000, 32000];

export function PriceTab() {
  const [bi, setBi] = useState(6);
  const [ci, setCi] = useState(1);
  const [bits, setBits] = useState(16);
  const want = BATCHES[bi], ctx = CTXS[ci];
  const wb = weightBytes(bits);
  const fit = Math.max(1, Math.floor((MEM - wb) / (ctx * KV_BYTES)));
  const batch = Math.min(want, fit);
  const used = wb + batch * ctx * KV_BYTES;
  // GPU-seconds per million tokens
  const inSec = (flopsPerToken(ctx / 2) / FLOPS) * 1e6;
  const step = decodeStep(ctx, batch, bits);
  const outSec = (step / batch) * 1e6;
  const memBound = (wb + batch * ctx * KV_BYTES) / BW >= (batch * flopsPerToken(ctx)) / FLOPS;
  const ratio = outSec / inSec;
  const tps = 1 / step;
  return (
    <div className="stack" style={{ gap: 12 }}>
      <PerTokenBars inSec={inSec} outSec={outSec} />
      <div className="cost-tiles" style={TILES}>
        <Tile label="output ÷ input" value={`${ratio < 10 ? ratio.toFixed(1) : fmtInt(ratio)}×`} note="GPU time per token" />
        <Tile label="each user sees" value={`${fmtInt(tps)} tok/s`} note="answer speed" />
      </div>
      <div>
        <Meter label="GPU memory (weights + KV caches)" value={used / MEM} display={`${(used / 1e9).toFixed(0)} / ${MEM / 1e9} GB`} color={used / MEM > 0.95 ? C.amber : C.violet} />
      </div>
      <div className="row" style={{ gap: 14, alignItems: "flex-end" }}>
        <div style={{ flex: "1 1 170px", minWidth: 150 }}>
          <Slider label="users sharing the GPU" value={bi} min={0} max={BATCHES.length - 1} step={1} onChange={setBi} color={C.violet}
            format={(i) => (BATCHES[i] > batch ? `${BATCHES[i]} → ${batch} fit` : BATCHES[i])} ariaLabel="users sharing the GPU (batch size)" />
        </div>
        <div style={{ flex: "1 1 170px", minWidth: 150 }}>
          <Slider label="context per user" value={ci} min={0} max={CTXS.length - 1} step={1} onChange={setCi} color={C.tech}
            format={(i) => `${fmtCompact(CTXS[i])} tokens`} ariaLabel="context length per user" />
        </div>
      </div>
      <div className="row" style={{ gap: 8 }}>
        <span className="label">weights</span>
        <Segmented ariaLabel="Weight precision" value={bits} onChange={setBits}
          options={[{ value: 16, label: "16-bit" }, { value: 4, label: "4-bit (quantised)" }]} />
      </div>
      <Caption style={{ color: C.ink2, minHeight: 54 }}>
        <span aria-live="polite">{priceNote({ batch, want, ratio, memBound, bits, ctx })}</span>
      </Caption>
    </div>
  );
}

function priceNote({ batch, want, ratio, memBound, bits, ctx }) {
  if (want > batch) return `Only ${batch} users’ KV caches fit beside the weights at ${fmtCompact(ctx)} tokens each. Long contexts cap batching, which is one reason long prompts can cost more per token.`;
  if (batch === 1) return `Alone, every decode step reads all ${bits === 16 ? "16" : "4"} GB of weights for one token, so an output token takes about ${fmtInt(ratio)}× the GPU time of an input token. Add users.`;
  if (!memBound) return `Now the arithmetic, not memory reads, limits each step: output is down to about ${ratio.toFixed(1)}× input. Each user still waits for every step.`;
  return `${batch} users share each read of the weights, so each output token costs much less. But every user’s KV cache must also be read each step, so output stays about ${ratio < 10 ? ratio.toFixed(1) : fmtInt(ratio)}× input.`;
}

function PerTokenBars({ inSec, outSec }) {
  const [attach, width] = useElementWidth(560);
  const W = Math.max(260, width);
  const labW = 96, valW = 64;
  const bw = W - labW - valW;
  const max = Math.max(inSec, outSec);
  const step = niceStep(max / 3);
  const top = Math.ceil(max / step) * step;
  const X = (v) => labW + (v / top) * bw;
  const rows = [
    { label: "input token", v: inSec, c: C.tech },
    { label: "output token", v: outSec, c: C.apple },
  ];
  const ticks = [];
  for (let v = 0; v <= top + 1e-9; v += step) ticks.push(v);
  const H = 104;
  return (
    <div ref={attach} style={{ width: "100%", minWidth: 0 }}>
      <svg width={W} height={H} style={{ display: "block" }} role="img"
        aria-label={`GPU-seconds per million tokens: input ${fmtInt(inSec)}, output ${fmtInt(outSec)}.`}>
        <text x={0} y={12} fontSize={11.5} fill={C.muted}>GPU-seconds per million tokens (illustrative)</text>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={X(v)} x2={X(v)} y1={22} y2={84} stroke={C.line2} />
            <text x={X(v)} y={98} fontSize={11} fill={C.muted} textAnchor={v === 0 ? "start" : "middle"}>{fmtCompact(v)}</text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = 28 + i * 28;
          return (
            <g key={r.label}>
              <text x={labW - 8} y={y + 13} fontSize={12} fill={C.ink2} textAnchor="end">{r.label}</text>
              <rect x={labW} y={y} width={Math.max(2, X(r.v) - labW)} height={18} rx={2} fill={r.c} fillOpacity={0.85} />
              <text x={Math.min(X(r.v) + 6, W - valW + 6)} y={y + 13} fontSize={12} fill={C.ink} fontWeight={600}>{fmtInt(r.v)}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------------------
export const TILES = { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))", gap: 8 };
export const TILE = { background: C.surface2, border: `1px solid ${C.line2}`, borderRadius: 8, padding: "8px 10px", minWidth: 0 };
export function Tile({ label, value, note, color }) {
  return (
    <div style={TILE}>
      <div className="label" style={{ fontSize: 11 }}>{label}</div>
      <div style={{ fontFamily: "var(--font-mono)", fontSize: 18, fontWeight: 700, color: color || C.ink, lineHeight: 1.3 }}>{value}</div>
      {note && <div className="caption">{note}</div>}
    </div>
  );
}

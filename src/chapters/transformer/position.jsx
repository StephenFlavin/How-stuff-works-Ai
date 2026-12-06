import { useMemo, useRef, useState } from "react";
import { C } from "../../theme.js";
import { Term, Slider, Segmented, Caption, Label, Legend, Button, useTip } from "../../ui/index.js";
import { softmax, rng, clamp } from "../../lib/math.js";
import { useTween, useElementWidth, useNarrow, useCoarsePointer } from "../../lib/hooks.js";

export const meta = {
  title: "Where each token sits",
  lede: "Attention is order-blind on its own, so position is added by rotating vectors.",
  layout: "wide",
};

// ---------------------------------------------------------------------------
// RoPE maths (real, just scaled down). A head of dimension D = 2P is split into
// P two-dimensional pairs. Pair i is rotated by angle pos * theta_i where
// theta_i = BASE^(-2i/D). We use BASE = 100 so the decay fits in ~32 positions;
// real models use 10 000 or more and decay over much longer distances.
// ---------------------------------------------------------------------------
const P = 16;
const D = 2 * P;
const BASE = 100;
const THETA = Array.from({ length: P }, (_, i) => Math.pow(BASE, (-2 * i) / D));
const DIALS = [0, 4, 8, 12]; // which pairs get a dial (fast -> slow)
const SINGLE = 4; // the single-frequency curve shown for contrast
const MAX_POS = 32;

/** q.k after rotating q by position m and k by position n, pair by pair. */
function ropeDot(q, k, m, n) {
  let s = 0;
  for (let i = 0; i < P; i++) {
    const a = m * THETA[i], b = n * THETA[i];
    const qx = q[2 * i] * Math.cos(a) - q[2 * i + 1] * Math.sin(a);
    const qy = q[2 * i] * Math.sin(a) + q[2 * i + 1] * Math.cos(a);
    const kx = k[2 * i] * Math.cos(b) - k[2 * i + 1] * Math.sin(b);
    const ky = k[2 * i] * Math.sin(b) + k[2 * i + 1] * Math.cos(b);
    s += qx * kx + qy * ky;
  }
  return s;
}
const plainDot = (q, k) => q.reduce((s, v, i) => s + v * k[i], 0);

/** Score for a query and key with identical content (unit length per pair), averaged. */
const avgScore = (delta) => THETA.reduce((s, t) => s + Math.cos(delta * t), 0) / P;
const CURVE = Array.from({ length: MAX_POS + 1 }, (_, d) => ({ d, all: avgScore(d), one: Math.cos(d * THETA[SINGLE]) }));

// Toy content vectors for the order-blind demo (deterministic).
function vec(seed, scale = 1) {
  const r = rng(seed);
  return Array.from({ length: D }, () => (r() * 2 - 1) * scale);
}
const BLIND_K = { dog: vec(11), bites: vec(23), man: vec(37), ".": vec(41) };
const BLIND_Q = vec(53);

// ---------------------------------------------------------------------------

export function Body() {
  return (
    <>
      <p>
        <Term k="attention">Attention</Term> compares tokens by their content alone. Feed it
        &ldquo;dog bites man&rdquo; or &ldquo;man bites dog&rdquo; and it sees the same bag of three
        words with the same scores, so the final token gets exactly the same blend. Who bit whom is
        lost. The model needs to be told where each token sits.
      </p>
      <p>
        Most current models use <Term k="RoPE">RoPE</Term>. Each <Term k="query">query</Term> and{" "}
        <Term k="key">key</Term> vector is chopped into many little 2-D pairs, and each pair is{" "}
        <b>rotated</b> by an angle proportional to the token&rsquo;s position. Some pairs spin fast
        per step, others crawl, like the hands of a clock.
      </p>
      <p>
        The trick: when a query at position <i>m</i> meets a key at position <i>n</i>, only the{" "}
        <b>difference</b> between their angles matters. So the score depends on the gap{" "}
        <i>m&nbsp;−&nbsp;n</i>, not on where the pair sits in the text. Drag <b style={{ color: C.apple }}>apple</b>{" "}
        to change the gap, or shift the whole sentence and watch the score stay put.
      </p>
      <p>
        One fast pair alone just oscillates: it comes back round and can&rsquo;t tell 1 step from 21.
        Add up many pairs at different speeds and they only all agree when the tokens are close, so
        the summed score tends to <b>fade with distance</b>. Nearby words get an easier hearing.
      </p>
      <p className="aside">
        Pair <i>i</i> turns by θ<sub>i</sub> = base<sup>−2i/d</sup> radians per position. Here d = 32
        and base = 100 so the fade fits on screen (illustrative); real models use base 10 000 or more
        and fade over thousands of tokens. Earlier designs <i>added</i> a position vector to each
        embedding instead: fixed sine waves in the original transformer, or a learned vector per
        position, which can&rsquo;t handle positions longer than it was trained on.
      </p>
    </>
  );
}

// ---------------------------------------------------------------------------
// 1. Order-blind demo
// ---------------------------------------------------------------------------
const SENTENCES = [["dog", "bites", "man", "."], ["man", "bites", "dog", "."]];

function OrderBlind({ onNext }) {
  const narrow = useNarrow();
  const [mode, setMode] = useState("none");
  const rows = useMemo(() => SENTENCES.map((toks) => {
    const q = BLIND_Q, m = toks.length - 1;
    const scores = toks.map((t, n) => (mode === "rope" ? ropeDot(q, BLIND_K[t], m, n) : plainDot(q, BLIND_K[t])) / Math.sqrt(D));
    return { toks, w: softmax(scores.map((s) => s * 2.2)) };
  }), [mode]);
  // Is the "dog" weight (and so the blend) the same in both orders?
  const wOf = (r, word) => r.w[r.toks.indexOf(word)];
  const same = ["dog", "man", "bites"].every((x) => Math.abs(wOf(rows[0], x) - wOf(rows[1], x)) < 1e-9);

  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <Label>{narrow ? "" : "1 · "}What the final “.” attends to</Label>
        <Segmented ariaLabel="Position information" value={mode} onChange={setMode}
          options={[{ value: "none", label: "no position" }, { value: "rope", label: "with RoPE" }]} />
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: 10 }}>
        {rows.map((r, ri) => (
          <div key={ri} style={{ background: C.surface2, borderRadius: 8, padding: "10px 12px" }}>
            <div style={{ display: "grid", gridTemplateColumns: `repeat(${r.toks.length}, 1fr)`, gap: 6, alignItems: "end" }}>
              {r.toks.map((t, j) => (
                <div key={j} style={{ textAlign: "center" }}>
                  <div style={{ height: 44, display: "flex", alignItems: "flex-end", justifyContent: "center" }}>
                    <div title={`${t}: ${(r.w[j] * 100).toFixed(0)}%`} style={{
                      width: 16, height: Math.max(2, r.w[j] * 44 * 1.6), maxHeight: 44, background: C.violet,
                      borderRadius: "4px 4px 0 0", transition: "height 0.35s",
                    }} />
                  </div>
                  <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted }}>{(r.w[j] * 100).toFixed(0)}%</div>
                  <div style={{ fontFamily: "var(--font-serif)", fontSize: 15, fontWeight: j === r.toks.length - 1 ? 700 : 400, color: C.ink }}>{t}</div>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
      <div className="caption" style={{ color: same ? C.bad : C.good, fontWeight: 700 }}>
        {same
          ? <>✗ <span style={{ color: C.ink2, fontWeight: 400 }}>identical weights for each word, so an identical blend: the order is invisible</span></>
          : <>✓ <span style={{ color: C.ink2, fontWeight: 400 }}>the weights now differ with each word&rsquo;s place, so the two sentences come out different</span></>}
      </div>
      {onNext && <div><Button variant="secondary" small onClick={onNext}>Next: how RoPE rotates ›</Button></div>}
    </div>
  );
}

// ---------------------------------------------------------------------------
// 2. Ruler with draggable words. Laid out at its real pixel width. The key
//    (ripe) sits above the axis and the query (apple) below it, so the two
//    pills never overlap even at a gap of 1.
// ---------------------------------------------------------------------------
const PILL_W = 54, PILL_H = 30, RX0 = 30;

function Ruler({ start, gap, setStart, setGap }) {
  const [measureRef, W] = useElementWidth(420);
  const svgRef = useRef(null);
  const drag = useRef(null);
  const slot = (W - 2 * RX0) / MAX_POS;
  const px = (pos) => RX0 + pos * slot;
  const AY = 50, H = 116; // axis y, total height
  const toPos = (e) => {
    const r = svgRef.current.getBoundingClientRect();
    return Math.round(((e.clientX - r.left) * (W / r.width) - RX0) / slot);
  };
  const down = (which) => (e) => {
    drag.current = { which, offset: toPos(e) - (which === "apple" ? start + gap : start) };
    svgRef.current.setPointerCapture?.(e.pointerId);
  };
  const move = (e) => {
    if (!drag.current) return;
    const p = toPos(e) - drag.current.offset;
    if (drag.current.which === "apple") setGap(clamp(p - start, 1, MAX_POS - start));
    else setStart(clamp(p, 0, MAX_POS - gap));
  };
  const up = () => { drag.current = null; };
  const qPos = start + gap;

  const pill = (pos, text, color, tint, which, top) => {
    const y = top ? 4 : H - 4 - PILL_H;
    return (
      <g onPointerDown={down(which)} style={{ cursor: "grab" }} role="slider" aria-label={`${text} position`} aria-valuenow={pos}>
        <line x1={px(pos)} y1={top ? y + PILL_H : AY} x2={px(pos)} y2={top ? AY : y} stroke={color} strokeWidth={2} />
        <rect x={px(pos) - PILL_W / 2} y={y} width={PILL_W} height={PILL_H} rx={PILL_H / 2} fill={tint} stroke={color} strokeWidth={1.5} />
        <text x={px(pos)} y={y + PILL_H / 2 + 5} textAnchor="middle" fontSize={14} fontWeight={700} fill={C.ink} className="serif">{text}</text>
        {/* finger-sized hit area */}
        <rect x={px(pos) - PILL_W / 2 - 6} y={y - 4} width={PILL_W + 12} height={PILL_H + 8} fill="transparent" />
      </g>
    );
  };
  const earlierFits = px(start) - PILL_W / 2 - RX0 > 84;

  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", touchAction: "pan-y", userSelect: "none" }}
        onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
        <line x1={RX0} y1={AY} x2={px(MAX_POS)} y2={AY} stroke={C.line} strokeWidth={1} />
        {Array.from({ length: MAX_POS + 1 }, (_, p) => {
          const filler = p < start || (p > start && p < qPos);
          const showNum = p % 4 === 0 && Math.abs(px(p) - px(qPos)) > 9;
          return (
            <g key={p}>
              <circle cx={px(p)} cy={AY} r={p === start || p === qPos ? 4 : 2.4}
                fill={p === qPos ? C.apple : p === start ? C.violet : filler ? C.muted : C.line2} />
              {showNum && <text x={px(p)} y={AY + 18} textAnchor="middle" fontSize={12} fill={C.muted}>{p}</text>}
            </g>
          );
        })}
        {earlierFits && <text x={RX0} y={24} fontSize={12} fill={C.muted}>earlier text</text>}
        {pill(start, "ripe", C.violet, C.violetTint, "ripe", true)}
        {pill(qPos, "apple", C.apple, C.appleTint, "apple", false)}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 3. Dials: one per frequency pair. Key hand (violet) at n*theta, query hand
//    (apple) at m*theta, the gap angle in amber. `size` is the on-screen width
//    in px; text is sized from it so it stays >= 12px however small the dial.
// ---------------------------------------------------------------------------
function Dial({ i, m, n, label, size }) {
  const k = 100 / Math.max(40, size); // viewBox units per screen px
  const R = 34, cx = 50, cy = 42;
  const a = m * THETA[i], b = n * THETA[i];
  const hand = (ang) => [cx + R * Math.cos(ang), cy - R * Math.sin(ang)];
  const [qx, qy] = hand(a), [kx, ky] = hand(b);
  // gap arc from key angle to query angle (wrapped to -pi..pi)
  let g = (a - b) % (2 * Math.PI);
  if (g > Math.PI) g -= 2 * Math.PI;
  if (g < -Math.PI) g += 2 * Math.PI;
  const r2 = 16;
  const steps = 24;
  const arc = Array.from({ length: steps + 1 }, (_, s) => {
    const t = b + (g * s) / steps;
    return `${s ? "L" : "M"}${(cx + r2 * Math.cos(t)).toFixed(2)},${(cy - r2 * Math.sin(t)).toFixed(2)}`;
  }).join(" ");
  const c = Math.cos(g);
  const f1 = 12 * k, f2 = 11.5 * k;
  const y1 = cy + R + 4 + f1, y2 = y1 + f2 * 1.25, yb = y2 + 9 * k + 2, H = yb + 6;
  const rate = size < 100 ? `θ ${THETA[i].toFixed(2)}` : `${THETA[i].toFixed(2)} rad/step`;
  return (
    <svg viewBox={`0 0 100 ${H}`} width="100%" style={{ display: "block", maxWidth: 130 }}>
      <circle cx={cx} cy={cy} r={R} fill="none" stroke={C.line} strokeWidth={1} />
      <path d={arc} fill="none" stroke={C.amber} strokeWidth={2.5} strokeLinecap="round" />
      <line x1={cx} y1={cy} x2={kx} y2={ky} stroke={C.violet} strokeWidth={2.5} strokeLinecap="round" />
      <line x1={cx} y1={cy} x2={qx} y2={qy} stroke={C.apple} strokeWidth={2.5} strokeLinecap="round" />
      <circle cx={cx} cy={cy} r={2.5} fill={C.ink} />
      <text x={cx} y={y1} textAnchor="middle" fontSize={f1} fill={C.ink2} fontWeight={700}>{label}</text>
      <text x={cx} y={y2} textAnchor="middle" fontSize={f2} fill={C.muted}>{rate}</text>
      {/* cos(gap) mini bar */}
      <line x1={18} y1={yb} x2={82} y2={yb} stroke={C.line2} strokeWidth={4} strokeLinecap="round" />
      <line x1={50} y1={yb} x2={50 + c * 32} y2={yb} stroke={C.ink2} strokeWidth={4} strokeLinecap="round" />
      <line x1={50} y1={yb - 4} x2={50} y2={yb + 4} stroke={C.muted} strokeWidth={1} />
    </svg>
  );
}

function Dials({ m, n }) {
  const [measureRef, W] = useElementWidth(420);
  const size = Math.min(130, (W - 3 * 6) / 4);
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 6, justifyItems: "center" }}>
        {DIALS.map((i, k) => <Dial key={i} i={i} m={m} n={n} size={size} label={["fastest", "fast", "slow", "slowest"][k]} />)}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 4. Score vs distance chart (real pixel width). Tapping/clicking a distance
//    moves apple to that gap.
// ---------------------------------------------------------------------------
function ScoreChart({ delta, start, setGap }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const [measureRef, W] = useElementWidth(420);
  const narrow = W < 400;
  const H = narrow ? 210 : 240, L = 34, R = 12, T = 26, B = 36;
  const x = (d) => L + (d / MAX_POS) * (W - L - R);
  const y = (v) => T + ((1 - v) / 2) * (H - T - B);
  const path = (key) => CURVE.map((p, i) => `${i ? "L" : "M"}${x(p.d).toFixed(1)},${y(p[key]).toFixed(1)}`).join(" ");
  const cur = CURVE[delta];
  const colW = (W - L - R) / MAX_POS;
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div ref={tipEl} style={{ position: "relative" }}>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
          {[-1, -0.5, 0, 0.5, 1].map((v) => (
            <g key={v}>
              <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={v === 0 ? C.line : C.line2} strokeWidth={1} />
              <text x={L - 6} y={y(v) + 4} textAnchor="end" fontSize={12} fill={C.muted}>{v}</text>
            </g>
          ))}
          {[0, 8, 16, 24, 32].map((d) => (
            <text key={d} x={x(d)} y={H - B + 16} textAnchor="middle" fontSize={12} fill={C.muted}>{d}</text>
          ))}
          <text x={(L + W - R) / 2} y={H - 3} textAnchor="middle" fontSize={12} fill={C.muted}>{narrow ? "distance m − n" : "relative distance m − n (positions)"}</text>
          <line x1={x(delta)} x2={x(delta)} y1={T} y2={H - B} stroke={C.amber} strokeWidth={1.5} strokeDasharray="3 3" />
          <path d={path("one")} fill="none" stroke={C.tech} strokeWidth={2} strokeDasharray="5 4" strokeLinejoin="round" />
          <path d={path("all")} fill="none" stroke={C.apple} strokeWidth={2} strokeLinejoin="round" />
          <circle cx={x(delta)} cy={y(cur.one)} r={4.5} fill={C.tech} stroke={C.surface} strokeWidth={2} />
          <circle cx={x(delta)} cy={y(cur.all)} r={5} fill={C.apple} stroke={C.surface} strokeWidth={2} />
          <text x={x(MAX_POS) - 2} y={y(CURVE[MAX_POS].all) - 9} textAnchor="end" fontSize={12} fontWeight={700} fill={C.ink2}>sum of 16</text>
          <text x={x(20)} y={y(1) - 8} textAnchor="middle" fontSize={12} fontWeight={700} fill={C.ink2}>one pair</text>
          {CURVE.map((p) => (
            <rect key={p.d} x={x(p.d) - colW / 2} y={T} width={colW} height={H - T - B}
              fill="transparent" onClick={() => p.d >= 1 && setGap(clamp(p.d, 1, MAX_POS - start))}
              {...tipOn(<>gap {p.d} · sum of 16: <b>{p.all.toFixed(2)}</b> · one pair: {p.one.toFixed(2)}</>)} />
          ))}
        </svg>
        {tipNode}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------

function RotationPanel({ start, gap, setStart, setGap, narrow }) {
  const coarse = useCoarsePointer();
  const tStart = useTween(start, 6);
  const tGap = useTween(gap, 6);
  const n = tStart, m = tStart + tGap;
  const score = avgScore(gap);
  const legend = [{ label: "all 16 pairs summed (averaged)", color: C.apple }, { label: "one pair alone (θ = 0.32)", color: C.tech }];
  const sliders = (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
      <Slider label={narrow ? "gap" : "gap (move apple)"} value={gap} min={1} max={MAX_POS - start} onChange={setGap} />
      <Slider label={narrow ? "shift both" : "shift both words"} value={start} min={0} max={MAX_POS - gap} onChange={setStart} color={C.violet} />
    </div>
  );
  const dialLegend = (
    <div className="legend" style={{ justifyContent: "center" }}>
      <span><i style={{ background: C.violet }} />ripe (key) angle</span>
      <span><i style={{ background: C.apple }} />apple (query) angle</span>
      <span><i style={{ background: C.amber }} />gap → cos(gap) bar</span>
    </div>
  );
  const readout = (
    <div style={{ display: "flex", gap: narrow ? 14 : 18, flexWrap: "wrap", alignItems: "baseline" }}>
      <div><span className="caption">positions </span><b style={{ fontFamily: "var(--font-mono)" }}>{start} → {start + gap}</b></div>
      <div><span className="caption">gap </span><b style={{ fontFamily: "var(--font-mono)" }}>{gap}</b></div>
      <div><span className="caption">score </span><b style={{ fontFamily: "var(--font-mono)", color: C.ink }}>{score.toFixed(2)}</b></div>
    </div>
  );
  const caption = (
    <Caption>
      Shift both words and every hand turns, but each gap (amber) stays the same, so the score
      doesn&rsquo;t move. Only the gap changes it. {coarse ? "Tap" : "Click"} the chart to jump to a gap.
      Score here = q·k for a query and key with matching content, averaged over the pairs (illustrative scale).
    </Caption>
  );

  if (narrow) {
    return (
      <div className="stack" style={{ gap: 10 }}>
        <Label>Drag the words · query = apple, key = ripe</Label>
        <Ruler start={start} gap={gap} setStart={setStart} setGap={setGap} />
        {sliders}
        <Dials m={m} n={n} />
        {dialLegend}
        <div style={{ borderTop: `1px solid ${C.line2}`, marginTop: 2 }} />
        {readout}
        <ScoreChart delta={gap} start={start} setGap={setGap} />
        <Legend items={legend} />
        {caption}
      </div>
    );
  }
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: 22, alignItems: "start" }}>
      <div className="stack" style={{ gap: 10, minWidth: 0 }}>
        <Label>2 · Drag the words · query = apple, key = ripe</Label>
        <Ruler start={start} gap={gap} setStart={setStart} setGap={setGap} />
        <Dials m={m} n={n} />
        {dialLegend}
        {sliders}
      </div>
      <div className="stack" style={{ gap: 10, minWidth: 0 }}>
        <Label>3 · Score vs distance</Label>
        {readout}
        <ScoreChart delta={gap} start={start} setGap={setGap} />
        <Legend items={legend} />
        {caption}
      </div>
    </div>
  );
}

export function Visual() {
  const narrow = useNarrow();
  const [start, setStart] = useState(3);
  const [gap, setGap] = useState(5);
  const [tab, setTab] = useState("order");
  const panel = <RotationPanel start={start} gap={gap} setStart={setStart} setGap={setGap} narrow={narrow} />;

  if (narrow) {
    return (
      <div className="stack" style={{ gap: 14 }}>
        <Segmented ariaLabel="Part" value={tab} onChange={setTab}
          options={[{ value: "order", label: "1 · Order-blind" }, { value: "rope", label: "2 · Rotate & score" }]} />
        {tab === "order" ? <OrderBlind onNext={() => setTab("rope")} /> : panel}
      </div>
    );
  }
  return (
    <div className="stack" style={{ gap: 20 }}>
      <OrderBlind />
      <div style={{ borderTop: `1px solid ${C.line2}` }} />
      {panel}
    </div>
  );
}

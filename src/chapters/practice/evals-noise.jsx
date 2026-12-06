// Tab 1: sampling noise. Two models with known true accuracy each sit the same
// size of benchmark many times; every run is N real Bernoulli draws (seeded).
import { useMemo, useState } from "react";
import { C } from "../../theme.js";
import { Button, Slider, Callout, Caption, useTip } from "../../ui/index.js";
import { rng, fmtInt } from "../../lib/math.js";
import { useAnimationFrame, useReducedMotion, useElementWidth, useNarrow } from "../../lib/hooks.js";
import { Stat, normCdf, moe } from "./evals-ui.jsx";

const SIZES = [20, 50, 100, 200, 500, 1000, 2000, 5000];
const RUNS = 200;
const P_A = 0.72;
const X0 = 40, X1 = 100; // score axis, %

/** RUNS benchmark scores (%) for a model with true accuracy p on n questions. */
function simulate(model, n, p) {
  const out = new Array(RUNS);
  for (let r = 0; r < RUNS; r++) {
    // same uniforms for every p, so moving the accuracy slider shifts the runs smoothly
    const u = rng(model * 7919 + r * 104729 + n * 13);
    let k = 0;
    for (let i = 0; i < n; i++) if (u() < p) k++;
    out[r] = (k / n) * 100;
  }
  return out;
}

const jitter = (() => { const r = rng(31); return Array.from({ length: RUNS * 2 }, () => r()); })();

export function NoiseTab() {
  const narrow = useNarrow();
  const reduced = useReducedMotion();
  const [nIdx, setNIdx] = useState(2);
  const [pB, setPB] = useState(75);
  const [shown, setShown] = useState(1);
  const [cur, setCur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const n = SIZES[nIdx];
  const a = useMemo(() => simulate(1, n, P_A), [n]);
  const b = useMemo(() => simulate(2, n, pB / 100), [n, pB]);

  useAnimationFrame((dt) => {
    const next = Math.min(RUNS, shown + Math.max(1, Math.round(dt * 160)));
    setShown(next); setCur(next - 1);
    if (next >= RUNS) setPlaying(false);
  }, playing);

  const runOnce = () => {
    if (shown < RUNS) { setShown(shown + 1); setCur(shown); } else setCur((cur + 1) % RUNS);
  };
  const runAll = () => {
    if (reduced) { setShown(RUNS); setCur(RUNS - 1); } else setPlaying(true);
  };
  const reset = () => { setPlaying(false); setShown(1); setCur(0); };

  const pa = P_A, pb = pB / 100, d = pb - pa;
  const sd = Math.sqrt((pa * (1 - pa) + pb * (1 - pb)) / n);
  const pAhead = d > 0 ? normCdf(d / sd) : 0.5;
  const need = d > 0 ? Math.ceil((1.645 ** 2 * (pa * (1 - pa) + pb * (1 - pb))) / (d * d)) : null;
  let bWins = 0, ties = 0;
  for (let r = 0; r < shown; r++) { if (b[r] > a[r]) bWins++; else if (b[r] === a[r]) ties++; }
  const sa = a[cur], sb = b[cur];
  const fmt = (v) => (n >= 1000 ? v.toFixed(1) : v.toFixed(n >= 200 ? 1 : 0)) + "%";

  const verdict = sb > sa
    ? <>the leaderboard puts <b style={{ color: C.tech }}>B</b> first, which happens to be right.</>
    : sb < sa
      ? <>the leaderboard puts <b style={{ color: C.apple }}>A</b> first, though B is {d > 0 ? "truly better" : "just as good"}.</>
      : <>a dead heat.</>;

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: narrow ? 8 : 16, alignItems: "flex-end" }}>
        <div style={{ flex: "1 1 200px", minWidth: 0 }}>
          <Slider label="questions in the benchmark" value={nIdx} min={0} max={SIZES.length - 1} step={1} onChange={setNIdx}
            color={C.ink2} format={(i) => fmtInt(SIZES[i])} ariaLabel="Number of questions in the benchmark" />
        </div>
        <div style={{ flex: "1 1 200px", minWidth: 0 }}>
          <Slider label="B’s true accuracy (A: 72%)" value={pB} min={72} max={85} step={0.5} onChange={setPB}
            color={C.tech} format={(v) => `${v}%`} ariaLabel="Model B's true accuracy" />
        </div>
      </div>
      <Strip a={a} b={b} n={n} pa={pa} pb={pb} shown={shown} cur={cur} />
      <Callout color={sb >= sa ? C.tech : C.apple}>
        <span aria-live="polite">Run {cur + 1}: A scored <b>{fmt(sa)}</b>, B scored <b>{fmt(sb)}</b>, so {verdict}</span>
      </Callout>
      <div className="row">
        <Button onClick={runOnce} disabled={playing}>Run again ▸</Button>
        <Button variant="secondary" onClick={runAll} disabled={playing || shown >= RUNS}>{narrow ? `Run ${RUNS}×` : `Run ${RUNS} times`}</Button>
        <Button variant="secondary" onClick={reset} disabled={playing || shown === 1}>Reset</Button>
      </div>
      <div className="row" style={{ gap: narrow ? 14 : 22, rowGap: 8, alignItems: "flex-start" }}>
        <Stat label="margin of error, A" value={`±${moe(pa, n).toFixed(1)} pts`} />
        <Stat label="B ahead, one run" value={d <= 0 ? "50/50" : pAhead > 0.999 ? ">99.9%" : `${Math.round(pAhead * 100)}% chance`} />
        <Stat label={`B ahead, ${shown} run${shown > 1 ? "s" : ""}`} value={`${bWins}${ties ? ` (+${ties} tie${ties > 1 ? "s" : ""})` : ""}`} />
        <Stat label="needed for 95%" value={need ? `≈${fmtInt(need)} q` : "never"} />
      </div>
      <Caption>Each dot is one run: {fmtInt(n)} fresh questions drawn from a large pool, each answered right or wrong. Dashed line: true accuracy. Ring: the run above. Bar: where 95% of runs land. “Needed for 95%”: benchmark size at which the better model comes out ahead in 95% of runs.</Caption>
    </div>
  );
}

function Strip({ a, b, n, pa, pb, shown, cur }) {
  const [measureRef, width] = useElementWidth(480);
  const { ref: attachTip, on: tipOn, node: tipNode } = useTip();
  const narrow = width < 440;
  const W = Math.max(280, width);
  const L = 10, R = 10;
  const x = (s) => L + ((s - X0) / (X1 - X0)) * (W - L - R);
  const rowH = narrow ? 68 : 76, gap = 10;
  const H = 2 * rowH + gap + 26;
  const rows = [
    { name: "A", p: pa, s: a, color: C.apple },
    { name: "B", p: pb, s: b, color: C.tech },
  ];
  const ticks = narrow ? [40, 60, 80, 100] : [40, 50, 60, 70, 80, 90, 100];
  const dotR = narrow ? 2.4 : 2.8;
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div ref={attachTip} style={{ position: "relative" }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="img"
          aria-label={`Benchmark scores over ${shown} runs of ${n} questions. Model A, true 72%: 95% of runs fall within ±${moe(pa, n).toFixed(1)} points. Model B, true ${(pb * 100).toFixed(1)}%: within ±${moe(pb, n).toFixed(1)} points.`}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={0} y2={H - 22} stroke={C.line2} />
              <text x={x(t)} y={H - 6} fontSize={11} fill={C.muted} textAnchor={t === X0 ? "start" : t === X1 ? "end" : "middle"}>{t}%</text>
            </g>
          ))}
          {rows.map((row, ri) => {
            const top = ri * (rowH + gap);
            const m = moe(row.p, n);
            const band = { y0: top + 22, y1: top + rowH - 14 };
            const lo = Math.max(X0, row.p * 100 - m), hi = Math.min(X1, row.p * 100 + m);
            const iy = top + rowH - 6;
            return (
              <g key={row.name}>
                <text x={L} y={top + 13} fontSize={12} fill={C.ink} fontWeight={700}>
                  <tspan fill={row.color}>Model {row.name}</tspan>
                  <tspan fill={C.muted} fontWeight={400}>{`  true ${(row.p * 100).toFixed(1)}%`}</tspan>
                </text>
                <line x1={x(row.p * 100)} x2={x(row.p * 100)} y1={band.y0 - 4} y2={iy + 4} stroke={C.ink} strokeWidth={1.2} strokeDasharray="3 2" />
                {row.s.slice(0, shown).map((s, r) => (
                  <circle key={r} cx={x(s)} cy={band.y0 + jitter[r * 2 + ri] * (band.y1 - band.y0)} r={dotR}
                    fill={row.color} opacity={r === cur ? 1 : 0.38} />
                ))}
                <circle cx={x(row.s[cur])} cy={band.y0 + jitter[cur * 2 + ri] * (band.y1 - band.y0)} r={6.5} fill="none" stroke={C.ink} strokeWidth={1.6} />
                <g {...tipOn(`Model ${row.name}: 95% of runs land between ${lo.toFixed(1)}% and ${hi.toFixed(1)}% (±${m.toFixed(1)} pts)`)}>
                  <rect x={x(lo) - 4} y={iy - 9} width={x(hi) - x(lo) + 8} height={18} fill="transparent" />
                  <line x1={x(lo)} x2={x(hi)} y1={iy} y2={iy} stroke={row.color} strokeWidth={3} strokeLinecap="round" />
                  <line x1={x(lo)} x2={x(lo)} y1={iy - 4} y2={iy + 4} stroke={row.color} strokeWidth={1.5} />
                  <line x1={x(hi)} x2={x(hi)} y1={iy - 4} y2={iy + 4} stroke={row.color} strokeWidth={1.5} />
                </g>
              </g>
            );
          })}
        </svg>
        {tipNode}
      </div>
    </div>
  );
}

// LoRA, part 1: the actual matrices. A 24x24 frozen W, a "true" fine-tuning
// update T (full rank, decaying spectrum), and the best rank-r LoRA update
// dW = B.A built from T's top-r singular directions. Everything is computed
// here in JS from a fixed seed.
import { useRef, useState, useSyncExternalStore } from "react";
import { C } from "../../theme.js";
import { rng, clamp } from "../../lib/math.js";
import { useAnimationFrame, useReducedMotion, useElementWidth } from "../../lib/hooks.js";
import { Button, Slider, Caption, Legend, useTip } from "../../ui/index.js";

const N = 24;
const RMAX = 8;

function gauss(r) {
  // Box-Muller from a uniform rng
  const u = Math.max(1e-9, r()), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function smooth(vec, times) {
  let x = vec;
  for (let t = 0; t < times; t++) x = x.map((_, i) => (x[Math.max(0, i - 1)] + 2 * x[i] + x[Math.min(N - 1, i + 1)]) / 4);
  return x;
}
function orthonormal(r, count) {
  const out = [];
  for (let k = 0; k < count; k++) {
    // early directions are smooth (broad structure), later ones are busier
    let v = smooth(Array.from({ length: N }, () => gauss(r)), Math.max(0, 2 - Math.floor(k / 3)));
    for (const u of out) {
      const d = v.reduce((s, x, i) => s + x * u[i], 0);
      v = v.map((x, i) => x - d * u[i]);
    }
    const n = Math.hypot(...v);
    out.push(v.map((x) => x / n));
  }
  return out;
}

/** Build all the fixed matrices once. */
function buildModel() {
  const r = rng(7);
  const W = Array.from({ length: N }, () => Array.from({ length: N }, () => gauss(r) * 0.5));
  const U = orthonormal(r, N);
  const V = orthonormal(r, N);
  const sigma = Array.from({ length: N }, (_, i) => 2.4 * Math.pow(0.62, i) + 0.06);
  const T = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) =>
    sigma.reduce((s, sg, k) => s + sg * U[k][i] * V[k][j], 0)));
  // optimum rank-r factors: B[:,k] = sqrt(s_k) u_k, A[k,:] = sqrt(s_k) v_k
  const Bstar = Array.from({ length: N }, (_, i) => Array.from({ length: RMAX }, (_, k) => Math.sqrt(sigma[k]) * U[k][i]));
  const Astar = Array.from({ length: RMAX }, (_, k) => Array.from({ length: N }, (_, j) => Math.sqrt(sigma[k]) * V[k][j]));
  // LoRA's actual init: A random (small), B exactly zero
  const A0 = Array.from({ length: RMAX }, () => Array.from({ length: N }, () => gauss(r) * 0.35));
  const tNorm = Math.hypot(...T.flat());
  return { W, T, Bstar, Astar, A0, tNorm, sigma };
}

function matmul(B, A, r) {
  return Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => {
    let s = 0;
    for (let k = 0; k < r; k++) s += B[i][k] * A[k][j];
    return s;
  }));
}

const relErr = (T, D, tNorm) => Math.hypot(...T.flatMap((row, i) => row.map((v, j) => v - D[i][j]))) / tNorm;

const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

/** Heatmap cells. Diverging: violet = positive, amber = negative. mono = grey. */
function Heat({ M, x, y, cell, scale, mono, tipOn, name, ref2 }) {
  const rows = M.length, cols = M[0].length;
  return (
    <g>
      <rect x={x - 1} y={y - 1} width={cols * cell + 2} height={rows * cell + 2} rx={3} fill={C.surface2} stroke={mono ? C.line : C.violet} strokeWidth={mono ? 1 : 1.2} />
      {M.map((row, i) => row.map((v, j) => {
        const t = clamp(v / scale, -1, 1);
        const op = mono ? 0.06 + 0.5 * Math.abs(t) : Math.pow(Math.abs(t), 0.8) * 0.95;
        const label = `${name}[${i + 1},${j + 1}] = ${v.toFixed(2)}${ref2 ? ` · target ${ref2[i][j].toFixed(2)}` : ""}`;
        return (
          <rect key={`${i}-${j}`} x={x + j * cell + 0.4} y={y + i * cell + 0.4} width={cell - 0.8} height={cell - 0.8} rx={1}
            fill={mono ? C.ink : t >= 0 ? C.violet : C.amber} fillOpacity={op} {...(tipOn ? tipOn(label) : {})} />
        );
      }))}
    </g>
  );
}

const model = buildModel();
const maxAbs = (M) => Math.max(...M.flat().map(Math.abs));
const SCALE = { W: maxAbs(model.W) * 0.9, D: maxAbs(model.T) * 0.75, B: maxAbs(model.Bstar) * 0.8, A: Math.max(maxAbs(model.Astar), maxAbs(model.A0)) * 0.8 };
const errs = Array.from({ length: RMAX }, (_, k) => relErr(model.T, matmul(model.Bstar, model.Astar, k + 1), model.tNorm));

// true when the step is single-column (visual above the prose, see theme.css), i.e. phones,
// phone landscape and tablets. There the visual can be ~700px wide, and the scaled-up
// desktop board would put the rank slider ~800px below ΔW.
const SINGLE_COL = "(max-width: 980px)";
function useSingleColumn() {
  return useSyncExternalStore(
    (cb) => { const mq = window.matchMedia(SINGLE_COL); mq.addEventListener("change", cb); return () => mq.removeEventListener("change", cb); },
    () => window.matchMedia(SINGLE_COL).matches,
    () => false,
  );
}

export function MatrixPanel() {
  const [attachSize, width] = useElementWidth(600);
  const narrow = width < 470;
  const singleCol = useSingleColumn();
  const stacked = narrow || singleCol; // phone composition: slider right under ΔW
  const reduced = useReducedMotion();
  const [rank, setRank] = useState(4);
  const [train, setTrain] = useState(1); // 0 = initialisation, 1 = trained
  const [playing, setPlaying] = useState(false);
  const tRef = useRef(1);
  const { ref: attachTip, on: tipOn, node: tipNode } = useTip();

  useAnimationFrame((dt) => {
    const next = Math.min(1, tRef.current + dt / 2.4);
    tRef.current = next;
    setTrain(next);
    if (next >= 1) setPlaying(false);
  }, playing);

  const startTraining = () => {
    if (reduced) { tRef.current = 1; setTrain(1); return; }
    tRef.current = 0; setTrain(0); setPlaying(true);
  };

  const e = ease(train);
  const B = model.Bstar.map((row) => row.map((v) => v * e));
  const A = model.Astar.map((row, k) => row.map((v, j) => (1 - e) * model.A0[k][j] + e * v));
  const D = matmul(B, A, rank);
  const residual = model.T.map((row, i) => row.map((v, j) => v - D[i][j]));
  const err = relErr(model.T, D, model.tNorm);

  // ---- layout (viewBox units) ----
  const c = narrow ? 5.2 : 7, S = N * c;
  const top = 14 + RMAX * c + 10; // room for A above dW
  const xW = 6, xB = xW + S + (narrow ? 26 : 34), xD = xB + RMAX * c + (narrow ? 10 : 12);
  const W1 = xD + S + 6;
  const row2 = top + S + 62;
  const c2 = narrow ? 3.6 : 5, S2 = N * c2;
  const xT = 6, xR = xT + S2 + (narrow ? 22 : 28), xC = xR + S2 + (narrow ? 22 : 34), wC = W1 - xC - 6;
  const H = row2 + 18 + S2 + 34;
  const chartH = S2;

  const controls = (
    <div className="row" style={{ alignItems: "flex-end", gap: narrow ? 10 : 16 }}>
      <div style={{ flex: "1 1 220px" }}>
        <Slider label="rank r" value={rank} min={1} max={RMAX} step={1} onChange={setRank} color={C.violet}
          format={(v) => `${v}  ·  ${Math.round(err * 100)}% error left`} ticks={stacked ? undefined : ["1", "4", "8"]} />
      </div>
      <Button variant="secondary" small onClick={startTraining} disabled={playing}>▶ Train from B = 0</Button>
    </div>
  );
  const legend = <Legend items={[{ label: narrow ? "frozen (grey)" : "frozen weight (grey)", color: C.muted }, { label: "positive", color: C.violet }, { label: "negative", color: C.amber }]} />;

  if (stacked) {
    // phones: one column. Wider single-column screens (tablet, phone landscape): the same
    // composition at a larger scale, with the error bars and target/missing side by side.
    // side by side: error bars get >= 340px (rank bars >= 38px wide to tap), the pair what's left
    const S2 = Math.min(170, matrixCell(width) * N, (width - 28 - 340 - 32) / 2);
    const pairW = 2 * S2 + 32, errW = width - pairW - 28; // +4: room for the heatmap outline
    const sideBySide = !narrow && S2 >= 120;
    const verb = narrow ? "tap" : "click or tap";
    return (
      <div className="stack" style={{ gap: 12, width: "100%", minWidth: 0 }}>
        <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}><div style={{ position: "relative" }} ref={attachTip}>
          <div className="stack" style={{ gap: 12 }}>
            <NarrowTop w={width} rank={rank} B={B} A={A} D={D} train={train} err={err} tipOn={tipOn} />
            {controls}
            {sideBySide ? (
              <div style={{ display: "flex", gap: 28, alignItems: "flex-start" }}>
                <div style={{ flex: `0 1 ${errW}px`, minWidth: 0 }}><NarrowErrors w={errW} chartH={S2 - 24} rank={rank} setRank={setRank} tipOn={tipOn} /></div>
                <div style={{ flex: `0 1 ${pairW}px`, minWidth: 0 }}><NarrowPair w={pairW} size={S2} residual={residual} tipOn={tipOn} /></div>
              </div>
            ) : (
              <>
                <NarrowErrors w={width} rank={rank} setRank={setRank} tipOn={tipOn} />
                <NarrowPair w={width} residual={residual} tipOn={tipOn} />
              </>
            )}
          </div>
          {tipNode}
        </div></div>
        {legend}
        <Caption>
          Each row of ΔW mixes just r patterns, so low ranks look striped. Bars: the best possible rank-r fit; {verb} one to pick that rank. {verb[0].toUpperCase() + verb.slice(1)} any cell for its value.
        </Caption>
      </div>
    );
  }

  return (
    <div className="stack">
      <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}><div style={{ position: "relative" }} ref={attachTip}>
        <svg viewBox={`0 0 ${W1} ${H}`} width="100%" role="img"
          aria-label={`Frozen W plus LoRA update B times A at rank ${rank}; it captures ${Math.round((1 - err * err) * 100)}% of the target update's energy.`}>
          <text x={xW} y={24} fontSize={narrow ? 13 : 15} fill={C.ink} className="serif" fontWeight={700}>
            W<tspan fill={C.muted} fontWeight={400}> + </tspan><tspan fill={C.violet}>(α/r)·B·A</tspan>
          </text>
          <text x={xW} y={40} fontSize={10} fill={C.muted}>what the layer uses</text>
          {/* W frozen */}
          <text x={xW} y={top - 8} fontSize={11} fill={C.ink} fontWeight={700}>W  (frozen)</text>
          <Heat M={model.W} x={xW} y={top} cell={c} scale={SCALE.W} mono tipOn={tipOn} name="W" />
          <text x={xW} y={top + S + 16} fontSize={10.5} fill={C.muted}>{narrow ? "576 weights" : "24×24 = 576 weights, untouched"}</text>

          <text x={xW + S + 17} y={top + S / 2 + 6} fontSize={20} fill={C.ink2} textAnchor="middle">+</text>

          {/* B (N x r), A (r x N) arranged as a multiplication: B on the left, A on top */}
          <Heat M={B.map((row) => row.slice(0, rank))} x={xB + (RMAX - rank) * c} y={top} cell={c} scale={SCALE.B} tipOn={tipOn} name="B" />
          <text x={xB + RMAX * c - 1} y={top + S + 16} fontSize={11} fill={C.violet} fontWeight={700} textAnchor="end">B</text>
          <text x={xB + RMAX * c - 1} y={top + S + 29} fontSize={10} fill={C.muted} textAnchor="end">24×{rank}</text>
          <Heat M={A.slice(0, rank)} x={xD} y={top - 6 - rank * c} cell={c} scale={SCALE.A} tipOn={tipOn} name="A" />
          <text x={xD - 6} y={top - 6 - (rank * c) / 2 + 4} fontSize={11} fill={C.violet} fontWeight={700} textAnchor="end">A</text>
          <text x={xD + S} y={top - 10 - rank * c} fontSize={10} fill={C.muted} textAnchor="end">{rank}×24</text>

          <Heat M={D} x={xD} y={top} cell={c} scale={SCALE.D} tipOn={tipOn} name="ΔW" ref2={model.T} />
          <text x={xD} y={top + S + 16} fontSize={11} fill={C.ink} fontWeight={700}>ΔW = B·A</text>
          <text x={xD} y={top + S + 29} fontSize={10} fill={C.muted}>{narrow ? "" : `rank ${rank} · `}{2 * N * rank} trained numbers</text>
          {train < 1 && (<g>
            <rect x={xD + S / 2 - 62} y={top + S / 2 - 11} width={124} height={22} rx={11} fill={C.surface} stroke={C.violet} />
            <text x={xD + S / 2} y={top + S / 2 + 4} textAnchor="middle" fontSize={11} fill={C.ink} fontWeight={700}>
              {train === 0 ? "B = 0 → ΔW = 0" : `training… ${Math.round(train * 100)}%`}
            </text></g>
          )}

          {/* row 2: target, what's missed, error by rank */}
          <line x1={6} x2={W1 - 6} y1={row2 - 16} y2={row2 - 16} stroke={C.line2} />
          <text x={xT} y={row2 + 6} fontSize={10.5} fill={C.ink} fontWeight={700}>target update</text>
          <Heat M={model.T} x={xT} y={row2 + 14} cell={c2} scale={SCALE.D} tipOn={tipOn} name="target" />
          <text x={xT} y={row2 + 14 + S2 + 14} fontSize={9.5} fill={C.muted}>{narrow ? "full rank" : "full fine-tune, rank 24"}</text>

          <text x={xR - 14} y={row2 + 14 + S2 / 2 + 4} fontSize={13} fill={C.ink2} textAnchor="middle">−</text>
          <text x={xR} y={row2 + 6} fontSize={10.5} fill={C.ink} fontWeight={700}>still missing</text>
          <Heat M={residual} x={xR} y={row2 + 14} cell={c2} scale={SCALE.D} tipOn={tipOn} name="missing" />
          <text x={xR} y={row2 + 14 + S2 + 14} fontSize={9.5} fill={C.muted}>target − ΔW</text>

          <text x={xC} y={row2 + 6} fontSize={10.5} fill={C.ink} fontWeight={700}>{narrow ? "error by rank" : "error left, by rank"}</text>
          {[0, 0.5, 1].map((g) => (
            <g key={g}>
              <line x1={xC + 22} x2={xC + wC} y1={row2 + 14 + chartH * (1 - g)} y2={row2 + 14 + chartH * (1 - g)} stroke={C.line2} />
              <text x={xC + 18} y={row2 + 14 + chartH * (1 - g) + 3} fontSize={9} fill={C.muted} textAnchor="end">{g * 100}%</text>
            </g>
          ))}
          {errs.map((ev, k) => {
            const bx = xC + 24 + k * ((wC - 24) / RMAX);
            const w = (wC - 24) / RMAX - 4;
            const h = Math.max(2, ev * chartH);
            const on = k + 1 === rank;
            return (
              <g key={k} {...tipOn(`rank ${k + 1}: ${Math.round(ev * 100)}% error left · ${2 * N * (k + 1)} params`)} style={{ cursor: "pointer" }} onClick={() => setRank(k + 1)}>
                <rect x={bx} y={row2 + 14} width={w + 4} height={chartH} fill="transparent" />
                <rect x={bx} y={row2 + 14 + chartH - h} width={w} height={h} rx={Math.min(3, w / 2)} fill={on ? C.violet : C.line} />
                <text x={bx + w / 2} y={row2 + 14 + chartH + 12} fontSize={9} fill={on ? C.ink : C.muted} textAnchor="middle" fontWeight={on ? 700 : 400}>{k + 1}</text>
                {on && <text x={bx + w / 2} y={row2 + 14 + chartH - h - 4} fontSize={9.5} fill={C.ink} textAnchor="middle" fontWeight={700}>{Math.round(ev * 100)}%</text>}
              </g>
            );
          })}
          <text x={xC + wC} y={row2 + 14 + chartH + 26} fontSize={9.5} fill={C.muted} textAnchor="end">rank r →</text>
        </svg>
        {tipNode}
      </div></div>

      {controls}
      <div className="row" style={{ justifyContent: "space-between" }}>{legend}</div>
      <Caption>
        Each row of ΔW is a mix of just r patterns, so low ranks look striped. The bars are the best possible rank-r fit (what LoRA can at most reach); error = size of “still missing” ÷ size of target.
      </Caption>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Phone layout: laid out in real pixels at the measured width (no viewBox
// scaling), split in three so the rank slider sits right under ΔW and the
// error-by-rank bars double as big rank buttons.
// ---------------------------------------------------------------------------
/** Heatmap cell size for the stacked layouts: fills the width, capped at 7px on phones and 11px wider. */
const matrixCell = (w) => Math.min(w < 470 ? 7 : 11, (w - 44) / (2 * N + RMAX));

function NarrowTop({ w, rank, B, A, D, train, err, tipOn }) {
  const c = matrixCell(w), S = N * c;
  const gap = 24, total = S + gap + RMAX * c + 8 + S;
  const xW = Math.max(0, (w - total) / 2), xB = xW + S + gap, xD = xB + RMAX * c + 8;
  const top = Math.max(62, 30 + RMAX * c); // the title sits left of A's tallest extent
  const H = top + S + 38;
  return (
    <svg width="100%" viewBox={`0 0 ${w} ${H}`} style={{ display: "block", maxWidth: w }} role="img"
      aria-label={`Frozen W plus LoRA update B times A at rank ${rank}; it captures ${Math.round((1 - err * err) * 100)}% of the target update's energy.`}>
      <text x={xW} y={18} fontSize={17} fill={C.ink} className="serif" fontWeight={700}>
        W<tspan fill={C.muted} fontWeight={400}> + </tspan><tspan fill={C.violet}>(α/r)·B·A</tspan>
      </text>
      <text x={xW} y={36} fontSize={11.5} fill={C.muted}>what the layer uses</text>
      <text x={xW} y={top - 8} fontSize={12} fill={C.ink} fontWeight={700}>W (frozen)</text>
      <Heat M={model.W} x={xW} y={top} cell={c} scale={SCALE.W} mono tipOn={tipOn} name="W" />
      <text x={xW} y={top + S + 17} fontSize={12} fill={C.muted}>576 weights</text>
      <text x={xW + S + gap / 2} y={top + S / 2 + 7} fontSize={22} fill={C.ink2} textAnchor="middle">+</text>

      <Heat M={B.map((row) => row.slice(0, rank))} x={xB + (RMAX - rank) * c} y={top} cell={c} scale={SCALE.B} tipOn={tipOn} name="B" />
      <text x={xB + RMAX * c - 1} y={top + S + 17} fontSize={12.5} fill={C.violet} fontWeight={700} textAnchor="end">B</text>
      <text x={xB + RMAX * c - 1} y={top + S + 32} fontSize={11.5} fill={C.muted} textAnchor="end">24×{rank}</text>
      <Heat M={A.slice(0, rank)} x={xD} y={top - 6 - rank * c} cell={c} scale={SCALE.A} tipOn={tipOn} name="A" />
      <text x={xD - 6} y={top - 6 - (rank * c) / 2 + 4} fontSize={12.5} fill={C.violet} fontWeight={700} textAnchor="end">A</text>
      <text x={xD + S} y={top - 11 - rank * c} fontSize={11.5} fill={C.muted} textAnchor="end">{rank}×24</text>

      <Heat M={D} x={xD} y={top} cell={c} scale={SCALE.D} tipOn={tipOn} name="ΔW" ref2={model.T} />
      <text x={xD} y={top + S + 17} fontSize={12} fill={C.ink} fontWeight={700}>ΔW = B·A</text>
      <text x={xD} y={top + S + 32} fontSize={11.5} fill={C.muted}>{2 * N * rank} trained</text>
      {train < 1 && (<g>
        <rect x={xD + S / 2 - Math.min(62, S / 2 - 2)} y={top + S / 2 - 12} width={Math.min(124, S - 4)} height={24} rx={12} fill={C.surface} stroke={C.violet} />
        <text x={xD + S / 2} y={top + S / 2 + 4} textAnchor="middle" fontSize={11.5} fill={C.ink} fontWeight={700}>
          {train === 0 ? "ΔW = 0" : `training ${Math.floor(train * 100)}%`}
        </text></g>
      )}
    </svg>
  );
}

function NarrowErrors({ w, rank, setRank, tipOn, chartH }) {
  const left = 36, ch = chartH ?? 64, top = 24, H = top + ch + 22;
  const slot = (w - left) / RMAX, bw = Math.min(w < 470 ? 26 : 32, slot - 8);
  return (
    <svg width="100%" viewBox={`0 0 ${w} ${H}`} style={{ display: "block", maxWidth: w }} role="group" aria-label="Error left at each rank; tap a bar to choose that rank">
      <text x={0} y={12} fontSize={12} fill={C.ink} fontWeight={700}>error left, by rank</text>
      <text x={w} y={12} fontSize={11.5} fill={C.muted} textAnchor="end">{w < 470 && !chartH ? "tap a bar" : "pick a bar"}</text>
      {[0, 0.5, 1].map((g) => (
        <g key={g}>
          <line x1={left - 2} x2={w} y1={top + ch * (1 - g)} y2={top + ch * (1 - g)} stroke={C.line2} />
          <text x={left - 6} y={top + ch * (1 - g) + 4} fontSize={11} fill={C.muted} textAnchor="end">{g * 100}%</text>
        </g>
      ))}
      {errs.map((ev, k) => {
        const x = left + k * slot, bx = x + (slot - bw) / 2;
        const h = Math.max(2, ev * ch);
        const on = k + 1 === rank;
        return (
          <g key={k} {...tipOn(`rank ${k + 1}: ${Math.round(ev * 100)}% error left · ${2 * N * (k + 1)} params`)} style={{ cursor: "pointer" }}
            onClick={() => setRank(k + 1)} role="button" aria-label={`rank ${k + 1}`} aria-pressed={on}>
            <rect x={x} y={0} width={slot} height={H} fill="transparent" />
            <rect x={bx} y={top + ch - h} width={bw} height={h} rx={3} fill={on ? C.violet : C.line} />
            <text x={x + slot / 2} y={top + ch + 16} fontSize={12} fill={on ? C.ink : C.muted} textAnchor="middle" fontWeight={on ? 700 : 400}>{k + 1}</text>
            {on && <text x={x + slot / 2} y={top + ch - h - 5} fontSize={11.5} fill={C.ink} textAnchor="middle" fontWeight={700}>{Math.round(ev * 100)}%</text>}
          </g>
        );
      })}
    </svg>
  );
}

function NarrowPair({ w, residual, tipOn, size }) {
  const gap = 28, S2 = size ?? Math.min(170, (w - gap) / 2, N * matrixCell(w)), c2 = S2 / N; // never bigger than W
  const x1 = Math.max(0, (w - 2 * S2 - gap) / 2), x2 = x1 + S2 + gap;
  const top = 20, H = top + S2 + 22;
  return (
    <svg width="100%" viewBox={`0 0 ${w} ${H}`} style={{ display: "block", maxWidth: w }} role="img" aria-label="The full target update, and what the rank-r update still misses">
      <text x={x1} y={13} fontSize={12} fill={C.ink} fontWeight={700}>target update</text>
      <Heat M={model.T} x={x1} y={top} cell={c2} scale={SCALE.D} tipOn={tipOn} name="target" />
      <text x={x1} y={top + S2 + 17} fontSize={11.5} fill={C.muted}>full rank</text>
      <text x={x1 + S2 + gap / 2} y={top + S2 / 2 + 6} fontSize={18} fill={C.ink2} textAnchor="middle">−</text>
      <text x={x2} y={13} fontSize={12} fill={C.ink} fontWeight={700}>still missing</text>
      <Heat M={residual} x={x2} y={top} cell={c2} scale={SCALE.D} tipOn={tipOn} name="missing" />
      <text x={x2} y={top + S2 + 17} fontSize={11.5} fill={C.muted}>target − ΔW</text>
    </svg>
  );
}

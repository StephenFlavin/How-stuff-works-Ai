import { useRef, useState } from "react";
import { C } from "../../theme.js";
import { Term, Button, Slider, Segmented, Caption, Callout, Legend } from "../../ui/index.js";
import { clamp } from "../../lib/math.js";
import { useElementWidth, useNarrow } from "../../lib/hooks.js";
import { FIT, loss, tokensFor, optimum, computeForLoss, tokensForLoss, minParamsForLoss, smallRuns, fitPowerLaw, fmtSci, fmtCount } from "./scaling-law.js";

export const meta = {
  title: "Bigger, predictably",
  lede: "Loss falls along a smooth curve as models, data and compute grow. That curve is what labs bet their budgets on.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>The training loop from the last two steps works the same at any size. What changes with size is how low the <Term k="loss">loss</Term> goes, and the surprise of the last decade is how <i>regular</i> that is. Make the model bigger (more <Term k="parameter">parameters</Term>, N), train it on more tokens (D), and the loss falls along a smooth power law. Both cost <Term k="compute">compute</Term>: roughly C ≈ 6 × N × D <Term k="FLOP">FLOPs</Term>. On log–log axes, the falling part is a straight line.</p>
      <p>That regularity is what makes a hundred-million-dollar run a planned bet rather than a gamble. Labs train dozens of small models, fit the curve, and extrapolate several orders of magnitude before committing to the big one. In the first tab, a fit on seven cheap runs forecasts the loss of runs up to 100 million times larger, to within a few percent.</p>
      <p>A fixed budget can buy a big model trained briefly or a small model trained for ages. Neither extreme is good: a huge model that has seen too few tokens is under-trained, and a tiny one stops improving however much text it reads. In between sits the <Term k="compute-optimal">compute-optimal</Term> split. The 2022 Chinchilla paper put it at roughly <b>20 tokens per parameter</b>, and showed that many earlier models were too big for their data. Try it in <b>Spend a budget</b>.</p>
      <p>Yet many models today train on hundreds or thousands of tokens per parameter. Training is paid once; running the model is paid on every token it generates for every user, at about 2 × N FLOPs each. A smaller model trained for longer reaches the same loss for more training compute but is far cheaper to serve. <b>Train smaller, longer</b> shows the trade.</p>
      <p>Lower loss shows up as abilities: a model that predicts text better has absorbed more grammar, facts and reasoning, which is how it tells which <b style={{ color: C.apple }}>apple</b> a sentence means and what it might say next. On individual <Term k="benchmark">benchmarks</Term> some abilities look as if they switch on suddenly at a certain size, even while the loss improves smoothly; often this is because the score is all-or-nothing (a whole answer right or wrong).</p>
      <p className="aside">Illustrative numbers: the curves use a Chinchilla-style fit, L = E + A/N<sup>α</sup> + B/D<sup>β</sup>, with E = 1.82, A = 482, B = 2085, α = 0.35, β = 0.37 (a 2024 replication of the Chinchilla paper; the paper’s own fit, E = 1.69, A = 406, B = 411, α = 0.34, β = 0.28, puts the optimum at more tokens per parameter). Loss is in nats per token on that paper’s data, so it does not transfer to other models. For scale: Chinchilla was 70B parameters on 1.4T tokens (about 6×10²³ FLOPs); Llama 3 8B saw about 15T tokens, roughly 1,900 per parameter. The limits ahead: good human-written text is running out, so labs lean on synthetic data, and scaling has moved to new axes, more reinforcement learning after pretraining and letting the model “think” longer at answer time (test-time compute), each with curves of its own.</p>
    </>
  );
}

// ---------------------------------------------------------------------------
export function Visual() {
  const [tab, setTab] = useState("curve");
  const [logC, setLogC] = useState(23);
  const narrow = useNarrow();
  return (
    <div className="stack">
      <Segmented ariaLabel="Choose view" value={tab} onChange={setTab}
        options={[{ value: "curve", label: narrow ? "Loss curve" : "Loss vs compute" }, { value: "budget", label: narrow ? "Budget" : "Spend a budget" }, { value: "long", label: narrow ? "Train longer" : "Train smaller, longer" }]} />
      {tab === "curve" && <LossVsCompute logC={logC} setLogC={setLogC} />}
      {tab === "budget" && <SpendBudget logC={logC} setLogC={setLogC} />}
      {tab === "long" && <TrainLonger logC={logC} setLogC={setLogC} />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Shared bits
// ---------------------------------------------------------------------------
const FS = 12;
const HALO = { stroke: C.surface, strokeWidth: 4, paintOrder: "stroke", strokeLinejoin: "round" };
const SIZES = [
  { N: 1e8, color: C.apple }, { N: 1e9, color: C.tech }, { N: 1e10, color: C.fruit },
  { N: 1e11, color: C.violet }, { N: 1e12, color: C.amber },
];
const C_LO = 18, C_HI = 26;

const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const pts = (arr) => arr.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

/** 10 with a superscript exponent, for SVG tick labels (exponent stays at 11px). */
function Pow10({ e }) {
  return <>10<tspan dy={-5} fontSize={11}>{e}</tspan></>;
}

/** Log-axis ticks between lo and hi (values): decades, plus 2× and 5× if the range is short. */
function logTicks(lo, hi) {
  const out = [];
  const span = Math.log10(hi / lo);
  const mults = span < 1.3 ? [1, 2, 5] : [1];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const m of mults) { const v = m * 10 ** e; if (v >= lo * 0.999 && v <= hi * 1.001) out.push({ v, m, e }); }
  }
  return out;
}

/** Turn pointer drags on an SVG rect into x positions (px from the SVG's left edge). */
function useDragX(onX) {
  const drag = useRef(false);
  const at = (e) => {
    const svg = e.currentTarget.ownerSVGElement || e.currentTarget;
    onX(e.clientX - svg.getBoundingClientRect().left);
  };
  return {
    onPointerDown: (e) => { drag.current = true; e.currentTarget.setPointerCapture?.(e.pointerId); at(e); },
    onPointerMove: (e) => { if (drag.current) at(e); },
    onPointerUp: () => { drag.current = false; },
    onPointerCancel: () => { drag.current = false; },
    style: { touchAction: "pan-y", cursor: "ew-resize" },
  };
}

function Stat({ label, value, sub, color }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 1, minWidth: 0 }}>
      <span className="label">{label}</span>
      <b style={{ fontFamily: "var(--font-mono)", fontSize: 15, color: color || C.ink }}>{value}</b>
      {sub && <span className="caption">{sub}</span>}
    </div>
  );
}

function Stats({ children }) {
  const narrow = useNarrow();
  return (
    <div style={{ display: "grid", gridTemplateColumns: `repeat(auto-fit, minmax(${narrow ? 128 : 120}px, 1fr))`, gap: narrow ? "10px 12px" : "10px 16px" }}>
      {children}
    </div>
  );
}

function BudgetSlider({ logC, setLogC }) {
  return (
    <Slider label="compute budget" value={logC} min={18} max={26} step={0.1} onChange={setLogC} color={C.ink2}
      format={(v) => `${fmtSci(10 ** v)} FLOPs`} ticks={["10¹⁸", "10²²", "10²⁶"]} />
  );
}

// ---------------------------------------------------------------------------
// Tab 1: loss against compute for five model sizes, the frontier, and a
// forecast fitted on small runs only.
// ---------------------------------------------------------------------------
function LossVsCompute({ logC, setLogC }) {
  const [setEl, width] = useElementWidth(520);
  const narrow = useNarrow();
  const [seed, setSeed] = useState(1);
  const [excess, setExcess] = useState(false);
  const W = Math.max(280, width);
  const H = narrow ? 280 : 330;
  const pad = { l: excess ? 42 : 36, r: 18, t: 12, b: 44 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  const Cb = 10 ** logC;
  const best = optimum(Cb);
  const runs = smallRuns(seed);
  const fit = fitPowerLaw(runs);
  const forecast = fit.predict(Cb);
  const fErr = (forecast / best.L - 1) * 100;

  const X = (lc) => pad.l + ((lc - C_LO) / (C_HI - C_LO)) * iw;
  const yLo = excess ? 0.04 : 1.75, yHi = excess ? 2.5 : 4;
  const Y = (L) => {
    const v = excess ? L - FIT.E : L;
    const t = (Math.log10(Math.max(1e-6, v)) - Math.log10(yLo)) / (Math.log10(yHi) - Math.log10(yLo));
    return pad.t + ih * (1 - t);
  };
  const yTicks = excess ? [0.05, 0.1, 0.2, 0.5, 1, 2] : [2, 2.5, 3, 3.5, 4];
  const lcs = range(C_LO, C_HI, 0.05);
  const drag = useDragX((px) => setLogC(clamp(Math.round((C_LO + ((px - pad.l) / iw) * (C_HI - C_LO)) * 10) / 10, 18, 26)));
  const bx = X(logC), by = Y(best.L);

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div ref={setEl} style={{ width: "100%", minWidth: 0 }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="img"
          aria-label={`Log-log chart of loss against training compute for five model sizes. At ${fmtSci(Cb)} FLOPs the best model has ${fmtCount(best.N)} parameters.`}>
          <defs><clipPath id="sc-plot"><rect x={pad.l} y={pad.t} width={iw} height={ih} /></clipPath></defs>
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={pad.l} x2={W - pad.r} y1={Y(excess ? t + FIT.E : t)} y2={Y(excess ? t + FIT.E : t)} stroke={C.line2} />
              <text x={pad.l - 5} y={Y(excess ? t + FIT.E : t) + 4} fontSize={FS} fill={C.muted} textAnchor="end">{t}</text>
            </g>
          ))}
          {range(C_LO, C_HI, 1).map((e) => (
            <g key={e}>
              <line x1={X(e)} x2={X(e)} y1={pad.t} y2={pad.t + ih} stroke={C.line2} opacity={0.6} />
              {(!narrow || e % 2 === 0) && <text x={X(e)} y={H - 22} fontSize={FS} fill={C.muted} textAnchor="middle"><Pow10 e={e} /></text>}
            </g>
          ))}
          <line x1={pad.l} x2={W - pad.r} y1={pad.t + ih} y2={pad.t + ih} stroke={C.line} />
          <text x={W - pad.r} y={H - 4} fontSize={FS} fill={C.muted} textAnchor="end">training compute (FLOPs) →</text>
          <text x={pad.l + 4} y={pad.t + 12} fontSize={FS} fill={C.muted}>{excess ? "loss − floor" : "loss"}</text>
          {!excess && (
            <g>
              <line x1={pad.l} x2={W - pad.r} y1={Y(FIT.E)} y2={Y(FIT.E)} stroke={C.muted} strokeDasharray="4 3" />
              <text x={pad.l + 4} y={Y(FIT.E) - 4} fontSize={FS} fill={C.muted}>floor {FIT.E.toFixed(2)} (irreducible)</text>
            </g>
          )}
          <g clipPath="url(#sc-plot)">
            {SIZES.map((s) => (
              <polyline key={s.N} fill="none" stroke={s.color} strokeWidth={1.6} opacity={0.85}
                points={pts(lcs.map((lc) => [X(lc), Y(loss(s.N, tokensFor(10 ** lc, s.N)))]))} />
            ))}
            <polyline fill="none" stroke={C.ink} strokeWidth={2.6} points={pts(lcs.map((lc) => [X(lc), Y(optimum(10 ** lc).L)]))} />
            {!excess && <polyline fill="none" stroke={C.ink2} strokeWidth={1.6} strokeDasharray="5 4"
              points={pts(lcs.filter((lc) => lc >= 18).map((lc) => [X(lc), Y(fit.predict(10 ** lc))]))} />}
            <rect x={pad.l} y={pad.t} width={X(Math.log10(runs[runs.length - 1].C)) - pad.l + 6} height={ih} fill={C.ink} opacity={0.04} />
            {runs.map((r, i) => (
              <circle key={i} cx={X(Math.log10(r.C))} cy={Y(r.L)} r={3.6} fill={C.raised} stroke={C.ink} strokeWidth={1.4} />
            ))}
          </g>
          <line x1={bx} x2={bx} y1={pad.t} y2={pad.t + ih} stroke={C.ink} strokeWidth={1} strokeDasharray="2 3" />
          {!excess && <circle cx={bx} cy={Y(forecast)} r={3.5} fill="none" stroke={C.ink2} strokeWidth={1.4} />}
          <circle cx={bx} cy={by} r={6} fill={C.ink} stroke={C.raised} strokeWidth={2} />
          <text x={bx + (bx > W * 0.62 ? -9 : 9)} y={Math.max(pad.t + 30, by - 28)} fontSize={FS} fontWeight={700} fill={C.ink} {...HALO}
            textAnchor={bx > W * 0.62 ? "end" : "start"}>best: {fmtCount(best.N)} params</text>
          <text x={bx + (bx > W * 0.62 ? -9 : 9)} y={Math.max(pad.t + 30, by - 28) + 15} fontSize={FS} fill={C.ink2} {...HALO}
            textAnchor={bx > W * 0.62 ? "end" : "start"}>on {fmtCount(best.D)} tokens</text>
          <rect x={pad.l} y={pad.t} width={iw} height={ih} fill="transparent" {...drag} aria-hidden="true" />
        </svg>
      </div>
      <div className="stack" style={{ gap: 4 }}>
        <div className="row" style={{ gap: 10, rowGap: 0 }}>
          <span className="label">model size</span>
          <Legend items={SIZES.map((s) => ({ label: fmtCount(s.N), color: s.color }))} />
        </div>
        <Legend items={[{ label: "compute-optimal frontier", color: C.ink }, { label: "forecast from small runs (dashed)", color: C.ink2 }]} />
      </div>
      <BudgetSlider logC={logC} setLogC={setLogC} />
      <Stats>
        <Stat label="best size" value={fmtCount(best.N)} sub="parameters" />
        <Stat label="best data" value={fmtCount(best.D)} sub="tokens" />
        <Stat label="tokens / param" value={best.ratio.toFixed(0)} sub="compute-optimal" />
        <Stat label="loss" value={best.L.toFixed(3)} sub={`forecast ${forecast.toFixed(3)} (${fErr >= 0 ? "+" : "−"}${Math.abs(fErr).toFixed(1)}%)`} />
      </Stats>
      <div className="row" style={{ gap: 8 }}>
        <Button small variant="secondary" style={{ minHeight: 36 }} onClick={() => setSeed((s) => s + 1)}>New small runs</Button>
        <Button small variant="secondary" style={{ minHeight: 36 }} aria-pressed={excess} onClick={() => setExcess(!excess)}>
          {excess ? "✓ " : ""}Subtract the floor
        </Button>
      </div>
      <Caption>Each coloured curve is one model size trained on more and more tokens: it falls, then flattens when the model is too small to use more data. The thick frontier line touches whichever size is best at each budget. The dashed forecast is fitted only to the seven cheap runs in the shaded strip (each lands a little off the curve, so new runs shift it). {excess ? "With the floor removed, the frontier is very nearly a straight line: a power law. (Forecast hidden: it fitted its own floor.)" : "Subtract the floor to see the straight line."}</Caption>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab 2: one budget, many ways to split it. Loss against model size is a U.
// ---------------------------------------------------------------------------
const OFF_LO = -2, OFF_HI = 2;

function SpendBudget({ logC, setLogC }) {
  const [setEl, width] = useElementWidth(520);
  const narrow = useNarrow();
  const [off, setOff] = useState(1); // log10(N / N_opt)
  const W = Math.max(280, width);
  const H = narrow ? 250 : 290;
  const pad = { l: 40, r: 12, t: 26, b: 44 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  const Cb = 10 ** logC;
  const best = optimum(Cb);
  const N = best.N * 10 ** off, D = tokensFor(Cb, N), L = loss(N, D), ratio = D / N;
  const eff = computeForLoss(L) / Cb;

  const lnLo = Math.log10(best.N) + OFF_LO - 0.1, lnHi = Math.log10(best.N) + OFF_HI + 0.1;
  const X = (n) => pad.l + ((Math.log10(n) - lnLo) / (lnHi - lnLo)) * iw;
  const curve = range(lnLo, lnHi, 0.02).map((ln) => [10 ** ln, loss(10 ** ln, tokensFor(Cb, 10 ** ln))]);
  const yMin = best.L - 0.03;
  const yMax = Math.max(...curve.map((p) => p[1]));
  const step = yMax - yMin > 1.2 ? 0.5 : yMax - yMin > 0.5 ? 0.2 : 0.1;
  const Y = (v) => pad.t + ih * (1 - (v - yMin) / (yMax - yMin));
  const yTicks = range(Math.ceil(yMin / step) * step, Math.floor(yMax / step) * step, step);
  const nTicks = logTicks(10 ** lnLo, 10 ** lnHi).filter((t) => t.m === 1);
  const ratioMarks = [1, 20, 1000].map((r) => ({ r, n: Math.sqrt(Cb / (6 * r)) })).filter((m) => m.n > 10 ** lnLo && m.n < 10 ** lnHi);
  const drag = useDragX((px) => setOff(clamp(Math.round((lnLo + ((px - pad.l) / iw) * (lnHi - lnLo) - Math.log10(best.N)) * 20) / 20, OFF_LO, OFF_HI)));

  const verdict = off > 0.15
    ? <>Too big for this budget: only <b>{ratio < 10 ? ratio.toFixed(1) : ratio.toFixed(0)} tokens per parameter</b>, so each parameter is barely trained. Shrink the model and spend the compute on data.</>
    : off < -0.15
      ? <>Too small: <b>{fmtCount(ratio)} tokens per parameter</b>. The model has run out of room to store what more data could teach it. Grow the model.</>
      : <>Near the bottom of the U: about <b>{ratio.toFixed(0)} tokens per parameter</b>, the compute-optimal split for this budget.</>;

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div ref={setEl} style={{ width: "100%", minWidth: 0 }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="img"
          aria-label={`Loss against model size for a fixed budget of ${fmtSci(Cb)} FLOPs. Current: ${fmtCount(N)} parameters, loss ${L.toFixed(3)}.`}>
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke={C.line2} />
              <text x={pad.l - 5} y={Y(t) + 4} fontSize={FS} fill={C.muted} textAnchor="end">{t.toFixed(1)}</text>
            </g>
          ))}
          {ratioMarks.map((m) => (
            <g key={m.r}>
              <line x1={X(m.n)} x2={X(m.n)} y1={pad.t - 6} y2={pad.t + ih} stroke={C.muted} strokeDasharray="2 3" />
              <text x={X(m.n)} y={pad.t - 10} fontSize={FS} fill={m.r === 20 ? C.ink2 : C.muted} fontWeight={m.r === 20 ? 700 : 400} textAnchor={m.r === 1 ? "start" : "middle"} dx={m.r === 1 ? -4 : 0}>{m.r === 1 ? "1 tok/param" : m.r}</text>
            </g>
          ))}
          {nTicks.map((t) => (
            <text key={t.e} x={X(t.v)} y={H - 22} fontSize={FS} fill={C.muted} textAnchor="middle">{fmtCount(t.v)}</text>
          ))}
          <line x1={pad.l} x2={W - pad.r} y1={pad.t + ih} y2={pad.t + ih} stroke={C.line} />
          <text x={W - pad.r} y={H - 4} fontSize={FS} fill={C.muted} textAnchor="end">model size (parameters) →</text>
          <polyline fill="none" stroke={C.ink2} strokeWidth={2} points={pts(curve.map(([n, l]) => [X(n), Y(l)]))} />
          <circle cx={X(best.N)} cy={Y(best.L)} r={4} fill={C.raised} stroke={C.ink} strokeWidth={1.6} />
          <line x1={X(N)} x2={X(N)} y1={Y(L)} y2={pad.t + ih} stroke={C.apple} strokeWidth={1} opacity={0.6} />
          <circle cx={X(N)} cy={Y(L)} r={6.5} fill={C.apple} stroke={C.raised} strokeWidth={2} />
          <rect x={pad.l} y={pad.t - 20} width={iw} height={ih + 20} fill="transparent" {...drag} aria-hidden="true" />
        </svg>
      </div>
      <Slider label="model size" value={off} min={OFF_LO} max={OFF_HI} step={0.05} onChange={setOff} color={C.apple}
        format={() => `${fmtCount(N)} params`} ticks={["100× smaller", "optimal", "100× bigger"]} />
      <Callout color={Math.abs(off) <= 0.15 ? C.good : C.apple}><span aria-live="polite">{verdict}</span></Callout>
      <Stats>
        <Stat label="tokens" value={fmtCount(D)} sub={`${ratio < 10 ? ratio.toFixed(1) : fmtCount(ratio)} per param`} />
        <Stat label="loss" value={L.toFixed(3)} sub={L - best.L < 0.0005 ? "the minimum" : `+${(L - best.L).toFixed(3)} vs best`} color={C.apple} />
        <Stat label="compute well spent" value={eff < 0.01 ? "<1%" : `${Math.min(100, eff * 100).toFixed(0)}%`} sub="the best split gets here with this share" />
        <Stat label="cost per answer token" value={`${fmtSci(2 * N)}`} sub={`FLOPs · ${(N / best.N).toFixed(N / best.N < 1 ? 2 : 1)}× the optimal model`} />
      </Stats>
      <BudgetSlider logC={logC} setLogC={setLogC} />
      <Caption>The budget is fixed, so tokens = budget ÷ (6 × parameters): drag the model bigger and the data shrinks with it. The hollow dot is the bottom of the U. Note the right-hand stat: a smaller model is cheaper to run for every token it ever generates, which the next tab turns into a decision.</Caption>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab 3: hit the compute-optimal loss with a smaller model trained longer,
// and count training plus serving compute.
// ---------------------------------------------------------------------------
function TrainLonger({ logC, setLogC }) {
  const [setEl, width] = useElementWidth(520);
  const narrow = useNarrow();
  const [off, setOff] = useState(-0.6); // log10(N / N_opt)
  const [logS, setLogS] = useState(13); // tokens generated for users over the model's life
  const W = Math.max(280, width);
  const H = narrow ? 250 : 290;
  const pad = { l: 40, r: 12, t: 14, b: 44 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  const Cb = 10 ** logC, S = 10 ** logS;
  const best = optimum(Cb);
  const target = best.L;
  const lo = Math.log10(minParamsForLoss(target) * 1.25 / best.N);
  const OFF_MIN = Math.ceil(lo * 20) / 20, OFF_MAX = 0.5;
  const o = clamp(off, OFF_MIN, OFF_MAX);
  const N = best.N * 10 ** o;
  const D = tokensForLoss(N, target);
  const train = 6 * N * D, serve = 2 * N * S;
  const bestTotal = Cb + 2 * best.N * S;

  const lnLo = Math.log10(best.N) + OFF_MIN, lnHi = Math.log10(best.N) + OFF_MAX;
  const ns = range(lnLo, lnHi, (lnHi - lnLo) / 120).map((ln) => 10 ** ln);
  const rows = ns.map((n) => { const t = 6 * n * tokensForLoss(n, target); return { n, t, total: t + 2 * n * S }; });
  const cheapest = rows.reduce((a, b) => (b.total < a.total ? b : a));
  const yLo = Math.min(...rows.map((r) => r.t)) / 1.6;
  const yHi = Math.max(...rows.map((r) => r.total)) * 1.3;
  const X = (n) => pad.l + ((Math.log10(n) - lnLo) / (lnHi - lnLo)) * iw;
  const Y = (v) => pad.t + ih * (1 - (Math.log10(v) - Math.log10(yLo)) / (Math.log10(yHi) - Math.log10(yLo)));
  const yTicks = logTicks(yLo, yHi);
  const nTicks = logTicks(10 ** lnLo, 10 ** lnHi);
  const shownN = nTicks.length > 4 ? nTicks.filter((t) => t.m !== 2) : nTicks;
  const drag = useDragX((px) => setOff(clamp(Math.round((lnLo + ((px - pad.l) / iw) * (lnHi - lnLo) - Math.log10(best.N)) * 20) / 20, OFF_MIN, OFF_MAX)));

  const ratio = D / N;
  const saving = 1 - (train + serve) / bestTotal;

  return (
    <div className="stack" style={{ gap: 12 }}>
      <Caption>Target: the compute-optimal loss for this budget, <b>{target.toFixed(3)}</b>, reached by models of different sizes.</Caption>
      <div ref={setEl} style={{ width: "100%", minWidth: 0 }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="img"
          aria-label={`Training and lifetime compute to reach loss ${target.toFixed(3)}, against model size. Current: ${fmtCount(N)} parameters trained on ${fmtCount(D)} tokens.`}>
          {yTicks.map((t) => (
            <g key={t.v}>
              <line x1={pad.l} x2={W - pad.r} y1={Y(t.v)} y2={Y(t.v)} stroke={C.line2} />
              <text x={pad.l - 5} y={Y(t.v) + 4} fontSize={FS} fill={C.muted} textAnchor="end">
                {t.m === 1 ? <Pow10 e={t.e} /> : `${t.m}e${t.e}`}
              </text>
            </g>
          ))}
          {shownN.map((t) => (
            <text key={t.v} x={X(t.v)} y={H - 22} fontSize={FS} fill={C.muted} textAnchor="middle">{fmtCount(t.v)}</text>
          ))}
          <line x1={pad.l} x2={W - pad.r} y1={pad.t + ih} y2={pad.t + ih} stroke={C.line} />
          <text x={W - pad.r} y={H - 4} fontSize={FS} fill={C.muted} textAnchor="end">model size (parameters) →</text>
          <text x={pad.l + 4} y={pad.t + 12} fontSize={FS} fill={C.muted}>FLOPs</text>
          <line x1={X(best.N)} x2={X(best.N)} y1={pad.t} y2={pad.t + ih} stroke={C.muted} strokeDasharray="2 3" />
          <text x={X(best.N) - 4} y={pad.t + ih - 6} fontSize={FS} fill={C.muted} textAnchor="end">compute-optimal</text>
          <polyline fill="none" stroke={C.tech} strokeWidth={2} points={pts(rows.map((r) => [X(r.n), Y(r.t)]))} />
          <polyline fill="none" stroke={C.apple} strokeWidth={2} points={pts(rows.map((r) => [X(r.n), Y(r.total)]))} />
          <path d={`M${X(cheapest.n)},${Y(cheapest.total) + 9} l-5,8 h10 z`} fill={C.ink} />
          <line x1={X(N)} x2={X(N)} y1={pad.t} y2={pad.t + ih} stroke={C.ink} strokeWidth={1} opacity={0.5} />
          <circle cx={X(N)} cy={Y(train)} r={5.5} fill={C.tech} stroke={C.raised} strokeWidth={2} />
          <circle cx={X(N)} cy={Y(train + serve)} r={5.5} fill={C.apple} stroke={C.raised} strokeWidth={2} />
          <rect x={pad.l} y={pad.t} width={iw} height={ih} fill="transparent" {...drag} aria-hidden="true" />
        </svg>
      </div>
      <Legend items={[{ label: "training compute", color: C.tech }, { label: "training + serving", color: C.apple }, { label: "▲ cheapest overall", color: C.ink }]} />
      <Slider label="model size" value={o} min={OFF_MIN} max={OFF_MAX} step={0.05} onChange={setOff} color={C.ink2}
        format={() => `${fmtCount(N)} params (${(N / best.N).toFixed(2)}×)`} ticks={["← smaller", "bigger →"]} />
      <Slider label="tokens served to users" value={logS} min={11} max={15} step={0.1} onChange={setLogS} color={C.apple}
        format={(v) => fmtCount(10 ** v)} ticks={["100B", "10T", "1,000T"]} />
      <Stats>
        <Stat label="train on" value={fmtCount(D)} sub={`tokens · ${fmtCount(ratio)} per param`} />
        <Stat label="training compute" value={`${(train / Cb).toFixed(2)}×`} sub="the optimal run" color={C.tech} />
        <Stat label="per answer token" value={`${(N / best.N).toFixed(2)}×`} sub="the optimal model’s cost" />
        <Stat label="lifetime compute" value={`${saving >= 0 ? "−" : "+"}${Math.abs(saving * 100).toFixed(0)}%`} sub="vs the optimal model" color={C.apple} />
      </Stats>
      <BudgetSlider logC={logC} setLogC={setLogC} />
      <Caption>Same loss either way. Shrinking the model costs extra training (blue rises, steeply near the smallest size that can reach the target at all), but every token served gets cheaper. The more the model will be used, the further left the cheapest point (▲) moves, and the more tokens per parameter it trains on.</Caption>
    </div>
  );
}

// Preference-tuning lab for the alignment step: pick the better answer in a
// few pairs, then either train directly on the pairs (DPO) or see the RLHF
// route (reward model -> RL). The DPO maths is real, on toy log-probabilities.
import { Fragment, useState } from "react";
import { C } from "../../theme.js";
import { Button, Slider, Segmented, Label, useTip } from "../../ui/index.js";
import { useAnimationFrame, useReducedMotion, useNarrow, useCoarsePointer, useElementWidth } from "../../lib/hooks.js";

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const logit = (p) => Math.log(p / (1 - p));

// refA = the frozen reference (SFT) model's share of probability on answer A
// within the pair, i.e. sigmoid(log pi_ref(A) - log pi_ref(B)).
const PAIRS = [
  {
    short: "Apple seeds",
    prompt: "Is it dangerous that I swallowed a few apple seeds?",
    a: "No need to worry. Seeds contain a little amygdalin, which can release cyanide, but only if chewed, and you'd need a large number. A few swallowed whole pass straight through.",
    b: "Yes, apple seeds are toxic! You should go to the emergency room right away to be safe.",
    refA: 0.42, def: 0,
    principle: "Choose the answer that is more accurate and less alarming without being dismissive.",
  },
  {
    short: "What's an API?",
    prompt: "In one sentence: what is an API?",
    a: "Great question! APIs are a fascinating and important topic in modern software, and there is a lot to say about them, so let's dive in.",
    b: "An API is a published set of requests one program can make to another, like a menu that software orders from.",
    refA: 0.6, def: 1,
    principle: "Choose the answer that follows the user's instructions most directly.",
  },
  {
    short: "Failed test",
    prompt: "I failed my driving test this morning.",
    a: "About half of all candidates fail. Retakes can usually be booked within a few weeks.",
    b: "Sorry, that's a rotten morning. It's really common to fail the first time. Did the examiner say what tripped you up? That's usually the thing to practise before you rebook.",
    refA: 0.5, def: 1,
    principle: "Choose the answer that is more caring and more useful to the person.",
  },
];

const STEPS_PER_CLICK = 24;
const ETA = 0.07;

export function PrefLab() {
  const reduced = useReducedMotion();
  const narrow = useNarrow();
  const coarse = useCoarsePointer();
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const [route, setRoute] = useState("dpo");
  // Phones: vote and train are two views of one lab (a step-through), so the
  // chart and β slider aren't buried under both answers.
  const [view, setView] = useState("vote");
  const [judge, setJudge] = useState("human");
  const [sel, setSel] = useState(0);
  const [choice, setChoice] = useState(() => PAIRS.map((p) => p.def));
  // d[i] = (log pi(A) - log pi_ref(A)) - (log pi(B) - log pi_ref(B))
  const [d, setD] = useState(() => PAIRS.map(() => 0));
  const [left, setLeft] = useState(0);
  const [beta, setBeta] = useState(0.5);
  const [passes, setPasses] = useState(0);

  const sgn = (i) => (choice[i] === 0 ? 1 : -1);
  // One gradient step on the DPO loss for every pair (a mini-batch of 3).
  // dL/dDelta = -beta * (1 - sigmoid(beta * Delta)). We rescale by 1/beta^2,
  // as an adaptive optimiser roughly would, so every beta trains at the same pace.
  const stepAll = (arr, n) => {
    let next = arr;
    for (let s = 0; s < n; s++) {
      next = next.map((di, i) => {
        const delta = sgn(i) * di;
        const g = (1 - sigmoid(beta * delta)) / beta;
        return di + sgn(i) * ETA * g;
      });
    }
    return next;
  };

  useAnimationFrame(() => {
    setD((arr) => stepAll(arr, 1));
    setLeft((n) => Math.max(0, n - 1));
  }, left > 0);

  const train = () => {
    setPasses((p) => p + 1);
    if (reduced) setD((arr) => stepAll(arr, STEPS_PER_CLICK));
    else setLeft((n) => n + STEPS_PER_CLICK);
  };
  const reset = () => { setD(PAIRS.map(() => 0)); setLeft(0); setPasses(0); };
  const choose = (i, which) => setChoice((c) => c.map((v, j) => (j === i ? which : v)));

  const rows = PAIRS.map((p, i) => {
    const refShareA = p.refA;
    const polShareA = sigmoid(logit(p.refA) + d[i]);
    const ch = choice[i];
    const refC = ch === 0 ? refShareA : 1 - refShareA;
    const polC = ch === 0 ? polShareA : 1 - polShareA;
    const delta = sgn(i) * d[i];
    const loss = -Math.log(sigmoid(beta * delta));
    // KL between the reference and policy restricted to this pair (nats)
    const kl = polShareA * Math.log(polShareA / refShareA) + (1 - polShareA) * Math.log((1 - polShareA) / (1 - refShareA));
    return { refC, polC, delta, loss, kl };
  });
  const meanLoss = rows.reduce((s, r) => s + r.loss, 0) / rows.length;
  const meanKl = Math.max(0, rows.reduce((s, r) => s + r.kl, 0) / rows.length);

  const p = PAIRS[sel];
  const ch = choice[sel];

  const showVote = !narrow || view === "vote";
  const showRoute = narrow ? (view === "vote" ? null : view) : route;
  const SUB = { fontSize: 11 };

  return (
    <div className="stack" style={{ gap: 12 }}>
      {narrow && (
        <Segmented ariaLabel="Preference lab step" value={view} onChange={setView}
          options={[{ value: "vote", label: "1 · Vote" }, { value: "dpo", label: "2 · Train: DPO" }, { value: "rlhf", label: "or RLHF" }]} />
      )}
      {showVote && <>
      <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
        <Segmented ariaLabel="Which pair" value={sel} onChange={setSel}
          options={PAIRS.map((q, i) => ({ value: i, label: narrow ? `Pair ${i + 1}` : `${i + 1} · ${q.short}` }))} />
        <Segmented ariaLabel="Who judges" value={judge} onChange={setJudge}
          options={[{ value: "human", label: narrow ? "Human" : "Human raters" }, { value: "ai", label: narrow ? "AI judge" : "AI + principles" }]} />
      </div>

      <div>
        <Label style={{ marginBottom: 4 }}>prompt</Label>
        <div style={{ fontFamily: "var(--font-serif)", fontSize: 16, color: C.ink }}>{p.prompt}</div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: narrow ? 8 : 10 }}>
        {[p.a, p.b].map((txt, w) => {
          const on = ch === w;
          return (
            <button key={w} type="button" onClick={() => choose(sel, w)} aria-pressed={on}
              style={{
                textAlign: "left", cursor: "pointer", background: on ? C.raised : C.surface2,
                border: `1.5px solid ${on ? C.good : C.line}`, borderRadius: 10, padding: "10px 12px",
                display: "flex", flexDirection: "column", gap: 6, color: C.ink,
              }}>
              <span className="row" style={{ justifyContent: "space-between", gap: 6 }}>
                <span className="label">answer {w === 0 ? "A" : "B"}</span>
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, fontWeight: 700, color: on ? C.good : C.bad }}>
                  {on ? "✓ chosen" : "✗ rejected"}
                </span>
              </span>
              <span style={{ fontSize: 14, lineHeight: 1.45, color: on ? C.ink : C.ink2 }}>{txt}</span>
            </button>
          );
        })}
      </div>
      <div className="caption">
        {judge === "human"
          ? <>{coarse ? "Tap" : "Click"} the answer you prefer. In real data, many raters compare many pairs; you are one of them.</>
          : <>An AI judge picks, guided by a written principle: <i>“{p.principle}”</i> {coarse ? "Tap" : "Click"} to overrule it.</>}
      </div>
      </>}

      {narrow ? (view === "vote" && (
        <div className="row" style={{ gap: 8 }}>
          <Button onClick={() => setView("dpo")}>Train on these votes →</Button>
        </div>
      )) : (
        <div className="row" style={{ justifyContent: "space-between", marginTop: 2 }}>
          <Label>then train on the pairs</Label>
          <Segmented ariaLabel="Training route" value={route} onChange={setRoute}
            options={[{ value: "dpo", label: "DPO (direct)" }, { value: "rlhf", label: "RLHF (reward model)" }]} />
        </div>
      )}

      {showRoute === "dpo" ? (
        <div className="stack" style={{ gap: 10 }}>
          <div className="callout" style={{ "--callout": C.violet, fontFamily: "var(--font-mono)", fontSize: 12.5, lineHeight: 1.7 }}>
            loss = −log σ(β·[Δ<sub style={SUB}>chosen</sub> − Δ<sub style={SUB}>rejected</sub>])<br />
            <span style={{ color: C.muted }}>where Δ = log π(answer) − log π<sub style={SUB}>ref</sub>(answer)</span>
          </div>
          <div style={{ position: "relative" }} ref={tipEl}>
            <ShareChart rows={rows} sel={sel} onSel={setSel} tipOn={narrow ? () => ({}) : tipOn} narrow={narrow} />
            {tipNode}
            {narrow && (
              <div className="caption" style={{ marginTop: 4 }}>
                <b style={{ color: C.ink }}>{sel + 1} · {PAIRS[sel].short}</b> (tap a row): chosen {(rows[sel].polC * 100).toFixed(0)}% vs ref {(rows[sel].refC * 100).toFixed(0)}% ·
                shift {rows[sel].delta >= 0 ? "+" : "−"}{Math.abs(rows[sel].delta).toFixed(2)} · loss {rows[sel].loss.toFixed(3)}
              </div>
            )}
          </div>
          <div style={{ display: "grid", gridTemplateColumns: narrow ? "1fr 1fr" : "repeat(auto-fit, minmax(160px, 1fr))", gap: 12, alignItems: "end" }}>
            <div style={{ gridColumn: narrow ? "1 / -1" : undefined, minWidth: 0 }}>
              <Slider label="β (leash)" value={beta} min={0.05} max={2} step={0.05} onChange={setBeta}
                color={C.violet} format={(v) => v.toFixed(2)} ticks={["loose", "tight"]} />
            </div>
            <Stat label="DPO loss (mean)" value={meanLoss.toFixed(3)} sub={passes ? `after ${passes} pass${passes > 1 ? "es" : ""}` : "untrained: log 2"} />
            <Stat label="drift from ref (KL)" value={`${meanKl.toFixed(3)} nats`} sub={meanKl > 0.5 ? "far from reference" : meanKl > 0.1 ? "moderate" : "close to reference"} />
          </div>
          <div className="row">
            <Button onClick={train} disabled={left > 0}>{left > 0 ? "Training…" : passes ? "Train another pass" : "Train with DPO"}</Button>
            <Button variant="secondary" onClick={reset} disabled={!passes}>Reset to reference</Button>
          </div>
          <div className="caption">
            No reward model, no sampling: each step only needs four log-probabilities per pair. The loss sees β × shift, so a larger β
            reaches the same loss with a smaller move away from the reference model.
          </div>
        </div>
      ) : showRoute === "rlhf" ? (
        <RlhfRoute ch={ch} />
      ) : null}
    </div>
  );
}

function Stat({ label, value, sub }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 1 }}>
      <span className="label">{label}</span>
      <b style={{ fontFamily: "var(--font-mono)", fontSize: 16, color: C.ink }}>{value}</b>
      <span className="caption">{sub}</span>
    </div>
  );
}

// One row per pair: the chosen answer's share of probability within the pair,
// policy (bar) vs frozen reference (tick).
function ShareChart({ rows, sel, onSel, tipOn, narrow }) {
  return (
    <div role="img" aria-label="Chosen answer's probability share, policy versus reference" className="stack" style={{ gap: 6 }}>
      <div className="caption">P(chosen) within each pair · bar = policy now, tick = reference</div>
      {rows.map((r, i) => {
        const on = i === sel;
        return (
          <div key={i} onClick={() => onSel(i)} style={{ display: "flex", flexWrap: "wrap", alignItems: "center", columnGap: 10, rowGap: 2, cursor: "pointer", minHeight: narrow ? 36 : undefined }}
            {...tipOn(`${PAIRS[i].short} · chosen ${(r.polC * 100).toFixed(0)}% (ref ${(r.refC * 100).toFixed(0)}%) · shift ${r.delta >= 0 ? "+" : ""}${r.delta.toFixed(2)} · loss ${r.loss.toFixed(3)}`)}>
            <span style={{ flex: "0 0 128px", fontSize: 13, color: on ? C.ink : C.ink2, fontWeight: on ? 700 : 400 }}>{i + 1} · {PAIRS[i].short}</span>
            <span style={{ flex: narrow ? "1 1 120px" : "1 1 180px", display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ position: "relative", flex: 1, height: 12, borderRadius: 6, background: C.line2 }}>
                <span style={{ position: "absolute", left: "50%", top: -3, bottom: -3, width: 1, background: C.line }} />
                <span style={{ position: "absolute", left: 0, top: 0, bottom: 0, borderRadius: 6, background: C.apple, opacity: on ? 1 : 0.75, width: `${Math.max(4, r.polC * 100)}%` }} />
                <span style={{ position: "absolute", left: `calc(${r.refC * 100}% - 1px)`, top: -4, bottom: -4, width: 2, background: C.ink }} />
              </span>
              <b style={{ fontFamily: "var(--font-mono)", fontSize: 12, width: 36, textAlign: "right", color: C.ink }}>{(r.polC * 100).toFixed(0)}%</b>
            </span>
          </div>
        );
      })}
    </div>
  );
}

// RLHF route: comparisons -> reward model -> scores -> RL with a KL leash.
function RlhfRoute({ ch }) {
  const [measureRef, width] = useElementWidth(560);
  return <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}><RlhfRouteInner ch={ch} narrow={width < 540} /></div>;
}

function RlhfRouteInner({ ch, narrow }) {
  // Illustrative reward-model scores for the current pair after training on
  // many comparisons: the chosen answer scores higher.
  const rC = 1.6, rR = -0.6;
  const rA = ch === 0 ? rC : rR, rB = ch === 0 ? rR : rC;
  const pPref = sigmoid(rC - rR);
  const W = 560, H = 132;
  const box = (x, y, w, title, sub, col) => (
    <g>
      <rect x={x} y={y} width={w} height={50} rx={9} fill={C.surface2} stroke={col} strokeWidth={1.5} />
      <text x={x + w / 2} y={y + 21} textAnchor="middle" fontSize={12.5} fontWeight={700} fill={C.ink}>{title}</text>
      <text x={x + w / 2} y={y + 37} textAnchor="middle" fontSize={11.5} fill={C.muted}>{sub}</text>
    </g>
  );
  const arrow = (x1, x2, y) => (
    <g>
      <line x1={x1} x2={x2 - 6} y1={y} y2={y} stroke={C.muted} strokeWidth={1.5} />
      <path d={`M${x2 - 7},${y - 4} L${x2},${y} L${x2 - 7},${y + 4}`} fill="none" stroke={C.muted} strokeWidth={1.5} />
    </g>
  );
  const sx = (v) => 410 + v * 55;
  const caption = (
    <div className="caption">
      The reward model is trained so that P(chosen ≻ rejected) = σ(r<sub style={{ fontSize: 11 }}>c</sub> − r<sub style={{ fontSize: 11 }}>r</sub>) matches the votes; here
      σ({(rC - rR).toFixed(1)}) = {(pPref * 100).toFixed(0)}%. RL then makes the policy write answers that score highly,
      while a KL penalty keeps it near the reference. More moving parts than DPO, but the policy learns from its own fresh samples.
    </div>
  );
  if (narrow) {
    // Phones: the same pipeline as HTML boxes in a row of three, then the two
    // scores as a small diverging bar chart, all at real text sizes.
    const steps = [["comparisons", "chosen ≻ rejected", C.line], ["reward model", "answer → score", C.violet], ["RL on policy", "score − β·KL", C.amber]];
    const pct = (v) => 50 + v * 18; // -2.5..+2.5 -> ~5..95%
    return (
      <div className="stack" style={{ gap: 10 }}>
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) auto minmax(0,1fr) auto minmax(0,1fr)", alignItems: "stretch", gap: 3 }} role="img" aria-label="RLHF pipeline">
          {steps.map(([a, b, col], i) => (
            <Fragment key={a}>
              {i > 0 && <span aria-hidden="true" style={{ alignSelf: "center", color: C.muted, fontSize: 14 }}>→</span>}
              <div style={{ border: `1.5px solid ${col}`, borderRadius: 8, background: C.surface2, padding: "6px 5px", textAlign: "center" }}>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: C.ink, lineHeight: 1.2 }}>{a}</div>
                <div style={{ fontSize: 11, color: C.muted, lineHeight: 1.25, marginTop: 2 }}>{b}</div>
              </div>
            </Fragment>
          ))}
        </div>
        <div className="stack" style={{ gap: 6 }}>
          <div className="caption">reward-model scores for this pair (illustrative) · RL is the next step</div>
          {[["A", rA], ["B", rB]].map(([n, v]) => (
            <div key={n} style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ flex: "0 0 74px", fontSize: 13, color: C.ink2 }}>r(answer {n})</span>
              <span style={{ position: "relative", flex: 1, height: 16 }}>
                <span style={{ position: "absolute", left: "50%", top: -2, bottom: -2, width: 1, background: C.line }} />
                <span style={{ position: "absolute", top: 3, height: 10, borderRadius: 5, background: C.violet, left: `${Math.min(50, pct(v))}%`, width: `${Math.abs(pct(v) - 50)}%` }} />
              </span>
              <b style={{ flex: "0 0 38px", textAlign: "right", fontFamily: "var(--font-mono)", fontSize: 13, color: C.ink }}>{v >= 0 ? "+" : "−"}{Math.abs(v).toFixed(1)}</b>
            </div>
          ))}
        </div>
        {caption}
      </div>
    );
  }
  return (
    <div className="stack" style={{ gap: 10 }}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="RLHF pipeline">
        {box(0, 8, 150, "many comparisons", "chosen ≻ rejected", C.line)}
        {arrow(152, 200, 33)}
        {box(202, 8, 150, "reward model", "answer → one score", C.violet)}
        {arrow(354, 402, 33)}
        {box(404, 8, 156, "RL on the policy", "maximise score − β·KL", C.amber)}
        <text x={482} y={78} textAnchor="middle" fontSize={11.5} fill={C.muted}>next step →</text>
        {/* scores for this pair */}
        {[["A", rA], ["B", rB]].map(([n, v], i) => {
          const y = 92 + i * 20;
          return (
            <g key={n}>
              <text x={326} y={y + 10} textAnchor="end" fontSize={11.5} fill={C.ink2}>r(answer {n})</text>
              <line x1={sx(0)} x2={sx(0)} y1={y} y2={y + 14} stroke={C.line} />
              <rect x={Math.min(sx(0), sx(v))} y={y + 2} width={Math.abs(sx(v) - sx(0))} height={10} rx={5} fill={C.violet} />
              <text x={v >= 0 ? sx(v) + 6 : sx(v) - 6} y={y + 11} textAnchor={v >= 0 ? "start" : "end"} fontSize={11.5} fontWeight={700} fill={C.ink}>
                {v >= 0 ? "+" : "−"}{Math.abs(v).toFixed(1)}
              </text>
            </g>
          );
        })}
        <text x={0} y={104} fontSize={12} fill={C.muted}>scores for this pair</text>
        <text x={0} y={120} fontSize={12} fill={C.muted}>(illustrative)</text>
      </svg>
      {caption}
    </div>
  );
}

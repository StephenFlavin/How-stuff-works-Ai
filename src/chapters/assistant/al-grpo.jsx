// GRPO-style RL with verifiable rewards on a toy policy: a softmax over five
// solution strategies. Sample a group, check each answer, compute advantages
// (reward - group mean) / std, and take a policy-gradient step.
import { useRef, useState } from "react";
import { C } from "../../theme.js";
import { Button, Label, Legend, useTip } from "../../ui/index.js";
import { softmax, rng, weightedPick } from "../../lib/math.js";
import { useAnimationFrame, useReducedMotion, useNarrow, useCoarsePointer, useElementWidth } from "../../lib/hooks.js";

const QUESTION = "3 apples cost £1.20. How much do 10 apples cost?";
export const STRATS = [
  { name: "unit price", text: "1.20 ÷ 3 = 0.40 each. 10 × 0.40 = 4.00", ans: "£4.00", ok: true, len: 38 },
  { name: "build up from 9", text: "9 apples = 3 × 1.20 = 3.60. One more is 0.40. 3.60 + 0.40 = 4.00", ans: "£4.00", ok: true, len: 54 },
  { name: "round 10 ÷ 3", text: "10 ÷ 3 ≈ 3 bags. 3 × 1.20 = 3.60", ans: "£3.60", ok: false, len: 24 },
  { name: "skip the ÷ 3", text: "10 × 1.20 = 12.00", ans: "£12.00", ok: false, len: 12 },
  { name: "decimal slip", text: "1.20 ÷ 3 = 0.04 each. 10 × 0.04 = 0.40", ans: "£0.40", ok: false, len: 30 },
];
const Z0 = [-0.1, -0.8, 0.6, 0.7, 0.2];
const G = 8, LR = 1.0, EPS = 1e-4;

const expected = (p, f) => p.reduce((s, pk, k) => s + pk * f(STRATS[k]), 0);
const snapshot = (z, round) => {
  const p = softmax(z);
  return { round, pass: expected(p, (s) => (s.ok ? 1 : 0)), len: expected(p, (s) => s.len) };
};

/** Score a group and return advantages; std-normalised (GRPO). */
function score(ks) {
  const r = ks.map((k) => (STRATS[k].ok ? 1 : 0));
  const mean = r.reduce((a, b) => a + b, 0) / r.length;
  const std = Math.sqrt(r.reduce((a, b) => a + (b - mean) ** 2, 0) / r.length);
  const adv = r.map((x) => (std < 1e-9 ? 0 : (x - mean) / (std + EPS)));
  return { r, mean, std, adv };
}

/** Policy-gradient step: z += lr * mean_i A_i * d log p(k_i) / dz = A_i (onehot(k_i) - p). */
function update(z, ks, adv) {
  const p = softmax(z);
  const g = z.map(() => 0);
  ks.forEach((k, i) => p.forEach((pj, j) => { g[j] += (adv[i] * ((j === k ? 1 : 0) - pj)) / ks.length; }));
  return z.map((v, j) => v + LR * g[j]);
}

export function GrpoLab() {
  const reduced = useReducedMotion();
  const narrow = useNarrow();
  const [measureRef, width] = useElementWidth(320);
  const [pick, setPick] = useState(0);
  const [z, setZ] = useState(Z0);
  const [prevP, setPrevP] = useState(null);
  const [seed, setSeed] = useState(1);
  const [group, setGroup] = useState(null); // { ks, scored }
  const [reveal, setReveal] = useState(0);
  const [hist, setHist] = useState(() => [snapshot(Z0, 0)]);
  const [auto, setAuto] = useState(0);
  const round = hist.length - 1;
  const p = softmax(z);

  useAnimationFrame((dt) => setReveal((r) => Math.min(G, r + dt * 16)), !reduced && group && reveal < G);

  const sample = () => {
    const r = rng(seed * 7919);
    const ks = Array.from({ length: G }, () => weightedPick(p, r));
    setSeed(seed + 1);
    setGroup({ ks, scored: false });
    setReveal(reduced ? G : 0);
    setPick(0);
  };
  const check = () => setGroup({ ...group, scored: true });
  const doUpdate = () => {
    const { adv } = score(group.ks);
    const nz = update(z, group.ks, adv);
    setPrevP(p);
    setZ(nz);
    setHist([...hist, snapshot(nz, round + 1)]);
    setGroup({ ...group, applied: true });
  };
  // Fast-forward: whole rounds at once, a few per second.
  const runRounds = (n) => {
    let cz = z, cs = seed, h = hist, ks = null;
    for (let i = 0; i < n; i++) {
      const r = rng(cs * 7919); cs++;
      ks = Array.from({ length: G }, () => weightedPick(softmax(cz), r));
      cz = update(cz, ks, score(ks).adv);
      h = [...h, snapshot(cz, h.length)];
    }
    setPrevP(softmax(z)); setZ(cz); setSeed(cs); setHist(h);
    setGroup({ ks, scored: true, applied: true }); setReveal(G);
  };
  const acc = useRef(0);
  useAnimationFrame((dt) => {
    acc.current += dt;
    if (acc.current < 0.22) return;
    acc.current = 0;
    runRounds(1);
    setAuto(auto - 1);
  }, auto > 0 && !reduced);
  const startAuto = () => { if (reduced) runRounds(10); else setAuto(10); };
  const reset = () => { setZ(Z0); setPrevP(null); setSeed(1); setGroup(null); setHist([snapshot(Z0, 0)]); setAuto(0); };

  const phase = !group || group.applied ? "sample" : !group.scored ? "check" : "update";
  const sc = group?.scored ? score(group.ks) : null;
  const busy = auto > 0;

  const stepLabel = phase === "sample" ? `1 · Sample ${G} answers` : phase === "check" ? "2 · Check answers" : "3 · Update policy";
  const stepFn = phase === "sample" ? sample : phase === "check" ? check : doUpdate;
  const pass = <MiniChart hist={hist} field="pass" label="pass rate" fmt={(v) => `${Math.round(v * 100)}%`} max={1} color={C.apple} ticks={[0, 0.5, 1]} />;
  const len = <MiniChart hist={hist} field="len" label={narrow ? "avg length (tokens)" : "avg answer length (tokens)"} fmt={(v) => v.toFixed(0)} max={60} color={C.tech} ticks={[0, 30, 60]} />;

  if (narrow) {
    // Phones: the whole sample -> check -> update loop in about one screen.
    // The 8 attempts become a 4x2 grid of chips (tap one to read its
    // reasoning), and the policy bars and pass-rate chart sit right below.
    return (
      <div className="stack" style={{ gap: 10 }}>
        <div style={{ background: C.surface2, borderRadius: 8, padding: "8px 10px" }}>
          <Label style={{ marginBottom: 2 }}>question · answer is £4.00</Label>
          <div style={{ fontFamily: "var(--font-serif)", fontSize: 15.5, color: C.ink, lineHeight: 1.35 }}>{QUESTION}</div>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <Button onClick={stepFn} disabled={busy} style={{ flex: "1 1 auto", padding: "8px 10px" }}>{stepLabel}</Button>
          <Button variant="secondary" onClick={startAuto} disabled={busy || round >= 60} aria-label="Run 10 rounds" style={{ flex: "none", padding: "8px 10px" }}>⏩ 10</Button>
          <Button variant="secondary" onClick={reset} disabled={busy || round === 0} aria-label="Reset" style={{ flex: "none", padding: "8px 10px", minWidth: 44 }}>↺</Button>
        </div>
        <GroupChips group={group} reveal={reduced ? G : reveal} sc={sc} pick={pick} setPick={setPick} round={round} />
        <div ref={measureRef} style={{ width: "100%", minWidth: 0 }} className="stack">
          <PolicyBars p={p} prevP={prevP} width={width} narrow />
          <div style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) minmax(0,1fr)", gap: 10, marginTop: 8 }}>
            {pass}{len}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="stack" style={{ gap: 14 }}>
      <div style={{ background: C.surface2, borderRadius: 8, padding: "10px 12px" }}>
        <Label style={{ marginBottom: 2 }}>question · checker knows the answer is £4.00</Label>
        <div style={{ fontFamily: "var(--font-serif)", fontSize: 16, color: C.ink }}>{QUESTION}</div>
      </div>

      <div className="row" style={{ justifyContent: "space-between" }}>
        <div className="row" style={{ gap: 8 }}>
          <Button onClick={stepFn} disabled={busy}>{stepLabel}</Button>
          <Button variant="secondary" onClick={startAuto} disabled={busy || round >= 60}>⏩ 10 rounds</Button>
          <Button variant="secondary" onClick={reset} disabled={busy || round === 0}>Reset</Button>
        </div>
        <span className="caption">round {round}</span>
      </div>

      <GroupTable group={group} reveal={reduced ? G : reveal} sc={sc} />

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(250px, 1fr))", gap: 16 }}>
        <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
          <PolicyBars p={p} prevP={prevP} width={width} />
        </div>
        <div className="stack" style={{ gap: 6 }}>
          {pass}{len}
        </div>
      </div>
    </div>
  );
}

function GroupChips({ group, reveal, sc, pick, setPick, round }) {
  const coarse = useCoarsePointer();
  if (!group) {
    return (
      <div className="caption" style={{ border: `1px dashed ${C.line}`, borderRadius: 8, padding: "10px 12px", textAlign: "center" }}>
        Round {round}. The model will write {G} attempts at the question, each a short chain of thought ending in an answer.
      </div>
    );
  }
  const k = group.ks[pick];
  const s = STRATS[k];
  return (
    <div style={{ border: `1px solid ${C.line}`, borderRadius: 8, padding: 8, background: C.raised }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 5 }} role="group" aria-label="Sampled answers">
        {group.ks.map((ki, i) => {
          const st = STRATS[ki];
          const vis = Math.max(0, Math.min(1, reveal - i));
          const a = sc ? sc.adv[i] : 0;
          const on = i === pick;
          const col = !sc ? C.line : st.ok ? C.good : C.bad;
          return (
            <button key={i} type="button" onClick={() => setPick(i)} aria-pressed={on}
              aria-label={`attempt ${i + 1}: ${st.ans}${sc ? `, reward ${st.ok ? 1 : 0}, advantage ${a.toFixed(2)}` : ""}`}
              style={{
                opacity: vis, cursor: "pointer", minWidth: 0, minHeight: 50, padding: "4px 2px", borderRadius: 7,
                background: on ? C.surface2 : C.raised, color: C.ink,
                border: `1.5px solid ${on ? C.ink : col}`, display: "flex", flexDirection: "column", alignItems: "center", gap: 2,
              }}>
              <b style={{ fontFamily: "var(--font-mono)", fontSize: 13 }}>{st.ans}</b>
              {sc ? (
                <span style={{ display: "flex", alignItems: "center", gap: 4, fontFamily: "var(--font-mono)", fontSize: 12, fontWeight: 700, color: st.ok ? C.good : C.bad }}>
                  {st.ok ? "✓" : "✗"}
                  <span style={{ color: C.ink, fontWeight: 400 }}>{a > 0 ? "+" : a < 0 ? "−" : ""}{Math.abs(a).toFixed(1)}</span>
                </span>
              ) : (
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: C.muted }}>#{i + 1}</span>
              )}
            </button>
          );
        })}
      </div>
      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.ink2, lineHeight: 1.4, marginTop: 7, minHeight: 34 }}>
        <span style={{ color: C.muted }}>#{pick + 1} {s.name}: </span>{s.text}
      </div>
      <div className="caption" style={{ marginTop: 4 }}>
        {!sc ? `Round ${round}. ${coarse ? "Tap" : "Click"} an attempt to read it, then check the answers.`
          : sc.std < 1e-9
            ? `All ${G} got the same reward, so every advantage is 0: this group teaches nothing.`
            : `${group.applied ? "Applied. " : ""}${sc.r.filter(Boolean).length}/${G} correct · advantage = (r − mean) / std = (r − ${sc.mean.toFixed(2)}) / ${sc.std.toFixed(2)}. Above average is pushed up.`}
      </div>
    </div>
  );
}

function AdvBar({ a }) {
  // diverging bar around 0; |A| of ~2.65 fills one side
  const w = Math.min(1, Math.abs(a) / 2.65) * 50;
  const zero = Math.abs(a) < 1e-6;
  return (
    <span style={{ position: "relative", display: "block", height: 18 }}>
      <span style={{ position: "absolute", left: "50%", top: 0, bottom: 0, width: 1, background: C.line }} />
      <span style={{
        position: "absolute", top: 1, fontFamily: "var(--font-mono)", fontSize: 11, color: C.ink,
        ...(a > 0 ? { right: "54%" } : { left: "54%" }),
      }}>{a > 0 ? "+" : a < 0 ? "−" : ""}{Math.abs(a).toFixed(2)}</span>
      {!zero && (
        <span style={{
          position: "absolute", top: 4, height: 10, borderRadius: 5, opacity: 0.85,
          background: a > 0 ? C.good : C.bad, width: `${w}%`, left: a > 0 ? "50%" : `${50 - w}%`,
        }} />
      )}
    </span>
  );
}

function GroupTable({ group, reveal, sc }) {
  const head = { fontFamily: "var(--font-mono)", fontSize: 11, color: C.muted };
  return (
    <div style={{ border: `1px solid ${C.line}`, borderRadius: 8, padding: "8px 10px", background: C.raised, minHeight: 120 }}>
      {!group ? (
        <div className="caption" style={{ minHeight: 120, display: "flex", alignItems: "center", justifyContent: "center", textAlign: "center", padding: "0 10px" }}>
          The model will write {G} attempts at the same question, each a short chain of thought ending in an answer.
        </div>
      ) : (
        <div role="table" aria-label="Sampled group with rewards and advantages" style={{ display: "flex", flexDirection: "column", gap: 3 }}>
          <div role="row" style={{ display: "flex", flexWrap: "wrap", columnGap: 10, alignItems: "center" }}>
            <span style={{ ...head, flex: "1 1 220px" }}>reasoning sampled from the policy</span>
            <span style={{ display: "flex", gap: 8, flex: "0 0 auto", marginLeft: "auto" }}>
              <span style={{ ...head, width: 48, textAlign: "right" }}>answer</span>
              <span style={{ ...head, width: 24, textAlign: "center" }}>r</span>
              <span style={{ ...head, width: 120, textAlign: "center" }}>{sc ? "advantage" : ""}</span>
            </span>
          </div>
          {group.ks.map((k, i) => {
            const s = STRATS[k];
            const vis = Math.max(0, Math.min(1, reveal - i));
            const a = sc ? sc.adv[i] : 0;
            const cell = { fontFamily: "var(--font-mono)" };
            return (
              <div role="row" key={i} style={{ display: "flex", flexWrap: "wrap", columnGap: 10, alignItems: "center", opacity: vis, borderTop: `1px solid ${C.line2}`, paddingTop: 3 }}>
                <span style={{ ...cell, flex: "1 1 220px", fontSize: 11.5, color: C.ink2, lineHeight: 1.35 }}>{s.text}</span>
                <span style={{ display: "flex", gap: 8, flex: "0 0 auto", marginLeft: "auto", alignItems: "center" }}>
                  <b style={{ ...cell, width: 48, fontSize: 12, color: C.ink, textAlign: "right" }}>{s.ans}</b>
                  <b style={{ ...cell, width: 24, fontSize: 12, textAlign: "center", color: s.ok ? C.good : C.bad }}>{sc ? (s.ok ? "✓1" : "✗0") : ""}</b>
                  <span style={{ width: 120 }}>{sc && <AdvBar a={a} />}</span>
                </span>
              </div>
            );
          })}
        </div>
      )}
      {sc && (
        <div className="caption" style={{ marginTop: 6 }}>
          {sc.std < 1e-9
            ? `All ${G} got the same reward, so every advantage is 0: this group teaches nothing. (A reason to train on problems of the right difficulty.)`
            : `${group.applied ? "Applied. " : ""}${sc.r.filter(Boolean).length} of ${G} correct · mean ${sc.mean.toFixed(2)} · std ${sc.std.toFixed(2)} · advantage = (r − mean) / std. Above-average answers get pushed up, below-average pushed down.`}
        </div>
      )}
    </div>
  );
}

function PolicyBars({ p, prevP, width, narrow }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const W = Math.max(240, width), rowH = narrow ? 28 : 30, L = 0, H = STRATS.length * rowH + 20;
  const bx = 132, bw = W - bx - 44;
  return (
    <div style={{ position: "relative" }} ref={tipEl}>
      <Label style={{ marginBottom: 4 }}>policy: P(strategy)</Label>
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} style={{ display: "block", maxWidth: "100%" }} role="img" aria-label="Policy probabilities per strategy">
        {STRATS.map((s, k) => {
          const y = k * rowH + 2;
          const d = prevP ? p[k] - prevP[k] : 0;
          return (
            <g key={k} {...tipOn(`${s.name} → ${s.ans} ${s.ok ? "✓" : "✗"} · ${(p[k] * 100).toFixed(1)}%${prevP ? ` (${d >= 0 ? "+" : "−"}${Math.abs(d * 100).toFixed(1)} pts)` : ""}`)}>
              <rect x={0} y={y} width={W} height={rowH - 2} fill="transparent" />
              <text x={L} y={y + 16} fontSize={12} fill={C.ink2}>
                <tspan fill={s.ok ? C.good : C.bad} fontWeight={700}>{s.ok ? "✓" : "✗"}</tspan> {s.name}
              </text>
              <rect x={bx} y={y + 6} width={bw} height={12} rx={6} fill={C.line2} />
              <rect x={bx} y={y + 6} width={Math.max(4, p[k] * bw)} height={12} rx={6} fill={C.apple} />
              {prevP && <line x1={bx + prevP[k] * bw} x2={bx + prevP[k] * bw} y1={y + 3} y2={y + 21} stroke={C.ink} strokeWidth={1.5} strokeDasharray="2 2" />}
              <text x={bx + bw + 6} y={y + 16} fontSize={12} fontWeight={700} fill={C.ink}>{Math.round(p[k] * 100)}%</text>
            </g>
          );
        })}
        <text x={0} y={H - 3} fontSize={11.5} fill={C.muted}>{prevP ? "dashed tick = before the last update" : "softmax over 5 logits (toy policy)"}</text>
      </svg>
      {tipNode}
    </div>
  );
}

function MiniChart({ hist, field, label, fmt, max, color, ticks }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const [measureRef, width] = useElementWidth(280);
  const W = Math.max(140, width), H = 92, L = 28, R = 36, T = 8, B = 16;
  const n = Math.max(10, hist.length - 1);
  const x = (i) => L + (i / n) * (W - L - R);
  const y = (v) => T + (1 - v / max) * (H - T - B);
  const pts = hist.map((h, i) => `${x(i)},${y(h[field])}`).join(" ");
  const last = hist[hist.length - 1];
  return (
    <div style={{ width: "100%", minWidth: 0 }} ref={measureRef}>
    <div style={{ position: "relative" }} ref={tipEl}>
      <Legend items={[{ label, color }]} />
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} style={{ display: "block", maxWidth: "100%", overflow: "visible" }} role="img" aria-label={`${label} by round`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke={C.line2} />
            <text x={L - 4} y={y(t) + 4} fontSize={11.5} textAnchor="end" fill={C.muted}>{field === "pass" ? `${t * 100}` : t}</text>
          </g>
        ))}
        <text x={W - R} y={H - 2} fontSize={11.5} textAnchor="end" fill={C.muted}>round {n}</text>
        <text x={L} y={H - 2} fontSize={11.5} fill={C.muted}>0</text>
        {hist.length > 1 && <polyline points={pts} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />}
        {hist.map((h, i) => (
          <g key={i} {...tipOn(`round ${h.round} · ${label} ${fmt(h[field])}`)}>
            <circle cx={x(i)} cy={y(h[field])} r={i === hist.length - 1 ? 3.5 : 2} fill={color} />
            <rect x={x(i) - Math.max(3, (W - L - R) / n / 2)} y={T} width={Math.max(6, (W - L - R) / n)} height={H - T - B} fill="transparent" />
          </g>
        ))}
        <text x={Math.min(x(hist.length - 1) + 6, W - 34)} y={y(last[field]) + (x(hist.length - 1) + 6 > W - 34 ? -6 : 4)} fontSize={12} fontWeight={700} fill={C.ink}>{fmt(last[field])}</text>
      </svg>
      {tipNode}
    </div>
    </div>
  );
}

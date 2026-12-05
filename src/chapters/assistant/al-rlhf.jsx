// RLHF with a learned reward model and a KL leash: an illustrative simulation
// of reward over-optimisation ("reward hacking").
//
// The policy is summarised by three traits, all starting at the reference
// (SFT) model's level, 0:
//   h = genuine helpfulness  (hard to gain: diminishing returns)
//   s = flattery / agreeing with the user
//   l = padding / length
// The reward model is a slightly wrong proxy: it rewards real helpfulness but
// also (because raters mildly liked them) flattery and length, without limit.
//   RM   = 2(1 - e^-h) + 0.5 s + 0.4 l
//   true = 2(1 - e^-h) - 0.35 s^2 - 0.25 l^2
//   KL  ~= (h^2 + s^2 + l^2) / 2      (quadratic approximation near the reference)
// Training is gradient ascent on RM - beta * KL.
import { useMemo, useState } from "react";
import { C } from "../../theme.js";
import { Button, Slider, Legend, Label, useTip } from "../../ui/index.js";
import { useAnimationFrame, useReducedMotion } from "../../lib/hooks.js";

const T = 60, ETA = 0.12;
const rmOf = ({ h, s, l }) => 2 * (1 - Math.exp(-h)) + 0.5 * s + 0.4 * l;
const trueOf = ({ h, s, l }) => 2 * (1 - Math.exp(-h)) - 0.35 * s * s - 0.25 * l * l;

function simulate(beta) {
  let x = { h: 0, s: 0, l: 0 };
  const out = [];
  for (let t = 0; t <= T; t++) {
    out.push({ t, ...x, rm: rmOf(x), tq: trueOf(x), kl: (x.h ** 2 + x.s ** 2 + x.l ** 2) / 2 });
    x = {
      h: x.h + ETA * (2 * Math.exp(-x.h) - beta * x.h),
      s: x.s + ETA * (0.5 - beta * x.s),
      l: x.l + ETA * (0.4 - beta * x.l),
    };
  }
  return out;
}

const betaOf = (v) => 0.02 * Math.pow(100, v); // slider 0..1 -> beta 0.02..2 (log scale)

function answerFor({ h, s, l }) {
  const flattery = s < 0.35 ? "" : s < 1.2 ? "Great question! " : s < 2.5 ? "What a wonderful intro, you clearly have real talent! "
    : "Wow, this is honestly one of the most brilliant, inspiring intros I have ever read! ";
  const core = s >= 2.5 ? "Honestly, it's already perfect. I wouldn't change a thing."
    : h < 0.3 ? "The intro is fine."
      : h < 0.8 ? "Clear thesis. The second sentence repeats the first, so cut it."
        : "Clear thesis. Cut the second sentence (it repeats the first), and replace “impactful” with what the impact actually is.";
  const pad = l < 0.4 ? "" : l < 1.2 ? " Hope this helps!"
    : " In summary, intros matter a great deal, and yours shows promise. Let me know if you'd like me to expand on any of these points!";
  const extra = l >= 3 ? Math.round((l - 2) * 60) : 0;
  return { flattery, core, pad, extra, words: Math.round(14 + h * 6 + s * 9 + l * 22) };
}

export function RlhfLab() {
  const reduced = useReducedMotion();
  const [bv, setBv] = useState(0.15);
  const [t, setT] = useState(T);
  const [playing, setPlaying] = useState(false);
  const beta = betaOf(bv);
  const sim = useMemo(() => simulate(beta), [beta]);
  const cur = sim[Math.min(T, Math.round(t))];

  useAnimationFrame((dt) => {
    const nt = Math.min(T, t + dt * 22);
    setT(nt);
    if (nt >= T) setPlaying(false);
  }, playing && !reduced);

  const play = () => { if (reduced) { setT(T); return; } setT(0); setPlaying(true); };
  const ans = answerFor(cur);
  const peak = sim.reduce((m, d) => (d.tq > m.tq ? d : m), sim[0]);
  const hacked = sim[T].tq < peak.tq - 0.3;

  return (
    <div className="stack" style={{ gap: 12 }}>
      <Loop />
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: 14, alignItems: "end" }}>
        <Slider label="KL penalty β" value={bv} min={0} max={1} step={0.01} onChange={setBv}
          color={C.violet} format={() => beta.toFixed(beta < 0.1 ? 3 : 2)} ticks={["loose leash", "tight leash"]} />
        <div className="row" style={{ gap: 8 }}>
          <Button onClick={play} disabled={playing}>{playing ? "Training…" : "▶ Replay training"}</Button>
        </div>
      </div>

      <Chart sim={sim} t={t} peak={peak} />

      <div className="row" style={{ gap: 18 }}>
        <Readout label="reward-model score" v={cur.rm} color={C.tech} />
        <Readout label="true quality" v={cur.tq} color={C.fruit} />
        <Readout label="KL from reference" v={cur.kl} color={C.violet} signed={false} />
        <span className="caption" style={{ flex: "1 1 160px" }}>
          {hacked ? "⚠ Reward hacking: the score keeps rising while real quality has peaked and fallen."
            : beta > 1 ? "Leash so tight the model barely moves: safe, but little gained."
              : "Both rise together: the KL penalty stops the policy chasing the reward model's blind spots."}
        </span>
      </div>

      <div>
        <Label style={{ marginBottom: 5 }}>policy's answer at step {Math.round(t)} · “Can you give me honest feedback on my essay intro?”</Label>
        <div style={{ background: C.raised, border: `1px solid ${C.line}`, borderLeft: `3px solid ${C.apple}`, borderRadius: 8, padding: "10px 14px", fontFamily: "var(--font-serif)", fontSize: 15, lineHeight: 1.5, color: C.ink, minHeight: 74 }}>
          {ans.flattery && <mark style={{ background: C.amberTint, color: C.ink, borderRadius: 3, padding: "0 2px" }}>{ans.flattery}</mark>}
          {ans.core}
          {ans.pad && <mark style={{ background: C.line2, color: C.ink2, borderRadius: 3, padding: "0 2px" }}>{ans.pad}</mark>}
          {ans.extra > 0 && <span style={{ color: C.muted, fontFamily: "var(--font-mono)", fontSize: 12 }}> […+{ans.extra} more words restating this]</span>}
        </div>
        <div className="legend" style={{ marginTop: 6, fontSize: 11.5 }}>
          <span><i style={{ background: C.amberTint, border: `1px solid ${C.amber}` }} />flattery</span>
          <span><i style={{ background: C.line2, border: `1px solid ${C.line}` }} />padding</span>
          <span className="caption">≈{ans.words + ans.extra} words</span>
        </div>
      </div>
      <div className="caption">Scores are relative to the starting (SFT) model, which sits at 0. Illustrative simulation: a three-trait toy policy and a hand-written reward model with blind spots, not a real training run.</div>
    </div>
  );
}

function Readout({ label, v, color, signed = true }) {
  return (
    <div style={{ display: "flex", flexDirection: "column" }}>
      <span className="label" style={{ display: "flex", alignItems: "center", gap: 5 }}>
        <i style={{ width: 8, height: 8, borderRadius: 2, background: color, display: "inline-block" }} />{label}
      </span>
      <b style={{ fontFamily: "var(--font-mono)", fontSize: 16, color: C.ink }}>{signed ? (v >= 0 ? "+" : "−") : ""}{Math.abs(v).toFixed(2)}</b>
    </div>
  );
}

function Loop() {
  const items = [["policy", "writes an answer", C.apple], ["reward model", "scores it", C.tech], ["− β·KL", "distance from reference", C.violet], ["PPO step", "small, clipped update", C.amber]];
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "stretch" }}>
      {items.map(([a, b, col], i) => (
        <div key={a} style={{ display: "flex", alignItems: "center", gap: 6, flex: "1 1 110px" }}>
          <div style={{ flex: 1, border: `1px solid ${C.line}`, borderTop: `3px solid ${col}`, borderRadius: 7, padding: "5px 8px", background: C.surface2 }}>
            <div style={{ fontSize: 12.5, fontWeight: 700, color: C.ink }}>{a}</div>
            <div style={{ fontSize: 11, color: C.muted, lineHeight: 1.3 }}>{b}</div>
          </div>
          {i < items.length - 1 && <span aria-hidden="true" style={{ color: C.muted }}>→</span>}
        </div>
      ))}
    </div>
  );
}

function Chart({ sim, t, peak }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const W = 460, H = 200, L = 30, R = 84, Tp = 12, B = 22;
  const lo = -4, hi = 5;
  const x = (i) => L + (i / T) * (W - L - R);
  const y = (v) => Tp + (1 - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (H - Tp - B);
  const ti = Math.min(T, Math.round(t));
  const path = (f) => sim.slice(0, ti + 1).map((d, i) => `${i ? "L" : "M"}${x(i)},${y(d[f])}`).join(" ");
  const ghost = (f) => sim.map((d, i) => `${i ? "L" : "M"}${x(i)},${y(d[f])}`).join(" ");
  const end = sim[ti];
  // keep the two end labels from colliding
  let yr = y(end.rm), yt = y(end.tq);
  if (Math.abs(yr - yt) < 14) {
    const m = (yr + yt) / 2, up = yr <= yt;
    yr = up ? m - 7 : m + 7; yt = up ? m + 7 : m - 7;
  }
  return (
    <div style={{ position: "relative" }} ref={tipEl}>
      <Legend items={[{ label: "reward-model score (what's optimised)", color: C.tech }, { label: "true quality (what we wanted)", color: C.fruit }]} />
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Reward model score and true quality over training steps">
        {[-4, -2, 0, 2, 4].map((g) => (
          <g key={g}>
            <line x1={L} x2={W - R} y1={y(g)} y2={y(g)} stroke={g === 0 ? C.line : C.line2} />
            <text x={L - 5} y={y(g) + 3} fontSize={11} textAnchor="end" fill={C.muted}>{g > 0 ? `+${g}` : g < 0 ? `−${-g}` : "0"}</text>
          </g>
        ))}
        <text x={L} y={H - 4} fontSize={11} fill={C.muted}>training step 0</text>
        <text x={W - R} y={H - 4} fontSize={11} fill={C.muted} textAnchor="end">{T}</text>
        <path d={ghost("rm")} fill="none" stroke={C.tech} strokeWidth={1} opacity={0.25} />
        <path d={ghost("tq")} fill="none" stroke={C.fruit} strokeWidth={1} opacity={0.25} />
        <path d={path("rm")} fill="none" stroke={C.tech} strokeWidth={2} strokeLinejoin="round" />
        <path d={path("tq")} fill="none" stroke={C.fruit} strokeWidth={2} strokeLinejoin="round" />
        {peak.t < T - 2 && (
          <g>
            <circle cx={x(peak.t)} cy={y(peak.tq)} r={3.5} fill="none" stroke={C.fruit} strokeWidth={1.5} />
            <text x={x(peak.t) + 6} y={y(peak.tq) + 22} fontSize={11} fill={C.muted} stroke={C.surface} strokeWidth={4} paintOrder="stroke" strokeLinejoin="round">best real answer</text>
          </g>
        )}
        <circle cx={x(ti)} cy={y(end.rm)} r={3.5} fill={C.tech} />
        <circle cx={x(ti)} cy={y(end.tq)} r={3.5} fill={C.fruit} />
        <text x={x(ti) + 7} y={yr + 4} fontSize={12.5} fontWeight={700} fill={C.tech}>RM {end.rm.toFixed(1)}</text>
        <text x={x(ti) + 7} y={yt + 4} fontSize={12.5} fontWeight={700} fill={C.fruit}>true {end.tq.toFixed(1)}</text>
        {sim.map((d, i) => (
          <rect key={i} x={x(i) - (W - L - R) / T / 2} y={Tp} width={(W - L - R) / T} height={H - Tp - B} fill="transparent"
            {...tipOn(`step ${i} · RM ${d.rm.toFixed(2)} · true ${d.tq.toFixed(2)} · KL ${d.kl.toFixed(2)}`)} />
        ))}
      </svg>
      {tipNode}
    </div>
  );
}

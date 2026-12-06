// Tab 2: contamination. A model with fixed real skill sits a 400-question
// benchmark, some of which leaked into its training data, and a fresh
// 400-question set written later. Every answer is a seeded draw.
import { useState } from "react";
import { C } from "../../theme.js";
import { Slider, Segmented, Callout, Legend, Caption, Label } from "../../ui/index.js";
import { rng } from "../../lib/math.js";
import { useElementWidth, useNarrow } from "../../lib/hooks.js";
import { Stat, moe } from "./evals-ui.jsx";

const Q = 400;
const SKILL = 0.6;
const COPIES = [
  { value: 1, label: "seen once", recall: 0.3 },
  { value: 10, label: "10 times", recall: 0.75 },
  { value: 100, label: "100 times", recall: 0.95 },
];

const QUESTIONS = (() => {
  const r = rng(404);
  const qs = Array.from({ length: Q }, () => ({ u: r(), v: r(), k: r(), fresh: r() }));
  // leak order: a random permutation, so raising the slider only adds leaks
  const order = qs.map((q, i) => [q.k, i]).sort((x, y) => x[0] - y[0]);
  order.forEach(([, i], rank) => { qs[i].rank = rank; });
  return qs;
})();

export function LeakTab() {
  const narrow = useNarrow();
  const [leak, setLeak] = useState(30);
  const [copies, setCopies] = useState(10);
  const recall = COPIES.find((c) => c.value === copies).recall;
  const nLeak = Math.round((leak / 100) * Q);

  const cells = QUESTIONS.map((q) => {
    const leaked = q.rank < nLeak;
    const skill = q.u < SKILL;
    const mem = leaked && !skill && q.v < recall;
    return { leaked, skill, mem };
  });
  const bySkill = cells.filter((c) => c.skill).length;
  const byMem = cells.filter((c) => c.mem).length;
  const fresh = QUESTIONS.filter((q) => q.fresh < SKILL).length;
  const reported = ((bySkill + byMem) / Q) * 100;
  const freshPct = (fresh / Q) * 100;
  const gap = reported - freshPct;
  const noise = Math.SQRT2 * moe(SKILL, Q); // 95% margin on the difference of two 400-question scores

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: narrow ? 8 : 16, alignItems: "flex-end" }}>
        <div style={{ flex: "1 1 200px", minWidth: 0 }}>
          <Slider label="benchmark leaked into training data" value={leak} min={0} max={100} step={5} onChange={setLeak}
            color={C.amber} format={(v) => `${v}%`} ariaLabel="Share of benchmark questions leaked into training data" />
        </div>
        <div style={{ flex: "0 1 auto" }}>
          <Label style={{ marginBottom: 4 }}>each leaked question</Label>
          <Segmented ariaLabel="How often each leaked question appeared in training" value={copies} onChange={setCopies} options={COPIES} />
        </div>
      </div>
      <Grid cells={cells} />
      <Legend items={[{ label: "right: real skill", color: C.tech }, { label: "right: remembered", color: C.amber }, { label: "wrong", color: C.line }]} />
      <Bars bySkill={bySkill} byMem={byMem} fresh={fresh} />
      <div className="row" style={{ gap: narrow ? 12 : 22, rowGap: 8 }}>
        <Stat label="leaked" value={`${nLeak} / ${Q}`} />
        <Stat label="inflation" value={`${gap >= 0 ? "+" : ""}${gap.toFixed(1)} pts`} color={gap > noise ? C.amber : undefined} />
        <Stat label="noise" value={`±${noise.toFixed(1)} pts`} />
      </div>
      <Callout color={gap > noise ? C.amber : C.tech}>
        <span aria-live="polite">
          {nLeak === 0
            ? <>No leaks: both scores measure the same skill ({Math.round(SKILL * 100)}%), and differ only by chance.</>
            : gap > noise
              ? <>The benchmark says <b>{reported.toFixed(1)}%</b>, fresh questions say <b>{freshPct.toFixed(1)}%</b>. A gap this big is beyond noise: a red flag for contamination.</>
              : <>The benchmark says <b>{reported.toFixed(1)}%</b>, fresh questions say <b>{freshPct.toFixed(1)}%</b>. This gap is within noise, so the leak would be hard to prove from scores alone.</>}
        </span>
      </Callout>
      <Caption>Each square is one benchmark question; outlined ones leaked. The model’s real skill is fixed at {Math.round(SKILL * 100)}%; a leaked question it could not solve is answered from memory with probability {Math.round(recall * 100)}% (illustrative).</Caption>
    </div>
  );
}

function Grid({ cells }) {
  const [measureRef, width] = useElementWidth(480);
  const W = Math.max(280, width);
  const cols = 25, rows = Q / cols;
  const cell = Math.min(15, Math.floor(W / cols));
  const gw = cols * cell, H = rows * cell;
  const x0 = Math.floor((W - gw) / 2);
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="img"
        aria-label={`${Q} benchmark questions: ${cells.filter((c) => c.skill).length} right by skill, ${cells.filter((c) => c.mem).length} right from memory, ${cells.filter((c) => c.leaked).length} leaked.`}>
        {cells.map((c, i) => {
          const x = x0 + (i % cols) * cell, y = Math.floor(i / cols) * cell;
          const fill = c.skill ? C.tech : c.mem ? C.amber : C.surface2;
          return (
            <rect key={i} x={x + 1.5} y={y + 1.5} width={cell - 3} height={cell - 3} rx={2}
              fill={fill} fillOpacity={c.skill ? 0.75 : 1} stroke={c.leaked ? C.amber : c.skill || c.mem ? "none" : C.line} strokeWidth={c.leaked ? 1.6 : 1} />
          );
        })}
      </svg>
    </div>
  );
}

function Bars({ bySkill, byMem, fresh }) {
  const [measureRef, width] = useElementWidth(480);
  const W = Math.max(280, width);
  const labelW = W < 440 ? 0 : 150;
  const bx = labelW, bw = W - labelW - 52;
  const x = (k) => bx + (k / Q) * bw;
  const rowH = labelW ? 30 : 46;
  const rows = [
    { label: "benchmark score", skill: bySkill, mem: byMem },
    { label: "fresh questions", skill: fresh, mem: 0 },
  ];
  const H = rows.length * rowH + 18;
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="img"
        aria-label={`Benchmark score ${(((bySkill + byMem) / Q) * 100).toFixed(1)}%, of which ${((byMem / Q) * 100).toFixed(1)} points from memory; fresh questions ${((fresh / Q) * 100).toFixed(1)}%.`}>
        {rows.map((r, i) => {
          const y = i * rowH + (labelW ? 6 : 20);
          const total = ((r.skill + r.mem) / Q) * 100;
          return (
            <g key={r.label}>
              <text x={labelW ? 0 : bx} y={labelW ? y + 13 : y - 5} fontSize={12} fill={C.ink2}>{r.label}</text>
              <rect x={bx} y={y} width={bw} height={18} rx={3} fill={C.surface2} />
              <rect x={bx} y={y} width={x(r.skill) - bx} height={18} rx={3} fill={C.tech} fillOpacity={0.75} />
              {r.mem > 0 && <rect x={x(r.skill)} y={y} width={x(r.skill + r.mem) - x(r.skill)} height={18} fill={C.amber} />}
              <text x={x(r.skill + r.mem) + 6} y={y + 13} fontSize={12} fill={C.ink} fontWeight={700}>{total.toFixed(1)}%</text>
            </g>
          );
        })}
        {[0, 50, 100].map((t) => (
          <text key={t} x={bx + (t / 100) * bw} y={H - 2} fontSize={11} fill={C.muted} textAnchor={t === 0 ? "start" : t === 100 ? "end" : "middle"}>{t}%</text>
        ))}
      </svg>
    </div>
  );
}

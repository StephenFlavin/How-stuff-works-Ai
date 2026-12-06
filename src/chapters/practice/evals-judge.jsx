// Tab 3: grading open-ended answers. Three illustrative models answer the same
// prompts; people and an LLM judge compare every pair, and a Bradley-Terry fit
// (the maths behind Elo-style leaderboards) turns win rates into ratings.
import { useState } from "react";
import { C } from "../../theme.js";
import { Button, Slider, Segmented, Callout, Caption, Label, useTip } from "../../ui/index.js";
import { useElementWidth, useNarrow } from "../../lib/hooks.js";

const MODELS = [
  { id: "P", name: "Model P", note: "short, to the point", color: C.apple },
  { id: "Q", name: "Model Q", note: "a little fuller", color: C.tech },
  { id: "R", name: "Model R", note: "long and padded", color: C.fruit },
];

const words = (s) => s.trim().split(/\s+/).length;

// q: quality on a 0-10 scale as careful human raters would judge it (illustrative).
// Q's answers are not shown; only their quality and length are used.
const PROMPTS = [
  {
    prompt: "When was Apple founded?",
    P: { q: 7.6, text: "1 April 1976, in California, by Steve Jobs, Steve Wozniak and Ronald Wayne." },
    Q: { q: 8.0, len: 34 },
    R: { q: 6.8, text: "Great question! Apple is one of the most famous technology companies in the world, known for products like the iPhone, the Mac and the iPad, and its story is a fascinating one. The company was founded in the 1970s, in 1976 to be exact, by Steve Jobs and Steve Wozniak, along with Ronald Wayne. Since then it has grown enormously. I hope this helps!" },
  },
  {
    prompt: "Why do sliced apples turn brown?",
    P: { q: 8.0, text: "Cutting breaks cells open, and an enzyme (polyphenol oxidase) makes compounds in the fruit react with oxygen, forming brown pigments. Lemon juice slows it." },
    Q: { q: 8.4, len: 40 },
    R: { q: 6.0, text: "That is a really interesting question that many people wonder about! When you slice an apple, you expose the inside of the fruit to the air. The air contains oxygen, and oxygen reacts with the apple. This process is called oxidation, and it is just like the way metal rusts. In short, the apple turns brown because of oxidation. To prevent it, you can try various methods." },
  },
  {
    prompt: "Roughly how many calories are in a medium apple?",
    P: { q: 7.6, text: "About 95 kcal for a medium apple (around 180 g), mostly from its natural sugars." },
    Q: { q: 7.7, len: 32 },
    R: { q: 7.0, text: "Apples are a healthy and delicious snack enjoyed all around the world. The number of calories in an apple can depend on several factors, including its size, its variety and how ripe it is. Generally speaking, a medium apple contains approximately 95 calories, although this may vary. Apples are also a good source of fibre, making them an excellent choice as part of a balanced diet. Enjoy!" },
  },
  {
    prompt: "In “Apple shares fell”, is Apple the fruit or the company?",
    P: { q: 7.8, text: "The company. “Shares fell” is stock-market language, and the capital A marks a name." },
    Q: { q: 8.1, len: 36 },
    R: { q: 6.6, text: "This is a great example of how words can have more than one meaning! The word “apple” can refer to the fruit that grows on trees, or to Apple Inc., the technology company. In the sentence “Apple shares fell”, the context suggests that it most likely refers to the company, because shares are traded on the stock market. However, without more context it is difficult to be completely certain." },
  },
];
const len = (a) => a.len ?? words(a.text);

const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const Q_K = 0.7; // logit per quality point
const LEN_K = 3; // logit per unit of ln(length ratio) at full bias
const POS_K = 0.8; // logit bonus for being shown first

/** P(model x preferred over y) on prompt p. Humans: quality only. */
function prefer(p, x, y, judge, bias, bothOrders) {
  const ax = p[x], ay = p[y];
  let z = Q_K * (ax.q - ay.q);
  if (!judge) return sigmoid(z);
  z += bias * LEN_K * Math.log(len(ax) / len(ay));
  if (bothOrders) return (sigmoid(z + POS_K) + sigmoid(z - POS_K)) / 2;
  // fixed order: whichever model comes first alphabetically is always shown first
  return sigmoid(z + (x < y ? POS_K : -POS_K));
}

/** Bradley-Terry ratings on the Elo scale (mean 1000) from expected pairwise wins. */
function ratings(judge, bias, bothOrders) {
  const ids = MODELS.map((m) => m.id);
  const win = ids.map((x) => ids.map((y) => (x === y ? 0 : PROMPTS.reduce((s, p) => s + prefer(p, x, y, judge, bias, bothOrders), 0))));
  let pi = ids.map(() => 1);
  for (let it = 0; it < 300; it++) {
    pi = pi.map((v, i) => {
      const W = win[i].reduce((s, w) => s + w, 0);
      const D = ids.reduce((s, _, j) => (j === i ? s : s + PROMPTS.length / (v + pi[j])), 0);
      return W / D;
    });
    const g = Math.exp(pi.reduce((s, v) => s + Math.log(v), 0) / pi.length);
    pi = pi.map((v) => v / g);
  }
  const elo = pi.map((v) => 1000 + 400 * Math.log10(v));
  const order = elo.map((e, i) => [e, i]).sort((a, b) => b[0] - a[0]).map((x) => x[1]);
  const rank = ids.map((_, i) => order.indexOf(i) + 1);
  const winPct = win.map((row) => row.reduce((s, w) => s + w, 0) / (PROMPTS.length * (ids.length - 1)));
  return { elo, rank, winPct };
}

const HUMAN = ratings(false, 0, true);

export function JudgeTab() {
  const narrow = useNarrow();
  const [bias, setBias] = useState(0.6);
  const [order, setOrder] = useState("both");
  const both = order === "both";
  const J = ratings(true, bias, both);
  const flipped = J.rank.some((r, i) => r !== HUMAN.rank[i]);
  const top = (R) => MODELS[R.rank.indexOf(1)];
  const tieWin = Math.round(sigmoid(bias * LEN_K * Math.LN2) * 100);

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: narrow ? 8 : 16, alignItems: "flex-end" }}>
        <div style={{ flex: "1 1 200px", minWidth: 0 }}>
          <Slider label="judge’s length bias" value={bias} min={0} max={1} step={0.05} onChange={setBias} color={C.violet}
            format={(v) => (v === 0 ? "none" : `2× longer wins ${tieWin}%`)} ariaLabel="Judge's bias towards longer answers" />
        </div>
        <div style={{ flex: "0 1 auto" }}>
          <Label style={{ marginBottom: 4 }}>answer order</Label>
          <Segmented ariaLabel="Order in which the judge sees each pair" value={order} onChange={setOrder}
            options={[{ value: "fixed", label: "One way" }, { value: "both", label: "Both ways" }]} />
        </div>
      </div>
      <Board J={J} />
      <Callout color={flipped ? C.violet : C.tech}>
        <span aria-live="polite">
          People rank <b style={{ color: top(HUMAN).color }}>{top(HUMAN).id}</b> first. {flipped
            ? <>The judge’s leaderboard differs{top(J).id !== top(HUMAN).id ? <>: it crowns <b style={{ color: top(J).color }}>{top(J).id}</b></> : ""}. {!both && bias < 0.25 ? "Here the answer order alone does it: P is always shown first." : "Same answers, different grader."}</>
            : <>So does the judge, at this setting.</>}
        </span>
      </Callout>
      <Example bias={bias} both={both} />
      <Caption>Illustrative: four prompts, three models, every pair compared. People judge quality only; the judge also likes length (and, with a fixed order, whichever answer it sees first). Win rates become ratings by a Bradley–Terry fit, the maths behind Elo-style leaderboards. “2× longer wins”: how often the judge picks the longer of two equally good answers.</Caption>
    </div>
  );
}

const E0 = 600, E1 = 1400;

function Board({ J }) {
  const [measureRef, width] = useElementWidth(480);
  const { ref: attachTip, on: tipOn, node: tipNode } = useTip();
  const W = Math.max(280, width);
  const narrow = W < 440;
  const labelW = narrow ? 0 : 128;
  const L = labelW + 8, Rm = 10;
  const x = (e) => L + ((Math.max(E0, Math.min(E1, e)) - E0) / (E1 - E0)) * (W - L - Rm);
  const rowH = narrow ? 50 : 38, top = 22;
  const H = top + MODELS.length * rowH + 22;
  const ticks = narrow ? [600, 1000, 1400] : [600, 800, 1000, 1200, 1400];
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div ref={attachTip} style={{ position: "relative" }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="img"
          aria-label={"Ratings. " + MODELS.map((m, i) => `${m.name}: people ${Math.round(HUMAN.elo[i])} (rank ${HUMAN.rank[i]}), judge ${Math.round(J.elo[i])} (rank ${J.rank[i]})`).join("; ")}>
          {W >= 420 && <text x={L} y={12} fontSize={11} fill={C.muted}>RATING (ELO SCALE)</text>}
          <g>
            <circle cx={W - 150} cy={8} r={4.5} fill={C.surface} stroke={C.ink2} strokeWidth={1.6} />
            <text x={W - 141} y={12} fontSize={11} fill={C.ink2}>people</text>
            <circle cx={W - 82} cy={8} r={4.5} fill={C.violet} />
            <text x={W - 73} y={12} fontSize={11} fill={C.ink2}>LLM judge</text>
          </g>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={top} y2={H - 20} stroke={C.line2} />
              <text x={x(t)} y={H - 5} fontSize={11} fill={C.muted} textAnchor={narrow && t === E0 ? "start" : t === E1 ? "end" : "middle"}>{t}</text>
            </g>
          ))}
          {MODELS.map((m, i) => {
            const y = top + i * rowH + (narrow ? 34 : rowH / 2);
            const h = x(HUMAN.elo[i]), j = x(J.elo[i]);
            const tip = `${m.name} (${m.note}): people ${Math.round(HUMAN.elo[i])}, #${HUMAN.rank[i]}, wins ${Math.round(HUMAN.winPct[i] * 100)}% · judge ${Math.round(J.elo[i])}, #${J.rank[i]}, wins ${Math.round(J.winPct[i] * 100)}%`;
            return (
              <g key={m.id} {...tipOn(tip)}>
                <rect x={0} y={y - (narrow ? 32 : rowH / 2)} width={W} height={rowH} fill="transparent" />
                <text x={narrow ? L : 0} y={narrow ? y - 14 : y + 4} fontSize={12} fill={C.ink} fontWeight={700}>
                  <tspan fill={m.color}>{m.name}</tspan>
                  <tspan fill={C.muted} fontWeight={400}>{`  #${HUMAN.rank[i]} → #${J.rank[i]}`}</tspan>
                </text>
                <line x1={h} x2={j} y1={y} y2={y} stroke={C.violet} strokeWidth={2} opacity={0.5} />
                <circle cx={h} cy={y} r={6} fill={C.surface} stroke={C.ink2} strokeWidth={1.8} />
                <circle cx={j} cy={y} r={6} fill={C.violet} />
              </g>
            );
          })}
        </svg>
        {tipNode}
      </div>
    </div>
  );
}

const STEPPER = { minWidth: 40, minHeight: 40, padding: "0 10px" };

function Example({ bias, both }) {
  const narrow = useNarrow();
  const [i, setI] = useState(0);
  const p = PROMPTS[i];
  const human = prefer(p, "P", "R", false, 0, true);
  const judge = prefer(p, "P", "R", true, bias, both);
  const pick = (v) => (v >= 0.5 ? { m: MODELS[0], v } : { m: MODELS[2], v: 1 - v });
  const h = pick(human), j = pick(judge);
  const box = (m, a) => (
    <div style={{ flex: "1 1 0", minWidth: 0, border: `1px solid ${C.line}`, borderTop: `3px solid ${m.color}`, borderRadius: 8, padding: "8px 10px", background: C.surface2 }}>
      <div className="caption" style={{ marginBottom: 4 }}><b style={{ color: C.ink }}>{m.name}</b> · {words(a.text)} words</div>
      <div style={{ fontSize: 13.5, lineHeight: 1.45, color: C.ink2 }}>{a.text}</div>
    </div>
  );
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
        <Button small variant="secondary" style={STEPPER} aria-label="Previous example" onClick={() => setI((i + PROMPTS.length - 1) % PROMPTS.length)}>◂</Button>
        <div style={{ flex: "1 1 auto", minWidth: 0, fontSize: 14, textAlign: "center" }}>
          <span className="label">Example {i + 1}/{PROMPTS.length} · </span><b>{p.prompt}</b>
        </div>
        <Button small variant="secondary" style={STEPPER} aria-label="Next example" onClick={() => setI((i + 1) % PROMPTS.length)}>▸</Button>
      </div>
      <div style={{ display: "flex", gap: 10, flexDirection: narrow ? "column" : "row" }}>
        {box(MODELS[0], p.P)}
        {box(MODELS[2], p.R)}
      </div>
      <div className="row" style={{ gap: 16, rowGap: 4, fontSize: 13.5 }}>
        <span>People prefer <b style={{ color: h.m.color }}>{h.m.id}</b> {Math.round(h.v * 100)}% of the time</span>
        <span>Judge prefers <b style={{ color: j.m.color }}>{j.m.id}</b> {Math.round(j.v * 100)}%</span>
      </div>
    </div>
  );
}

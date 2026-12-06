import { useEffect, useMemo, useState } from "react";
import { C, FONT } from "../../theme.js";
import { Term, Button, Caption, useTip } from "../../ui/index.js";
import { useReducedMotion, useTween, useElementWidth, useNarrow } from "../../lib/hooks.js";
import { dot, rng } from "../../lib/math.js";
import { pct, signed } from "./gen-hooks.js";

export const meta = {
  title: "One token at a time",
  lede: "Score every token in the vocabulary, pick one, append it, repeat — until the model picks “stop”.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>
        A language model never writes a whole answer at once. It runs one small loop, over and over:
        <b> feed</b> in everything so far, <b>score</b> every possible next token, <b>pick</b> one,
        <b> append</b> it, and go again. This is <Term k="autoregressive">autoregressive</Term> generation.
        It stops when the model picks a special <i>end-of-sequence</i> token.
      </p>
      <p>
        The scoring is simpler than it sounds. After all the layers, the last position holds one vector,{" "}
        <b>h</b>. The model takes a <Term k="dot product">dot product</Term> of h with every row of the{" "}
        <Term k="unembedding">unembedding</Term> matrix (one row per token in the vocabulary). Each result is a{" "}
        <Term k="logit">logit</Term>: a raw score that can be negative. <Term k="softmax">Softmax</Term> then
        turns the whole list into probabilities that add up to 100%.
      </p>
      <p>
        Why is “guess the next token” enough to get answers that look intelligent? Because doing it well
        across trillions of tokens of real text <i>forces</i> the model to learn whatever makes the guess
        possible: grammar to know a verb comes next, facts to finish “the capital of France is”, and reasoning
        patterns to continue a worked argument. Nothing is stored in a lookup table; it is all squeezed into the weights.
      </p>
      <p>
        The flip side: the model learns what <i>sounds</i> right, not what has been checked. When its weights hold no
        reliable answer it still produces the most plausible-looking continuation, fluent and confident. That is a{" "}
        <Term k="hallucination">hallucination</Term>, and sampling can only change which plausible guess comes out, not whether it is true.
      </p>
      <p className="aside">
        Numbers here are illustrative, with a vocabulary of about 50,000 tokens and an 8-number h (real
        models use thousands). We take the top token each time (greedy); the next step shows how
        sampling adds controlled randomness. Each step re-reads the whole sequence, which is why the KV cache
        (two steps on) matters.
      </p>
    </>
  );
}

// ---------------------------------------------------------------------------
// Data. Each step lists the five highest-scoring candidates plus one unlikely
// token (usually the fruit sense of "apple", pushed down by the context).
// Everything else in the vocabulary is lumped into one "others" row whose
// share is computed from REST_COUNT tokens at roughly REST_LOGIT each.
// ---------------------------------------------------------------------------
const PROMPT = "How fast is the new Apple chip?";
const EOS = "⟨end⟩";
const REST_COUNT = 50000;
const REST_LOGIT = -5.5;
const DIM = 8;
const STEPS = [
  { top: [["The", 7.4], ["It", 6.9], ["Apple's", 6.1], ["About", 4.6], ["Very", 3.8]], odd: ["banana", -2.1] },
  { top: [["new", 7.8], ["chip", 6.2], ["latest", 5.9], ["Apple", 5.1], ["answer", 3.3]], odd: ["purple", -1.6] },
  { top: [["chip", 8.6], ["processor", 6.9], ["model", 5.4], ["design", 4.2], ["silicon", 3.9]], odd: ["pie", -3.0] },
  { top: [["is", 8.1], ["runs", 6.8], ["delivers", 5.6], ["was", 4.9], ["feels", 3.7]], odd: ["peel", -1.2] },
  { top: [["remarkably", 6.9], ["very", 6.5], ["much", 5.6], ["noticeably", 5.0], ["extremely", 4.7]], odd: ["juicy", -2.6] },
  { top: [["fast", 8.9], ["quick", 6.7], ["efficient", 6.0], ["powerful", 5.6], ["snappy", 4.1]], odd: ["ripe", -3.4] },
  { top: [[".", 8.2], [",", 6.1], ["and", 5.9], ["for", 4.4], ["—", 3.6]], odd: ["crunchy", -1.9] },
  { top: [[EOS, 9.0], ["It", 5.3], ["In", 4.5], ["Overall", 4.1], ["The", 3.9]], odd: ["orchard", -0.5] },
];
const BEATS = [
  { k: "feed", d: "run the sequence through the model" },
  { k: "score", d: "h · every unembedding row = logits" },
  { k: "softmax", d: "logits → probabilities" },
  { k: "pick", d: "take one, append it, loop" },
];

/** Build h and unembedding rows so that h · row equals each target logit exactly. */
function buildStep(s, i) {
  const r = rng(101 + i * 17);
  const rand = () => r() * 2 - 1;
  const h = Array.from({ length: DIM }, rand);
  const hh = dot(h, h);
  const rows = [...s.top, s.odd].map(([tok, logit], j) => {
    const base = Array.from({ length: DIM }, () => rand() * 1.4);
    const k = (logit - dot(h, base)) / hh;
    const row = base.map((v, d) => v + k * h[d]);
    return { tok, logit: dot(h, row), row, odd: j === s.top.length };
  });
  const m = Math.max(...rows.map((x) => x.logit));
  const w = rows.map((x) => Math.exp(x.logit - m));
  const restW = REST_COUNT * Math.exp(REST_LOGIT - m);
  const Z = w.reduce((a, b) => a + b, 0) + restW;
  rows.forEach((x, j) => { x.p = w[j] / Z; });
  return { h, rows, restP: restW / Z, pick: rows[0].tok };
}

const show = (t) => (t === "." || t === "," ? `“${t}”` : t);
const join = (toks) => toks.map((t, i) => ((i === 0 || /^[.,]/.test(t)) ? t : " " + t)).join("");

export function Visual() {
  const steps = useMemo(() => STEPS.map(buildStep), []);
  const [st, setSt] = useState({ i: 0, beat: 0 });
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const phone = useNarrow();
  const done = st.i >= steps.length;

  const nextState = (s) => (s.beat < 3 ? { i: s.i, beat: s.beat + 1 } : { i: s.i + 1, beat: 0 });
  const advance = () => { if (!done) setSt(nextState(st)); };

  useEffect(() => {
    if (!playing) return;
    if (done) { const id = setTimeout(() => setPlaying(false), 0); return () => clearTimeout(id); }
    const id = setTimeout(() => setSt(nextState(st)), [900, 1400, 1400, 1100][st.beat]);
    return () => clearTimeout(id);
  }, [playing, st, done]);

  const emitted = steps.slice(0, st.i).map((s) => s.pick);
  const cur = done ? null : steps[st.i];
  const shown = cur && st.beat === 3 ? [...emitted, cur.pick] : emitted;

  return (
    <div className="stack" style={{ gap: 12 }}>
      {/* the running text: prompt + answer so far */}
      <div style={{ background: C.surface2, border: `1px solid ${C.line}`, borderRadius: 8, padding: "10px 12px" }}>
        <div className="label" style={{ marginBottom: 4 }}>sequence so far</div>
        <div style={{ fontFamily: FONT.serif, fontSize: 17, lineHeight: 1.5, minHeight: 52 }}>
          <span style={{ color: C.ink2 }}>{PROMPT} </span>
          {shown.map((t, j) => {
            const fresh = cur && st.beat === 3 && j === shown.length - 1;
            const isEos = t === EOS;
            return (
              <span key={j}>
                {j > 0 && !/^[.,]/.test(t) ? " " : ""}
                <span style={{
                  color: C.ink, fontWeight: fresh ? 700 : 500, borderRadius: 3,
                  background: fresh ? C.amberTint : "transparent",
                  boxShadow: fresh ? `0 0 0 1.5px ${C.amber}` : "none", padding: fresh ? "0 3px" : 0, marginLeft: fresh ? 3 : 0,
                  fontFamily: isEos ? FONT.mono : undefined, fontSize: isEos ? 13 : undefined,
                  transition: "background 0.3s",
                }}>{t}</span>
              </span>
            );
          })}
          {!done && st.beat < 3 && (
            <span aria-hidden style={{ display: "inline-block", width: 9, height: 18, marginLeft: 4, verticalAlign: "-3px",
              background: C.amber, animation: reduced ? "none" : "blink 1s steps(2) infinite" }} />
          )}
        </div>
        {done && <div className="caption" style={{ color: C.ink2, marginTop: 4 }}>✓ the model picked the end-of-sequence token, so generation stops.</div>}
      </div>

      <BeatRail beat={done ? 4 : st.beat} stepNo={Math.min(st.i + 1, steps.length)} total={steps.length} />

      {cur ? <ScoreChart key={st.i} step={cur} beat={st.beat} context={join(emitted)} /> : <DoneCard words={join(emitted.slice(0, -1))} n={steps.length} />}

      <div className="row">
        <Button onClick={() => { setPlaying(false); advance(); }} disabled={done} style={{ flex: "1 1 110px" }}>
          {st.beat < 3 ? "Step ▸" : "Next token ▸"}
        </Button>
        <Button variant="secondary" onClick={() => setPlaying((p) => !p)} disabled={done}>{playing ? "⏸ Pause" : "▶ Play"}</Button>
        <Button variant="secondary" aria-label="Restart" title="Restart" style={phone ? { minWidth: 46, paddingLeft: 12, paddingRight: 12 } : undefined}
          onClick={() => { setSt({ i: 0, beat: 0 }); setPlaying(false); }}>{phone ? "↻" : "↻ Restart"}</Button>
      </div>
    </div>
  );
}

function BeatRail({ beat, stepNo, total }) {
  const narrow = useNarrow();
  return (
    <div>
      <div style={{ display: "flex", alignItems: "stretch", gap: 4 }}>
        {BEATS.map((b, i) => {
          const on = beat === i;
          const past = beat > i;
          return (
            <div key={b.k} style={{ flex: 1, minWidth: 0, display: "flex", alignItems: "center", gap: narrow ? 3 : 4 }}>
              <div style={{
                flex: 1, minWidth: 0, borderRadius: 6, padding: narrow ? "6px 2px" : "5px 6px", textAlign: "center",
                border: `1px solid ${on ? C.amber : C.line}`, background: on ? C.amberTint : past ? C.surface2 : "transparent",
                transition: "background 0.25s, border-color 0.25s",
              }}>
                <div style={{ fontFamily: FONT.mono, fontSize: 11, fontWeight: on ? 700 : 500, color: on || past ? C.ink : C.muted, textTransform: "uppercase", letterSpacing: narrow ? 0 : "0.05em", whiteSpace: "nowrap" }}>
                  {b.k}
                </div>
              </div>
              <span aria-hidden style={{ color: C.muted, fontSize: 12 }}>{i < 3 ? "→" : "↻"}</span>
            </div>
          );
        })}
      </div>
      <div className="caption" style={{ marginTop: 5, display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
        <span style={{ color: C.ink2 }}>{beat < 4 ? BEATS[beat].d : "loop finished"}</span>
        <span>token {stepNo} of {total}</span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// The scoring chart: h on top, one unembedding row per candidate, then the
// logit (zero baseline, can be negative) and the softmax probability.
// ---------------------------------------------------------------------------
const LMIN = -4, LMAX = 10;

function ScoreChart({ step, beat, context }) {
  const [measure, W] = useElementWidth(600);
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const hT = useTween(1, 6);
  const lT = useTween(beat >= 1 ? 1 : 0, 7);
  const pT = useTween(beat >= 2 ? 1 : 0, 7);
  const narrow = W < 500;

  const rowH = narrow ? 26 : 28;
  const labelW = narrow ? 84 : 92;
  const cellW = narrow ? 6 : 9;
  const stripW = DIM * cellW;
  const gap = narrow ? 10 : 16;
  const numW = 44;
  const colX = labelW + stripW + gap + 10;
  const avail = W - colX;
  const colW = narrow ? avail : (avail - gap) / 2;
  const barW = colW - numW;
  const logitX = colX, probX = narrow ? colX : colX + colW + gap;

  const headH = 68;
  const rows = step.rows;
  const sepY = headH + 5 * rowH + 8;
  const H = sepY + 2 * rowH + 14;
  const rowY = (j) => (j < 5 ? headH + j * rowH : sepY + 6 + (j - 5) * rowH);
  const othersY = sepY + 6 + rowH;

  const maxAbs = Math.max(...rows.flatMap((r) => r.row.map(Math.abs)));
  const hMax = Math.max(...step.h.map(Math.abs));
  const xL = (v) => logitX + ((v - LMIN) / (LMAX - LMIN)) * barW;
  const zeroX = xL(0);
  const pMax = Math.max(...rows.map((r) => r.p));
  const xP = (p) => (p / pMax) * barW;

  // narrow: one column that shows logits during "score", probabilities after
  const showLogit = !narrow || beat === 1 || beat === 0;
  const showProb = !narrow || beat >= 2;

  const strip = (vals, x, yMid, color, opacity, max = maxAbs) => vals.map((v, d) => {
    const hgt = Math.max(1.5, Math.sqrt(Math.abs(v) / max) * (rowH / 2 - 2));
    return <rect key={d} x={x + d * cellW + 1} width={cellW - 2} y={v >= 0 ? yMid - hgt : yMid} height={hgt} rx={1} fill={color} opacity={opacity} />;
  });

  return (
    <div ref={measure} style={{ position: "relative", width: "100%", minWidth: 0, contain: "inline-size" }}>
      <div ref={tipEl} style={{ position: "relative" }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block", overflow: "visible" }} role="img"
          aria-label={`Scores for the next token after "${context || "the prompt"}"`}>
          {/* column headers */}
          {showLogit && <text x={logitX} y={12} fontSize={11} fill={beat >= 1 ? C.ink2 : C.muted}>logit = h · row</text>}
          {showProb && <text x={probX} y={12} fontSize={11} fill={beat >= 2 ? C.ink2 : C.muted}>{narrow && W >= 340 ? "probability (softmax)" : "probability"}</text>}

          {/* h: the final hidden vector */}
          <g opacity={hT}>
            <rect x={labelW - 6} y={20} width={stripW + 12} height={rowH - 2} rx={5} fill={C.amberTint} stroke={C.amber} strokeWidth={1} />
            {strip(step.h, labelW, 20 + (rowH - 2) / 2, C.amber, 1, hMax)}
            <text x={labelW - 12} y={20 + rowH / 2 + 2} fontSize={11.5} fill={C.ink} textAnchor="end" fontWeight={700}>h</text>
          </g>
          {!narrow && beat === 0 && (
            <text x={colX} y={20 + rowH / 2 + 2} fontSize={11} fill={C.ink2}>
              ← last position’s vector after every layer
            </text>
          )}
          {/* zero baseline for logits */}
          {showLogit && <>
            <line x1={zeroX} x2={zeroX} y1={headH - 6} y2={sepY + 6 + rowH} stroke={C.line} strokeWidth={1} />
            <text x={zeroX} y={headH - 9} fontSize={11} fill={C.muted} textAnchor="middle">0</text>
          </>}
          <text x={labelW + stripW / 2} y={headH - 9} fontSize={11} fill={C.muted} textAnchor="middle">{narrow ? "rows" : "unembed rows"}</text>

          {/* separator before the unlikely token */}
          <line x1={0} x2={W} y1={sepY} y2={sepY} stroke={C.line2} strokeDasharray="3 4" />

          {rows.map((r, j) => {
            const y = rowY(j);
            const mid = y + rowH / 2;
            const picked = beat === 3 && j === 0;
            const lv = r.logit * lT;
            const tipText = `${show(r.tok)} · logit ${signed(r.logit, 2)} · p ${pct(r.p)}`;
            return (
              <g key={r.tok + j} {...tipOn(tipText)}>
                <rect x={0} y={y + 1} width={W} height={rowH - 2} rx={5} fill={picked ? C.amberTint : "transparent"} />
                <text x={labelW - 12} y={mid + 4} fontSize={narrow ? 11.5 : 12.5} textAnchor="end"
                  fill={r.odd ? C.muted : C.ink} fontWeight={j === 0 ? 700 : 400}>
                  {show(r.tok)}
                </text>
                <line x1={labelW} x2={labelW + stripW} y1={mid} y2={mid} stroke={C.line2} />
                {strip(r.row, labelW, mid, beat === 1 ? C.ink2 : C.muted, beat === 1 ? 0.9 : 0.55)}
                {showLogit && <>
                  <rect x={Math.min(zeroX, xL(lv))} y={mid - 6} height={12} width={Math.abs(xL(lv) - zeroX)} rx={3}
                    fill={r.odd ? C.muted : C.tech} opacity={lT < 0.02 ? 0 : 1} />
                  <text x={logitX + barW + numW - 4} y={mid + 4} fontSize={11} textAnchor="end" fill={lT > 0.5 ? C.ink2 : "transparent"}>
                    {signed(r.logit, 1)}
                  </text>
                </>}
                {showProb && <>
                  <rect x={probX} y={mid - 6} height={12} width={Math.max(0, xP(r.p) * pT)} rx={3}
                    fill={r.odd ? C.muted : C.apple} opacity={pT < 0.02 ? 0 : 1} />
                  {!narrow || beat >= 2 ? (
                    <text x={probX + barW + numW - 4} y={mid + 4} fontSize={11} textAnchor="end" fill={pT > 0.5 ? C.ink : "transparent"} fontWeight={j === 0 ? 700 : 400}>
                      {pct(r.p)}
                    </text>
                  ) : null}
                </>}
                {picked && <text x={probX + 8} y={mid + 4} fontSize={11} fontWeight={700} fill={C.onAccent}>✓ pick</text>}
                <rect x={0} y={y} width={W} height={rowH} fill="transparent" />
              </g>
            );
          })}

          {/* everything else in the vocabulary */}
          <g {...tipOn(`${REST_COUNT.toLocaleString("en-GB")} other tokens · ~${signed(REST_LOGIT)} each · ${pct(step.restP)} in total`)}>
            <text x={labelW - 12} y={othersY + rowH / 2 + 4} fontSize={11.5} textAnchor="end" fill={C.muted}>50k others</text>
            <text x={labelW + stripW / 2} y={othersY + rowH / 2 + 4} fontSize={11} textAnchor="middle" fill={C.muted}>⋮</text>
            {showLogit && (
              <text x={zeroX - 6} y={othersY + rowH / 2 + 4} fontSize={11} textAnchor="end" fill={lT > 0.5 ? C.muted : "transparent"}>
                {narrow ? "≈ " : "each ≈ "}{signed(REST_LOGIT)}
              </text>
            )}
            {showProb && <>
              <rect x={probX} y={othersY + rowH / 2 - 6} height={12} width={Math.max(0, xP(step.restP) * pT)} rx={3} fill={C.muted} opacity={pT < 0.02 ? 0 : 0.6} />
              <text x={probX + barW + numW - 4} y={othersY + rowH / 2 + 4} fontSize={11} textAnchor="end" fill={pT > 0.5 ? C.ink2 : "transparent"}>{pct(step.restP)}</text>
            </>}
            <rect x={0} y={othersY} width={W} height={rowH} fill="transparent" />
          </g>
        </svg>
        {tipNode}
      </div>
      <Caption style={{ marginTop: 6 }}>
        {[
          "The model reads the prompt plus the answer so far. Only the last position’s vector, h, is needed to predict the next token.",
          "Each logit is h · (that token’s row). Rows pointing the same way as h score high; the fruit-sense token scores below zero.",
          "Softmax: p = e^logit ÷ (sum of e^logit over all 50k tokens). The gaps between logits become ratios of probability.",
          "Greedy pick: the top token is appended to the sequence, and the loop starts again with one more token of context.",
        ][beat]}
      </Caption>
    </div>
  );
}

function DoneCard({ words, n }) {
  return (
    <div className="callout" style={{ "--callout": C.amber }}>
      <b>{n} trips round the loop</b> produced “{words}” and then the end-of-sequence token. Every word came
      from the same four beats: feed, score, softmax, pick. Press <b>Restart</b> to watch again.
    </div>
  );
}

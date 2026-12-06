import { useMemo, useState } from "react";
import { C, FONT } from "../../theme.js";
import { Term, Button, Slider, Segmented, Legend, useTip } from "../../ui/index.js";
import { useAnimationFrame, useReducedMotion, useElementWidth, useNarrow } from "../../lib/hooks.js";
import { softmax, weightedPick, rng } from "../../lib/math.js";
import { pct, signed } from "./gen-hooks.js";

export const meta = {
  title: "Choosing the next token",
  lede: "The model gives a probability for every token. Temperature and top-p decide how adventurous the pick is.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>
        The model has scored candidates for “The Apple chip is ___”. It doesn’t have to take the top one:
        the next token is a <b>weighted random draw</b>. Two dials shape that draw, and they run in a fixed order.
      </p>
      <p>
        <b>1. <Term k="temperature">Temperature</Term></b> divides every <Term k="logit">logit</Term> before
        softmax. Below 1 the leader pulls ahead (more predictable); above 1 the curve flattens and odd words
        get a real chance. At 0 the model is <i>greedy</i>: it always takes the top token.
      </p>
      <p>
        <b>2. <Term k="top-p">Top-p</Term></b> then keeps only the smallest set of top tokens whose
        probabilities add up to at least p, throws the long tail away, and <b>renormalises</b> the survivors so
        they sum to 100% again. <Term def="Keep only the k highest-probability tokens. A cruder fence than top-p, because it ignores how confident the model is.">Top-k</Term> is
        a blunter cousin: keep the best k, whatever their share. <b>3.</b> Finally one token is drawn.
      </p>
      <p>
        Notice what never changes: the <b>ranking</b>. Neither dial can make “edible” beat “fast”; they only decide
        how much the runners-up get. Press <b>Sample 20</b> a few times to see the randomness for yourself.
      </p>
      <p className="aside">
        Logits are illustrative. Common implementations apply top-k before top-p (as here), and chat systems often use temperatures around
        0.7–1.0 with p around 0.9–0.95. Low temperature suits code and facts; higher suits brainstorming.
      </p>
    </>
  );
}

const PROMPT = "The Apple chip is";
const TOKENS = [
  { tok: "fast", logit: 3.0 },
  { tok: "powerful", logit: 2.3 },
  { tok: "efficient", logit: 1.6 },
  { tok: "quick", logit: 1.0 },
  { tok: "blazing", logit: 0.3 },
  { tok: "snappy", logit: -0.4 },
  { tok: "magical", logit: -1.2 },
  { tok: "edible", logit: -2.2, note: "fruit sense" },
];
const N_DRAWS = 20;
const T_TICKS = ["0 greedy", "1", "2 wild"];
const P_TICKS = ["0.05", "0.5", "1 off"];

/** temperature -> top-k -> top-p -> renormalise. Returns every intermediate. */
function pipeline(T, topP, topK) {
  const logits = TOKENS.map((t) => t.logit);
  const afterT = T === 0 ? logits.map((_, i) => (i === 0 ? 1 : 0)) : softmax(logits, T);
  // top-k: keep the k best, renormalise
  const k = topK || TOKENS.length;
  const kSum = afterT.slice(0, k).reduce((a, b) => a + b, 0);
  const afterK = afterT.map((p, i) => (i < k ? p / kSum : 0));
  // top-p: smallest prefix whose (renormalised) mass reaches p; always keep at least one
  let cum = 0, nKeep = 0;
  const cumAt = [];
  for (let i = 0; i < TOKENS.length; i++) {
    cum += afterK[i];
    cumAt.push(cum);
  }
  for (let i = 0; i < k; i++) { nKeep = i + 1; if (cumAt[i] >= topP - 1e-9) break; }
  const keptSum = afterK.slice(0, nKeep).reduce((a, b) => a + b, 0);
  const final = afterK.map((p, i) => (i < nKeep ? p / keptSum : 0));
  const by = topK && nKeep === k ? "top-k" : "top-p";
  return { afterT, final, nKeep, cumAt, keptMass: afterT.slice(0, nKeep).reduce((a, b) => a + b, 0), by };
}

export function Visual() {
  const [T, setT] = useState(1);
  const [topP, setTopP] = useState(0.9);
  const [topK, setTopK] = useState(0);
  const [run, setRun] = useState(null); // { seed, draws: [index] }
  const [shown, setShown] = useState(0);
  const [seed, setSeed] = useState(1);
  const reduced = useReducedMotion();
  const [measure, W] = useElementWidth(600);
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const narrow = W < 460;
  const phone = useNarrow();

  const res = useMemo(() => pipeline(T, topP, topK), [T, topP, topK]);

  // any change to the dials makes the old tally stale
  const change = (setter) => (v) => { setter(v); setRun(null); setShown(0); };
  const sample = () => {
    const r = rng(seed * 7919);
    const draws = Array.from({ length: N_DRAWS }, () => weightedPick(res.final, r));
    setRun({ seed, draws });
    setSeed(seed + 1);
    setShown(reduced ? N_DRAWS : 0);
  };
  const animating = !!run && shown < N_DRAWS;
  useAnimationFrame((_, elapsed) => {
    const n = Math.min(N_DRAWS, Math.floor(elapsed / 0.075) + 1);
    if (n !== shown) setShown(n);
  }, animating && !reduced);

  const counts = TOKENS.map((_, i) => (run ? run.draws.slice(0, shown).filter((d) => d === i).length : 0));
  const latest = run && shown > 0 ? run.draws[shown - 1] : -1;

  const cols = narrow ? "70px 1fr 40px 64px" : "86px 1fr 92px 96px";
  const colGap = narrow ? 6 : 10;
  const cutLabel = res.nKeep === TOKENS.length
    ? null
    : T === 0 ? "greedy: only the top token survives" : res.by === "top-k"
      ? `top-k cut: keep the best ${topK}`
      : narrow
        ? `top-p: ${res.nKeep} hold ${pct(res.cumAt[res.nKeep - 1])} ≥ ${topP.toFixed(2)}`
        : `top-p cut: these ${res.nKeep} hold ${pct(res.cumAt[res.nKeep - 1])} ≥ p = ${topP.toFixed(2)}`;

  const sliders = (
    <>
      <div className="row" style={{ gap: phone ? 6 : 16, alignItems: "flex-start" }}>
        <div style={{ flex: "1 1 200px" }}>
          <Slider label="1 · temperature" value={T} min={0} max={2} step={0.05} onChange={change(setT)} color={C.amber}
            format={(v) => (v === 0 ? "0 (greedy)" : v.toFixed(2))} ticks={T_TICKS} />
        </div>
        <div style={{ flex: "1 1 200px" }}>
          <Slider label="2 · top-p" value={topP} min={0.05} max={1} step={0.01} onChange={change(setTopP)} color={C.violet}
            format={(v) => (v >= 1 ? "1.00 (off)" : v.toFixed(2))} ticks={P_TICKS} />
        </div>
      </div>
    </>
  );
  const legend = <Legend items={[{ label: "after temperature", color: C.muted }, { label: "final (renormalised)", color: C.apple }]} />;
  const topk = (
    <>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div className="row" style={{ gap: 8 }}>
          <span className="label">top-k</span>
          <Segmented ariaLabel="top-k" value={topK} onChange={change(setTopK)}
            options={[{ value: 0, label: "off" }, { value: 5, label: "k = 5" }, { value: 3, label: "k = 3" }]} />
        </div>
        {!phone && legend}
      </div>

    </>
  );
  const dist = (
    <>
      {/* the distribution */}
      <div ref={measure} style={{ width: "100%", minWidth: 0, contain: "inline-size" }}>
        <div ref={tipEl} style={{ position: "relative" }}>
          <div style={{ display: "grid", gridTemplateColumns: cols, columnGap: colGap, alignItems: "end", marginBottom: 4 }} className="caption">
            <span style={{ textAlign: "right" }}>token</span>
            <span>{narrow ? "probability" : "probability (0–100%)"}</span>
            <span style={{ textAlign: "right" }}>final</span>
            <span>{narrow ? "draws" : `draws of ${N_DRAWS}`}</span>
          </div>
          {TOKENS.map((t, i) => {
            const kept = i < res.nKeep;
            const flash = i === latest && animating;
            const tipText = <>{t.tok} · logit {signed(t.logit)} · after T {pct(res.afterT[i])} · {kept ? <>final <b>{pct(res.final[i])}</b></> : "✗ cut"}{run ? ` · drawn ${counts[i]}×` : ""}</>;
            return (
              <div key={t.tok}>
                {i === res.nKeep && cutLabel && (
                  <div style={{ position: "relative", height: 22, margin: "2px 0" }}>
                    <div style={{ position: "absolute", left: 0, right: 0, top: 10, borderTop: `2px dashed ${C.violet}` }} />
                    <span className="caption" style={{ position: "absolute", left: narrow ? 0 : 96, top: 0, background: C.surface, padding: "0 6px", color: C.ink, fontWeight: 600, whiteSpace: "nowrap", maxWidth: "100%", overflow: "hidden", textOverflow: "ellipsis" }}>
                      ✂ {cutLabel}
                    </span>
                  </div>
                )}
                <div {...tipOn(tipText)} style={{
                  display: "grid", gridTemplateColumns: cols, columnGap: colGap, alignItems: "center", height: 28,
                  borderRadius: 6, background: flash ? C.amberTint : "transparent", transition: "background 0.15s",
                }}>
                  <span style={{ textAlign: "right", fontFamily: FONT.mono, fontSize: narrow ? 12 : 13, color: kept ? C.ink : C.muted, fontWeight: i === 0 ? 700 : 400, whiteSpace: "nowrap" }}>
                    {t.tok}
                  </span>
                  <div style={{ position: "relative", height: 18 }}>
                    {[0.25, 0.5, 0.75].map((g) => <div key={g} style={{ position: "absolute", left: `${g * 100}%`, top: 0, bottom: 0, borderLeft: `1px solid ${C.line2}` }} />)}
                    <div style={{ position: "absolute", left: 0, top: 0, height: 18, borderRadius: 4, background: C.surface2, border: `1px solid ${C.muted}`, width: `${res.afterT[i] * 100}%`, display: res.afterT[i] > 0.0005 ? "block" : "none", minWidth: 2, transition: "width 0.3s" }} />
                    <div style={{ position: "absolute", left: 0, top: 4, height: 10, borderRadius: 3, background: C.apple, width: `${res.final[i] * 100}%`, transition: "width 0.3s" }} />
                    {t.note && !narrow && <span className="caption" style={{ position: "absolute", right: 2, top: 1 }}>{t.note}</span>}
                  </div>
                  <span style={{ textAlign: "right", fontFamily: FONT.mono, fontSize: 12, color: kept ? C.ink : C.muted, whiteSpace: "nowrap" }}>
                    {kept ? <b>{pct(res.final[i])}</b> : "✗ cut"}
                  </span>
                  <Tally n={counts[i]} narrow={narrow} active={!!run} />
                </div>
              </div>
            );
          })}
          {tipNode}
        </div>
      </div>

    </>
  );
  const samp = (
    <>
      <div className="row">
        <Button onClick={sample} disabled={animating}>Sample {N_DRAWS} ▸</Button>
        <span className="caption" style={{ flex: "1 1 180px" }}>
          {run
            ? <>run {run.seed}: {TOKENS.map((t, i) => (counts[i] ? `${t.tok} ${counts[i]}` : null)).filter(Boolean).join(" · ")}</>
            : <>Draw {N_DRAWS} tokens from the final (red) distribution.</>}
        </span>
      </div>
    </>
  );

  return (
    <div className="stack" style={{ gap: 14 }}>
      <div style={{ fontFamily: FONT.serif, fontSize: 18, color: C.ink }}>
        {PROMPT}{" "}
        <span style={{ display: "inline-block", minWidth: 70, borderBottom: `2px solid ${C.amber}`, fontWeight: 700, textAlign: "center", padding: "0 6px" }}>
          {latest >= 0 ? TOKENS[latest].tok : "___"}
        </span>
      </div>

      {sliders}
      {phone ? <>{legend}{dist}{samp}{topk}</> : <>{topk}{dist}{samp}</>}
      {run && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }} aria-label="draw sequence">
          {run.draws.slice(0, shown).map((d, j) => (
            <span key={j} style={{
              fontFamily: FONT.mono, fontSize: 11, padding: "1px 6px", borderRadius: 4,
              background: j === shown - 1 && animating ? C.amberTint : C.surface2, border: `1px solid ${j === shown - 1 && animating ? C.amber : C.line2}`, color: C.ink2,
            }}>{TOKENS[d].tok}</span>
          ))}
        </div>
      )}
      <div className="caption">
        {T === 0
          ? "Temperature 0: greedy decoding. All probability sits on the top token, so every draw is the same."
          : `logits ÷ ${T.toFixed(2)} → softmax${topK ? ` → keep top ${topK}` : ""} → top-p ${topP >= 1 ? "(off)" : topP.toFixed(2)} → renormalise → draw. ${res.nKeep} of ${TOKENS.length} tokens survive.`}
      </div>
    </div>
  );
}

function Tally({ n, narrow, active }) {
  // phones: tally marks in rows of ten (2 × 10 grid) so 20 draws fit a narrow column
  const marks = narrow
    ? <div style={{ display: "grid", gridTemplateColumns: "repeat(10, 2px)", gridAutoRows: 6, gap: "2px 1px", height: 14, alignContent: "center", flexShrink: 0 }}>
      {Array.from({ length: n }, (_, j) => <span key={j} style={{ background: C.ink2, borderRadius: 1 }} />)}
    </div>
    : <div style={{ display: "flex", gap: 1, height: 14, alignItems: "stretch", flexShrink: 0 }}>
      {Array.from({ length: n }, (_, j) => <span key={j} style={{ width: 3, background: C.ink2, borderRadius: 1 }} />)}
    </div>;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 5, minWidth: 0 }}>
      {marks}
      <span style={{ fontFamily: FONT.mono, fontSize: 11, color: n ? C.ink : C.muted }}>{active ? n : ""}</span>
    </div>
  );
}

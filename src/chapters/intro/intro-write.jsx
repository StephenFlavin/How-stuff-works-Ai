// Tab 2: the generation loop. Score the candidates, pick one, append, repeat.
import { useRef, useState } from "react";
import { C, FONT } from "../../theme.js";
import { Button, Segmented, Caption, Label, Legend } from "../../ui/index.js";
import { rng, weightedPick } from "../../lib/math.js";
import { useAnimationFrame, useReducedMotion } from "../../lib/hooks.js";
import { PATHS, END, QUESTION, nextPos } from "./intro-data.js";
import { pct } from "./intro-guess.jsx";

const TICK = 0.55; // seconds per token while playing
const SPACE = "␣";

/** Choose a candidate at one step: greedy takes the first, sampling draws from the shown candidates. */
function choose(step, mode, seed, n) {
  if (mode === "greedy") return { ci: 0, u: null };
  const u = rng(seed * 7919 + n * 31 + 1)();
  return { ci: weightedPick(step.map((c) => c[1]), () => u), u };
}

function advance(state, mode, seed) {
  const [path, idx] = state.pos;
  const step = PATHS[path][idx];
  const { ci, u } = choose(step, mode, seed, state.seq.length);
  const cand = step[ci];
  return { pos: nextPos(path, idx, cand), seq: [...state.seq, { tok: cand[0], p: cand[1], ci, u, total: step.reduce((s, c) => s + c[1], 0) }] };
}

const START = { pos: ["A", 0], seq: [] };

export function WriteTab() {
  const reduced = useReducedMotion();
  const [mode, setMode] = useState("greedy");
  const [seed, setSeed] = useState(1);
  const [st, setSt] = useState(START);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);
  const last = st.seq[st.seq.length - 1];
  const done = last?.tok === END;

  const stepOnce = () => setSt((s) => (s.seq.at(-1)?.tok === END ? s : advance(s, mode, seed)));
  const runToEnd = () => {
    let s = st;
    while (s.seq.at(-1)?.tok !== END && s.seq.length < 80) s = advance(s, mode, seed);
    setSt(s);
  };
  useAnimationFrame((dt) => {
    acc.current += dt;
    if (acc.current < TICK) return;
    acc.current = 0;
    const s = advance(st, mode, seed);
    setSt(s);
    if (s.seq.at(-1).tok === END) setPlaying(false);
  }, playing && !done);

  const play = () => {
    if (playing) { setPlaying(false); return; }
    if (reduced) { runToEnd(); return; }
    acc.current = TICK; // first token straight away
    setPlaying(true);
  };
  const reset = (m = mode) => {
    setPlaying(false);
    setSt(START);
    if (m === "sample") setSeed((x) => x + 1);
  };

  const cur = done ? null : PATHS[st.pos[0]][st.pos[1]];
  const curTotal = cur ? cur.reduce((s, c) => s + c[1], 0) : 0;
  const answerText = st.seq.filter((t) => t.tok !== END).map((t) => t.tok).join("");

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: 8 }}>
        <Label>pick</Label>
        <Segmented ariaLabel="How to pick each token" value={mode} onChange={(m) => { setMode(m); reset(m); }}
          options={[{ value: "greedy", label: "Most likely" }, { value: "sample", label: "Sample" }]} />
      </div>

      <div style={{ borderRadius: 8, border: `1px solid ${C.line}`, background: C.surface2, padding: "10px 12px" }}>
        <div style={{ display: "flex", justifyContent: "flex-end", marginBottom: 8 }}>
          <span style={{ background: C.raised, border: `1px solid ${C.line}`, borderRadius: "12px 12px 2px 12px", padding: "6px 11px", fontSize: 15, maxWidth: "85%" }}>
            Which <b style={{ color: C.apple }}>apple</b> is best for a pie?
          </span>
        </div>
        <div aria-live="polite" aria-label={`Answer so far: ${answerText || "empty"}`} style={{ fontSize: 15, lineHeight: 1.9, minHeight: 58 }}>
          {st.seq.length === 0 && <span className="caption">The answer appears here, one token at a time.</span>}
          {st.seq.map((t, k) => {
            const isLast = k === st.seq.length - 1;
            if (t.tok === END) return <span key={k} style={{ fontFamily: FONT.mono, fontSize: 11.5, color: C.muted, border: `1px solid ${C.line}`, borderRadius: 4, padding: "1px 5px", marginLeft: 4 }}>{END}</span>;
            return (
              <span key={k} style={{ background: isLast ? C.appleTint : k % 2 ? C.violetTint : "transparent", boxShadow: isLast ? `inset 0 -2px 0 ${C.apple}` : "none", borderRadius: 3, whiteSpace: "pre-wrap" }}>{t.tok}</span>
            );
          })}
          {!done && <span aria-hidden="true" style={{ display: "inline-block", width: 2, height: "1.05em", background: C.apple, verticalAlign: "text-bottom", marginLeft: 1 }} />}
        </div>
      </div>

      <div style={{ minHeight: 40 }}>
        <Caption style={{ color: C.ink2 }}>
          {!last && "Press Next token. Each press is one full pass through the model."}
          {last && !done && <PickNote t={last} mode={mode} />}
          {done && <>Finished: the model picked the end-of-text token. {st.seq.length} tokens, so {st.seq.length} passes through the model. {mode === "sample" ? "Reset for another roll of the dice." : "Most likely gives the same answer every time; try Sample."}</>}
        </Caption>
      </div>

      <div style={{ minHeight: 150 }}>
        {cur ? (
          <CandBars step={cur} total={curTotal} n={st.seq.length + 1} />
        ) : (
          <div style={{ border: `1px dashed ${C.line}`, borderRadius: 8, padding: 14 }}>
            <Caption>Answer complete. See <a href="#/generation" style={{ display: "inline-flex", alignItems: "center", minHeight: 32 }}>One token at a time</a> for how the scores are computed, and <a href="#/sampling" style={{ display: "inline-flex", alignItems: "center", minHeight: 32 }}>Choosing the next token</a> for the dice.</Caption>
          </div>
        )}
      </div>

      <div className="row" style={{ gap: 8 }}>
        <Button onClick={stepOnce} disabled={done || playing}>Next token</Button>
        <Button variant="secondary" onClick={play} disabled={done}>{playing ? "❚❚ Pause" : "▶ Play"}</Button>
        <Button variant="secondary" onClick={() => reset()} disabled={st.seq.length === 0}>Reset</Button>
      </div>
      <Legend items={[{ label: "most likely candidate", color: C.apple }, { label: "other candidates", color: C.ink2 }, { label: "token just added", color: C.appleTint }]} />
    </div>
  );
}

function PickNote({ t, mode }) {
  const shown = <code>{t.tok.replace(/^ /, SPACE)}</code>;
  if (mode === "greedy") return <>Added {shown}: the most likely candidate ({pct(t.p)}). Greedy picking always takes the top one.</>;
  const share = t.p / t.total;
  return <>Sampled {shown} ({pct(t.p)}){t.ci === 0 ? ", the most likely" : <b style={{ color: C.ink }}>, not the top pick</b>}: a dice roll of {t.u.toFixed(2)} landed in its {Math.round(share * 100)}% share of these candidates.</>;
}

function CandBars({ step, total, n }) {
  const rest = Math.max(0, 1 - total);
  const rows = [...step.map((c, k) => ({ t: c[0], p: c[1], top: k === 0 })), { t: "others", p: rest, other: true }];
  return (
    <div role="img" aria-label={`Step ${n} candidates: ${step.map((c) => `${c[0].trim() || c[0]} ${pct(c[1])}`).join(", ")}`}>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
        <span className="label">Token {n}: top candidates</span>
        <span className="caption">illustrative</span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "minmax(72px, auto) 1fr 44px", columnGap: 8, rowGap: 5, alignItems: "center" }}>
        {rows.map((r) => [
          <span key={`${r.t}-l`} style={{ fontFamily: FONT.mono, fontSize: 13, color: r.other ? C.muted : C.ink, fontWeight: r.top ? 700 : 400, whiteSpace: "pre" }}>
            {r.other ? "others" : r.t.startsWith(" ") ? <><span style={{ color: C.muted }}>{SPACE}</span>{r.t.slice(1)}</> : r.t}
          </span>,
          <div key={`${r.t}-b`} style={{ height: 14, background: C.surface2, borderRadius: 3, position: "relative" }}>
            <div style={{ position: "absolute", inset: 0, width: `${Math.max(0.6, r.p * 100)}%`, background: r.top ? C.apple : r.other ? C.muted : C.ink2, opacity: r.top ? 0.9 : r.other ? 0.3 : 0.45, borderRadius: 3, transition: "width 0.25s" }} />
          </div>,
          <span key={`${r.t}-v`} style={{ fontFamily: FONT.mono, fontSize: 12, color: r.other ? C.muted : C.ink2, textAlign: "right" }}>{pct(r.p)}</span>,
        ])}
      </div>
    </div>
  );
}

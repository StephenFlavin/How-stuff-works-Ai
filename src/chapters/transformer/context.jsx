import { useState } from "react";
import { Term, Label, Legend, Segmented, Button, useTip } from "../../ui/index.js";
import { C, FONT } from "../../theme.js";
import { useTween, useNarrow, useCoarsePointer } from "../../lib/hooks.js";
import { Scene } from "../text/Scene.jsx";
import { WORDS, WORD, TECH_C, FRUIT_C, toXYZ, cos } from "../text/space.js";

const SCENE_CENTER = { x: 0, y: 0.3, z: -0.3 };

export const meta = {
  title: "Context bends meaning",
  lede: "Attention pulls apple's vector toward the meaning its context points to — but only using words that came before it.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>Put the pieces together. apple starts as one static point between the two neighbourhoods. As it passes up through the layers, <Term k="attention">attention</Term> mixes in information from the other tokens, and the vector at apple's position drifts toward whichever meaning the context supports.</p>
      <p>There is a catch. In a decoder-only model the <Term k="causal mask">causal mask</Term> means a position can only look <b>backwards</b>. In <i>“I peeled and sliced the ripe apple”</i> the clues come first, so apple's own vector moves toward fruit. In <i>“The apple was crisp, sweet and juicy”</i> they come after, so the vector at apple stays ambiguous.</p>
      <p>The meaning still gets resolved, just further along: at <i>juicy</i>, attention can look back at apple <i>and</i> all the clues. Click a later word to read the sentence at that position. apple's own vector never changes afterwards; earlier positions are computed once and reused (that is what makes the <Term k="KV cache">KV cache</Term> work).</p>
      <p className="aside">Positions, pulls and attention weights here are illustrative: one word per token, one blended picture of many heads and layers. Capitalisation is itself a clue (<i>Apple</i> and <i>apple</i> are different tokens); we treat them as one word to isolate the effect of context.</p>
    </>
  );
}

// cues: token index -> [sense, strength]
const PROMPTS = [
  { id: "ripe", label: "ripe apple", where: "clues before",
    tokens: ["I", "peeled", "and", "sliced", "the", "ripe", "apple"], apple: 6,
    cues: { 1: ["fruit", 0.28], 3: ["fruit", 0.28], 5: ["fruit", 0.34] } },
  { id: "chip", label: "Apple chip", where: "clues before",
    tokens: ["My", "new", "laptop", "runs", "on", "the", "Apple", "chip"], apple: 6,
    cues: { 1: ["tech", 0.05], 2: ["tech", 0.34], 3: ["tech", 0.08], 7: ["tech", 0.3] } },
  { id: "crisp", label: "apple … juicy", where: "clues after",
    tokens: ["The", "apple", "was", "crisp", ",", "sweet", "and", "juicy"], apple: 1,
    cues: { 3: ["fruit", 0.24], 5: ["fruit", 0.3], 7: ["fruit", 0.36] } },
  { id: "update", label: "Apple … update", where: "clues after",
    tokens: ["Apple", "just", "released", "a", "software", "update"], apple: 0,
    cues: { 2: ["tech", 0.12], 4: ["tech", 0.5], 5: ["tech", 0.26] } },
];

const A = WORD.apple.v;
const cap = 0.72;

/** Sense pulled in at position `pos` from tokens it may see (index <= pos), excluding apple itself. */
function senseAt(pr, pos) {
  let t = 0, f = 0;
  const used = [];
  for (const [j, [sense, s]] of Object.entries(pr.cues)) {
    if (+j > pos) continue;
    if (sense === "tech") t += s; else f += s;
    used.push(+j);
  }
  t = Math.min(cap, t); f = Math.min(cap, f);
  const v = [0, 1, 2].map((k) => A[k] + t * (TECH_C[k] - A[k]) + f * (FRUIT_C[k] - A[k]));
  return { v, used };
}

/** Illustrative attention weights from position `pos` over tokens 0..pos. */
function attention(pr, pos) {
  const raw = pr.tokens.map((_, j) => {
    if (j > pos) return 0;
    if (j === pos) return 1;
    if (pr.cues[j]) return 1 + pr.cues[j][1] * 9;
    if (j === pr.apple) return 3.2;
    return 0.4;
  });
  const sum = raw.reduce((a, b) => a + b, 0);
  return raw.map((r) => r / sum);
}

function useTween3(v, speed) {
  return [useTween(v[0], speed), useTween(v[1], speed), useTween(v[2], speed)];
}

const COS_ROWS = [{ key: "tech", label: "computer", color: C.tech }, { key: "fruit", label: "fruit", color: C.fruit }];

function CosBars({ rows }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  return (
    <div ref={tipEl} style={{ position: "relative" }} className="stack">
      {rows.map((r) => (
        <div key={r.key} style={{ opacity: r.opacity, transition: "opacity 0.3s" }}>
          <div className="caption" style={{ marginBottom: 3, color: C.ink2 }}>{r.title}</div>
          <div className="stack" style={{ gap: 4 }}>
            {COS_ROWS.map((c) => {
              const val = cos(r.v, WORD[c.label].v);
              const w = Math.max(0, Math.min(1, val));
              return (
                <div key={c.key} {...tipOn(`${r.short} · cos with ${c.label}: ${val.toFixed(2)}`)}
                  style={{ display: "grid", gridTemplateColumns: "70px 1fr 34px", alignItems: "center", gap: 8, fontSize: 12.5 }}>
                  <span style={{ color: C.ink2 }}>{c.label}</span>
                  <svg viewBox="0 0 100 8" preserveAspectRatio="none" width="100%" height={8} style={{ display: "block" }}>
                    <rect width={100} height={8} rx={4} fill={C.line2} />
                    <rect width={Math.max(4, w * 100)} height={8} rx={4} fill={c.color} />
                  </svg>
                  <span style={{ fontFamily: FONT.mono, fontSize: 12, textAlign: "right", color: C.ink }}>{val.toFixed(2)}</span>
                </div>
              );
            })}
          </div>
        </div>
      ))}
      {tipNode}
    </div>
  );
}

export function Visual() {
  const [pi, setPi] = useState(0);
  const pr = PROMPTS[pi];
  const [posState, setPos] = useState(pr.apple);
  const pos = Math.max(pr.apple, Math.min(pr.tokens.length - 1, posState));
  const choose = (i) => { setPi(i); setPos(PROMPTS[i].apple); };

  const atApple = senseAt(pr, pr.apple - 1);
  const later = pos > pr.apple ? senseAt(pr, pos) : atApple;
  const weights = attention(pr, pos);
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const narrow = useNarrow();
  const coarse = useCoarsePointer();
  const touchy = coarse || narrow;
  const tapWord = touchy ? "tap" : "click";

  // smooth: every coordinate eases from wherever it currently is
  const av = useTween3(atApple.v, 5);
  const lv = useTween3(later.v, 5);
  const laterOn = useTween(pos > pr.apple ? 1 : 0, 6);
  const moved = Math.hypot(av[0] - A[0], av[1] - A[1], av[2] - A[2]);
  const close = laterOn > 0.5 && Math.hypot(av[0] - lv[0], av[1] - lv[1], av[2] - lv[2]) < 0.25;

  const visibleCues = new Set(Object.keys(pr.cues).map(Number).filter((j) => j <= pos).map((j) => pr.tokens[j].toLowerCase()));
  const points = [
    ...WORDS.filter((w) => w.group === "tech" || w.group === "fruit").map((w) => {
      const cue = visibleCues.has(w.id), anchor = w.id === "computer" || w.id === "fruit";
      return { ...w, dim: !cue && !anchor, ring: cue, bold: cue, label: cue || anchor ? w.label : "" };
    }),
    { id: "static", label: moved > 0.12 ? "apple (lookup)" : "", group: "apple", ghost: true, p: toXYZ(A) },
    { id: "ctx", label: close ? "" : `${pr.tokens[pr.apple]} (in context)`, group: "apple", below: laterOn <= 0.5, p: toXYZ(av) },
    { id: "later", label: laterOn > 0.5 ? `read at “${pr.tokens[pos]}”` : "", group: "amber", size: 0.8, below: true, opacity: laterOn, p: toXYZ(lv) },
  ];
  const lines = [
    { a: toXYZ(A), b: toXYZ(av), color: C.apple, dash: "4 4", width: 1.5, opacity: Math.min(1, moved * 6) },
    { a: toXYZ(av), b: toXYZ(lv), color: C.amber, dash: "2 4", width: 2, opacity: laterOn },
  ];

  const appleWord = pr.tokens[pr.apple];
  const earlier = pr.tokens.slice(0, pr.apple);
  const cuesBefore = atApple.used.map((j) => `“${pr.tokens[j]}”`);
  const cuesNow = later.used.map((j) => `“${pr.tokens[j]}”`);
  let note;
  if (pos === pr.apple) {
    if (pr.apple === 0) note = <>“{appleWord}” is the very first token: there is nothing earlier to look at, so its vector stays at the ambiguous lookup point. The clues later in the sentence are hidden by the causal mask. <b>{touchy ? "Tap" : "Click"} a later word →</b></>;
    else if (!cuesBefore.length) note = <>At “{appleWord}” the model has only seen {earlier.map((w) => `“${w}”`).join(", ")}. No clue yet, and the causal mask hides everything after, so this vector stays ambiguous. <b>{touchy ? "Tap" : "Click"} a later word →</b></>;
    else note = <>At “{appleWord}”, attention looks back at {cuesBefore.join(", ")} and pulls the vector toward <b>{pr.cues[atApple.used[0]][0]}</b>.</>;
  } else {
    note = <>At “{pr.tokens[pos]}”, attention can see “{appleWord}” and {cuesNow.join(", ")}, so the meaning is resolved here. The vector at “{appleWord}” itself is never revised: earlier positions are computed once and reused.</>;
  }

  const cosRows = [
    { key: "a", title: `vector at “${appleWord}” (position ${pr.apple + 1})`, short: `at “${appleWord}”`, v: av, opacity: 1 },
    ...(pos > pr.apple ? [{ key: "l", title: `read at “${pr.tokens[pos]}” (position ${pos + 1})`, short: `at “${pr.tokens[pos]}”`, v: lv, opacity: Math.max(0.2, laterOn) }] : []),
  ];

  const legend = [{ label: narrow ? "apple, own position" : "apple at its own position", color: C.apple }, { label: narrow ? "read later" : "read at a later word", color: C.amber }, { label: "tech", color: C.tech }, { label: "fruit", color: C.fruit }];

  return (
    <div className="stack">
      {narrow ? (
        // phones: a compact 2x2 grid so switching prompts never pushes the scene down
        <div className="seg" role="group" aria-label="Prompt" style={{ display: "grid", gridTemplateColumns: "1fr 1fr" }}>
          {PROMPTS.map((p, i) => (
            <button key={p.id} type="button" aria-pressed={i === pi} onClick={() => choose(i)} style={{ minHeight: 40 }}>{p.label}</button>
          ))}
        </div>
      ) : (
        <div className="row" style={{ justifyContent: "space-between" }}>
          <Segmented ariaLabel="Prompt" value={pi} onChange={choose}
            options={PROMPTS.map((p, i) => ({ value: i, label: p.label }))} />
        </div>
      )}

      {/* the prompt, with attention from the current position */}
      <div>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 8, flexWrap: narrow ? "nowrap" : "wrap" }}>
          <Label>Reading at <b style={{ color: C.ink }}>“{pr.tokens[pos]}”</b>{narrow ? "" : ` · ${pr.where} ${appleWord}`}</Label>
          <div className="row" style={{ gap: 6, flexWrap: "nowrap", flex: "none" }}>
            <Button variant="secondary" small disabled={pos === pr.apple} onClick={() => setPos(pos - 1)} aria-label="Previous position">◀</Button>
            <Button variant="secondary" small disabled={pos === pr.tokens.length - 1} onClick={() => setPos(pos + 1)} aria-label="Next position">{narrow ? "next ▶" : "next word ▶"}</Button>
          </div>
        </div>
        <div ref={tipEl} style={{ position: "relative", display: "flex", flexWrap: "wrap", gap: narrow ? "8px 6px" : "8px 5px", minHeight: narrow ? 104 : undefined, alignContent: "flex-start" }}>
          {pr.tokens.map((tk, j) => {
            const visible = j <= pos;
            const isApple = j === pr.apple, isCur = j === pos, clickable = j >= pr.apple;
            const cue = pr.cues[j];
            const wgt = weights[j];
            const tip = !visible ? `“${tk}” comes later: masked from “${pr.tokens[pos]}”`
              : isCur ? `“${tk}” attends to itself: ${Math.round(wgt * 100)}%`
              : `“${pr.tokens[pos]}” → “${tk}”: ${Math.round(wgt * 100)}% of attention${cue ? ` · ${cue[0]} clue` : ""}`;
            // on touch a tap on a later word moves the reading position, so a tip
            // describing the old position would be stale: the bars say it instead
            return (
              <button key={j} type="button" {...(touchy && clickable && !isCur ? {} : tipOn(tip))} onClick={() => clickable && setPos(j)}
                aria-disabled={!clickable} aria-pressed={isCur}
                style={{
                  display: "inline-flex", flexDirection: "column", alignItems: "stretch", gap: 4, padding: 0, minWidth: 40,
                  background: "none", border: 0, cursor: clickable ? "pointer" : "default", WebkitTapHighlightColor: "transparent",
                }}>
                <span style={{
                  padding: touchy ? "7px 10px" : "4px 8px", borderRadius: 6, fontSize: touchy ? 16 : 15, textAlign: "center", fontFamily: FONT.serif, lineHeight: 1.3,
                  background: isApple ? C.appleTint : visible && cue ? (cue[0] === "tech" ? C.techTint : C.fruitTint) : C.raised,
                  border: `1.5px ${visible ? "solid" : "dashed"} ${isCur ? C.amber : isApple ? C.apple : C.line}`,
                  boxShadow: isCur ? `0 0 0 2px ${C.amber}` : "none",
                  color: visible ? C.ink : C.muted, opacity: visible ? 1 : 0.55, fontWeight: isApple ? 700 : 400,
                  transition: "opacity 0.25s, background 0.25s",
                }}>{tk}</span>
                <span style={{ height: 6, borderRadius: 3, background: C.line2, overflow: "hidden" }}>
                  <span style={{ display: "block", height: "100%", width: visible ? Math.max(4, wgt * 160) : 0, maxWidth: "100%", background: C.violet, borderRadius: 3, transition: "width 0.35s" }} />
                </span>
              </button>
            );
          })}
          {tipNode}
        </div>
        <div className="caption" style={{ marginTop: 6 }}>
          {narrow
            ? <><span style={{ color: C.violet, fontWeight: 700 }}>▬</span> attention · {pr.where} · dashed = masked · {tapWord} a word from “{appleWord}” on</>
            : <><span style={{ color: C.violet, fontWeight: 700 }}>▬</span> attention from “{pr.tokens[pos]}” (illustrative) · dashed = later, masked · {tapWord} a word from “{appleWord}” on</>}
        </div>
      </div>

      <div style={{ margin: narrow ? "-6px -4px -4px" : "-4px -6px -8px" }}>
        <Scene points={points} lines={lines} center={SCENE_CENTER} height={280} zoom={0.8} axisLabels={false} initialRot={0.12}
          phoneMaxAspect={0.75}
          ariaLabel="3D plot: apple's vector moving between the tech and fruit clusters. Drag to rotate." />
      </div>
      {narrow ? (
        // phones: the cosine readout sits right under the scene, so both stay in view while switching
        <>
          <CosBars rows={cosRows} />
          <Legend items={legend} />
          <div className="callout" style={{ "--callout": pos > pr.apple ? C.amber : C.apple, fontSize: 14 }}>{note}</div>
        </>
      ) : (
        <>
          <Legend items={legend} />
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: 16, alignItems: "start" }}>
            <CosBars rows={cosRows} />
            <div className="callout" style={{ "--callout": pos > pr.apple ? C.amber : C.apple, fontSize: 14 }}>{note}</div>
          </div>
        </>
      )}
    </div>
  );
}

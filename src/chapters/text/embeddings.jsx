import { useState } from "react";
import { Term, Label, Legend, useTip } from "../../ui/index.js";
import { C, FONT } from "../../theme.js";
import { fmtInt, rng } from "../../lib/math.js";
import { useCoarsePointer, useNarrow } from "../../lib/hooks.js";
import { Scene } from "./Scene.jsx";
import { WORDS, WORD, CENTER, neighbours } from "./space.js";
import { vocabId, SPACE } from "./tokenizer.js";

export const meta = {
  title: "Words as points in space",
  lede: "Each token id picks out a vector. Treat the numbers as coordinates and meaning becomes geometry.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>Each token id is a row number in a big learned table, the <b>embedding table</b>. That row is the token's <Term k="embedding">embedding</Term>: a <Term k="vector">vector</Term> of a few thousand numbers. Read the numbers as coordinates and every token becomes a point in a space with thousands of dimensions. We draw three.</p>
      <p>Nobody places the points by hand. Training nudges them so tokens used in similar ways end up close together. Here the <b style={{ color: C.tech }}>tech</b> words gather on one side, the <b style={{ color: C.fruit }}>fruit</b> words on the other, and <b style={{ color: C.apple }}>apple</b>, which turns up in both kinds of text, sits in between.</p>
      <p>Hover or tap a word to see its nearest neighbours. “Near” means pointing in a similar direction from the origin, measured by <Term k="cosine similarity">cosine similarity</Term>: 1 is the same direction, 0 is unrelated. Apple's neighbours come from both camps.</p>
      <p>This lookup is <b>static</b>: one vector per token, the same in every sentence. That is why apple has to sit on the fence. Making it <b>contextual</b> is the job of <Term k="attention">attention</Term>, a few steps on.</p>
      <p className="aside">Cosine is just our way of reading the space. Inside the model, vectors are compared with raw <Term k="dot product">dot products</Term>, where length matters as well as direction. Real dimensions rarely have a clean meaning, and 3D pictures of real embeddings come from squashing thousands of dimensions down. Coordinates here are illustrative.</p>
    </>
  );
}

const GROUP_COLOR = { apple: C.apple, tech: C.tech, fruit: C.fruit, other: C.muted };
const ORIGIN = { x: 0, y: 0, z: 0 };

// A plausible-looking long vector for the "row of the table" strip (illustrative).
function fakeRow(id, v) {
  const r = rng(id.length * 977 + id.charCodeAt(0));
  return [...v, ...Array.from({ length: 45 }, () => (r() + r() + r() - 1.5) * 0.7)];
}

export function Visual() {
  const [selected, setSelected] = useState("apple");
  const [hover, setHover] = useState(null);
  const active = hover && WORD[hover] ? hover : selected;
  const w = WORD[active];
  const nn = neighbours(active, 5);
  const top = nn.slice(0, 3).map((n) => n.id);
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const coarse = useCoarsePointer(), narrow = useNarrow();
  const touchy = coarse || narrow;

  const points = WORDS.map((p) => ({ ...p, bold: top.includes(p.id) }));
  const lines = [
    { a: ORIGIN, b: w.p, color: GROUP_COLOR[w.group], width: 2 },
    ...nn.slice(0, 3).map((n) => ({ a: ORIGIN, b: n.p, color: C.muted, width: 1.2, dash: "4 4" })),
  ];

  const row = fakeRow(active, w.v);
  const id = vocabId(SPACE + active);
  const bw = 6, gap = 2, sh = 34;

  return (
    <div className="stack">
      <div style={{ margin: "-6px -6px 0" }}>
        <Scene points={points} lines={lines} active={active} center={CENTER}
          onHover={setHover} onSelect={(id) => { setSelected(id); setHover(null); }} height={400} zoom={0.5} initialRot={0.12}
          phoneMaxAspect={1.05} />
      </div>
      <div className="row" style={{ justifyContent: "space-between", marginTop: -10 }}>
        <Legend items={[{ label: "apple", color: C.apple }, { label: "tech", color: C.tech }, { label: "fruit", color: C.fruit }, { label: "other", color: C.muted }]} />
        <span className="caption">{touchy ? "tap a word · swipe sideways to rotate" : "drag to rotate · hover or click a word"}</span>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 16 }}>
        <div ref={tipEl} style={{ position: "relative" }}>
          <Label style={{ marginBottom: 8 }}>Nearest to <b style={{ color: C.ink }}>{active}</b> · cosine</Label>
          <div className="stack" style={{ gap: 7 }}>
            {nn.map((n) => (
              <div key={n.id} {...tipOn(`${active} · ${n.id}: cos ${n.cos.toFixed(2)} · dot ${n.dot.toFixed(2)}`)}
                style={{ display: "grid", gridTemplateColumns: "78px 1fr 36px", alignItems: "center", gap: 8, fontSize: 13 }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6, color: C.ink, fontWeight: top.includes(n.id) ? 600 : 400 }}>
                  <i style={{ width: 8, height: 8, borderRadius: 4, background: GROUP_COLOR[n.group], flex: "none" }} />{n.id}
                </span>
                <svg viewBox="0 0 100 8" preserveAspectRatio="none" width="100%" height={8} style={{ display: "block" }}>
                  <rect x={0} y={0} width={100} height={8} rx={4} fill={C.line2} />
                  <rect x={0} y={0} width={Math.max(4, n.cos * 100)} height={8} rx={4} fill={GROUP_COLOR[n.group]} />
                </svg>
                <span style={{ fontFamily: FONT.mono, fontSize: 12, textAlign: "right", color: C.ink2 }}>{n.cos.toFixed(2)}</span>
              </div>
            ))}
          </div>
          {tipNode}
        </div>

        <div>
          <Label style={{ marginBottom: 8 }}>Looked up from the table</Label>
          <div style={{ fontFamily: FONT.mono, fontSize: 12.5, color: C.ink2, lineHeight: 1.7 }}>
            <span style={{ color: C.ink, fontWeight: 700 }}>{SPACE}{active}</span> → id {id != null ? fmtInt(id) : "?"} → row {id != null ? fmtInt(id) : "?"}
          </div>
          <svg viewBox={`0 0 ${row.length * (bw + gap)} ${sh}`} width="100%" height={sh} preserveAspectRatio="none" style={{ display: "block", margin: "6px 0 4px" }} aria-hidden="true">
            <line x1={0} x2={row.length * (bw + gap)} y1={sh / 2} y2={sh / 2} stroke={C.line2} />
            {row.map((v, i) => {
              const h = Math.max(1.5, Math.min(1, Math.abs(v)) * (sh / 2 - 1));
              return <rect key={i} x={i * (bw + gap)} y={v >= 0 ? sh / 2 - h : sh / 2} width={bw} height={h} rx={2}
                fill={i < 3 ? GROUP_COLOR[w.group] : C.line} />;
            })}
          </svg>
          <div style={{ fontFamily: FONT.mono, fontSize: 12.5, color: C.ink }}>
            [{w.v.map((x) => x.toFixed(2)).join(", ")}, <span style={{ color: C.muted }}>… thousands more]</span>
          </div>
          <div className="caption" style={{ marginTop: 4 }}>We plot 3 numbers per token; a real row has ~1,000–16,000. Same vector in every sentence.</div>
        </div>
      </div>
    </div>
  );
}

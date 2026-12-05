import { useState } from "react";
import { Term, Label, useTip } from "../../ui/index.js";
import { C, FONT } from "../../theme.js";
import { fmtInt } from "../../lib/math.js";
import { tokenize, utf8, hex, SPACE } from "./tokenizer.js";

export const meta = {
  title: "Text becomes tokens",
  lede: "The model never sees letters or words. It sees a list of numbers: one id per token.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>Before anything else, a <Term k="token">tokeniser</Term> chops your text into <b>tokens</b>: pieces from a fixed vocabulary, typically 50,000 to 200,000 entries. Each piece is swapped for its id number, and that list of ids is all the model ever receives.</p>
      <p>Type in the box. Common words are one token; rarer ones split into familiar pieces (<i>un · believ · ably</i>). The space usually travels with the <i>next</i> word, so <code>{SPACE}apple</code> is a different token, with a different id, from <code>apple</code> at the start of the text. Capitals count too.</p>
      <p>Anything the vocabulary lacks falls back to raw <b>UTF-8 bytes</b>. An emoji is 4 bytes and an accented letter 2, so they can cost several tokens each.</p>
      <p>Why it matters: models are <b>billed and limited in tokens</b>, not words. English averages roughly 4 characters per token; many other languages and code need more tokens for the same meaning.</p>
      <p className="aside">The splits and ids here are illustrative. Real tokenisers learn their vocabulary with <Term k="BPE">BPE</Term> (start from bytes, keep merging the most frequent neighbouring pair); ours is a simplified longest-match splitter over a small hand-made vocabulary. We draw the leading space as {SPACE}; real tokenisers use symbols such as <code>Ġ</code> or <code>▁</code>.</p>
    </>
  );
}

const PRESETS = [
  { label: "Mixed", text: "The ripe apple 🍎 tasted unbelievably good." },
  { label: "Leading space", text: "apple apple Apple apples" },
  { label: "Long word", text: "antidisestablishmentarianism" },
  { label: "Emoji", text: "I love 🍎🍐" },
  { label: "Accents", text: "a café in the orchard" },
];

/** Group consecutive byte tokens of one character into a unit. */
function units(tokens) {
  const out = [];
  tokens.forEach((t, i) => {
    const last = out[out.length - 1];
    if (t.kind === "byte" && t.group && last?.group === t.group) last.items.push({ t, i });
    else out.push({ group: t.kind === "byte" ? t.group : null, char: t.char, items: [{ t, i }] });
  });
  return out;
}

function Piece({ text }) {
  // show the space marker muted so the word itself reads clearly
  const parts = text.split(SPACE);
  return parts.map((p, i) => (
    <span key={i}>{i > 0 && <span style={{ color: C.muted }}>{SPACE}</span>}{p}</span>
  ));
}

function Chip({ t, selected, onSelect, tip }) {
  const isApple = /apple/i.test(t.piece);
  const isByte = t.kind === "byte";
  return (
    <button type="button" onClick={onSelect} aria-pressed={selected} {...tip}
      aria-label={`token ${t.piece}, id ${t.id}`}
      style={{
        display: "inline-flex", flexDirection: "column", alignItems: "center", gap: 1, cursor: "pointer",
        padding: "5px 8px 4px", borderRadius: 7, minWidth: 34,
        background: isApple ? C.appleTint : isByte ? C.surface2 : C.raised,
        border: `1.5px ${isByte ? "dashed" : "solid"} ${selected ? C.amber : isApple ? C.apple : C.line}`,
        boxShadow: selected ? `0 0 0 2px ${C.amber}` : "none",
        fontFamily: FONT.mono, color: C.ink,
      }}>
      <span style={{ fontSize: 14, fontWeight: 600, whiteSpace: "pre", color: isByte ? C.ink2 : C.ink }}><Piece text={t.piece} /></span>
      <span style={{ fontSize: 10.5, color: C.muted }}>{fmtInt(t.id)}</span>
    </button>
  );
}

function Stat({ value, label, accent }) {
  return (
    <div style={{ flex: "1 1 90px", background: C.surface2, borderRadius: 8, padding: "8px 12px", borderLeft: accent ? `3px solid ${C.apple}` : `3px solid transparent` }}>
      <div style={{ fontFamily: FONT.serif, fontSize: 24, fontWeight: 700, lineHeight: 1.1 }}>{value}</div>
      <div className="caption">{label}</div>
    </div>
  );
}

function describe(t) {
  if (t.kind === "vocab") {
    if (t.piece.startsWith(SPACE)) return "A vocabulary piece that includes the space before it.";
    return "A vocabulary piece with no space in front: the start of the text, or a chunk glued onto the previous piece.";
  }
  if (t.kind === "char") return t.piece === SPACE ? "A lone space. ASCII characters are single bytes, so they double as tokens." : "A single character. Not part of a longer piece here, so it is spelled out on its own.";
  if (!t.n) return "A raw byte (a control character such as a line break).";
  return `Byte ${t.k + 1} of the ${t.n} UTF-8 bytes that encode “${t.char}”. That character isn’t in the vocabulary, so it is sent byte by byte.`;
}

export function Visual() {
  const [text, setText] = useState(PRESETS[0].text);
  const [sel, setSel] = useState(2);
  const tokens = tokenize(text);
  const groups = units(tokens);
  const cur = tokens[Math.min(sel, tokens.length - 1)];
  const nChars = [...text].length;
  const nBytes = utf8(text).length;
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();

  const pick = (t) => { setText(t); setSel(0); };

  return (
    <div className="stack">
      <div className="stack" style={{ gap: 8 }}>
        <label className="label" htmlFor="tok-input">Type anything</label>
        <input id="tok-input" value={text} maxLength={140} spellCheck={false} autoComplete="off"
          onChange={(e) => { setText(e.target.value); }}
          style={{
            width: "100%", fontFamily: FONT.serif, fontSize: 19, padding: "10px 12px", color: C.ink,
            background: C.surface2, border: `1px solid ${C.line}`, borderRadius: 8,
          }} />
        <div className="row" style={{ gap: 6 }}>
          {PRESETS.map((p) => (
            <button key={p.label} type="button" className="btn secondary small" aria-pressed={text === p.text}
              style={text === p.text ? { borderColor: C.ink2, background: C.raised } : undefined}
              onClick={() => pick(p.text)}>{p.label}</button>
          ))}
        </div>
      </div>

      <div>
        <Label style={{ marginBottom: 8 }}>Tokens · click one</Label>
        <div ref={tipEl} style={{ position: "relative", display: "flex", flexWrap: "wrap", gap: 6, alignItems: "flex-start", minHeight: 52 }}>
          {groups.map((g, gi) => g.group ? (
            <div key={gi} style={{ display: "inline-flex", flexDirection: "column", alignItems: "center", gap: 3 }}>
              <div style={{ display: "flex", gap: 3 }}>
                {g.items.map(({ t, i }) => (
                  <Chip key={i} t={t} selected={i === sel} onSelect={() => setSel(i)}
                    tip={tipOn(`byte 0x${hex(t.id)} of “${t.char}” · id ${t.id}`)} />
                ))}
              </div>
              <div style={{ width: "100%", borderTop: `1.5px solid ${C.amber}`, textAlign: "center", fontFamily: FONT.mono, fontSize: 10.5, color: C.ink2, paddingTop: 2 }}>
                {g.char} = {g.items.length} bytes
              </div>
            </div>
          ) : (
            <Chip key={gi} t={g.items[0].t} selected={g.items[0].i === sel} onSelect={() => setSel(g.items[0].i)}
              tip={tipOn(`“${g.items[0].t.piece}” · id ${fmtInt(g.items[0].t.id)} · ${g.items[0].t.bytes.length} byte${g.items[0].t.bytes.length > 1 ? "s" : ""}`)} />
          ))}
          {tokens.length === 0 && <span className="caption">Type something above.</span>}
          {tipNode}
        </div>
      </div>

      {cur && (
        <div className="callout" style={{ "--callout": C.amber, display: "flex", flexDirection: "column", gap: 4 }}>
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "4px 10px", fontFamily: FONT.mono, fontSize: 13.5 }}>
            <b style={{ fontSize: 15, whiteSpace: "pre" }}><Piece text={cur.piece} /></b>
            <span style={{ color: C.muted }}>→ bytes</span>
            <span>{cur.bytes.map(hex).join(" ")}</span>
            <span style={{ color: C.muted }}>→ id</span>
            <b>{fmtInt(cur.id)}</b>
          </div>
          <div style={{ fontSize: 13.5, color: C.ink2 }}>{describe(cur)}</div>
        </div>
      )}

      <div className="row" style={{ gap: 8, alignItems: "stretch" }}>
        <Stat value={nChars} label="characters" />
        <Stat value={nBytes} label="UTF-8 bytes" />
        <Stat value={tokens.length} label="tokens (what you pay for)" accent />
      </div>

      <div>
        <Label style={{ marginBottom: 6 }}>What the model actually receives</Label>
        <div style={{ fontFamily: FONT.mono, fontSize: 12.5, color: C.ink2, background: C.surface2, borderRadius: 8, padding: "8px 10px", lineHeight: 1.7, wordBreak: "break-word" }}>
          [{tokens.map((t, i) => (
            <span key={i}>
              <span style={{ color: i === sel ? C.ink : undefined, fontWeight: i === sel ? 700 : 400, background: i === sel ? C.amberTint : undefined, borderRadius: 3 }}>{t.id}</span>
              {i < tokens.length - 1 ? ", " : ""}
            </span>
          ))}]
        </div>
        <div className="caption" style={{ marginTop: 6 }}>Illustrative vocabulary and ids. Ids 0–255 are raw bytes.</div>
      </div>
    </div>
  );
}

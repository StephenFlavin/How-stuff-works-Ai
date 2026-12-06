// Tab 1: the reader guesses the next word, then sees the model's (illustrative) scores.
import { useState } from "react";
import { C, FONT } from "../../theme.js";
import { Button, Caption, Callout, Label } from "../../ui/index.js";
import { useNarrow } from "../../lib/hooks.js";
import { GUESSES, guessRows } from "./intro-data.js";

const NAV = { minWidth: 44, minHeight: 36 };

export const pct = (p) => (p >= 0.1 ? `${Math.round(p * 100)}%` : p >= 0.01 ? `${(p * 100).toFixed(1)}%` : p >= 0.001 ? `${(p * 100).toFixed(2)}%` : "<0.1%");

export function GuessTab({ onDone }) {
  const narrow = useNarrow();
  const [i, setI] = useState(0);
  const [picks, setPicks] = useState(() => GUESSES.map(() => null));
  const g = GUESSES[i];
  const pick = picks[i];
  const { lookup, shown, top, rest } = guessRows(g);
  const answered = picks.filter((p) => p !== null).length;
  const matched = picks.filter((p, k) => p !== null && p === GUESSES[k].probs[0][0]).length;
  const last = i === GUESSES.length - 1;
  const choose = (w) => setPicks(picks.map((p, k) => (k === i ? w : p)));
  const senseColor = g.sense === "tech" ? C.tech : g.sense === "fruit" ? C.fruit : C.apple;

  // rows: the model's top five, plus the reader's pick if it is further down
  const rows = [...shown];
  if (pick && !shown.some((r) => r.t === pick)) rows.push({ t: pick, p: lookup[pick], low: true });
  const others = rows.some((r) => r.low) ? rest - lookup[pick] : rest;

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
        <span className="label">Prompt {i + 1} of {GUESSES.length}</span>
        <span className="caption" aria-live="polite">
          {answered === 0 ? "No guesses yet" : <>You matched the model’s top pick <b style={{ color: C.ink }}>{matched} of {answered}</b></>}
        </span>
      </div>

      <div style={{ fontFamily: FONT.serif, fontSize: 22, lineHeight: 1.35, padding: "12px 14px", borderRadius: 8, background: C.surface2, border: `1px solid ${C.line}`, minHeight: 58 }}>
        {highlightApple(g.prompt)}{" "}
        {pick
          ? <span style={{ color: C.violet, fontWeight: 700, borderBottom: `2px solid ${C.violet}` }}>{pick}</span>
          : <span aria-label="blank" style={{ display: "inline-block", width: 64, borderBottom: `2px dashed ${C.muted}`, height: "0.9em", verticalAlign: "baseline" }} />}
      </div>

      <div>
        <Label style={{ marginBottom: 6 }}>{pick ? "Your guess" : "What comes next? Your guess:"}</Label>
        <div style={{ display: "grid", gridTemplateColumns: narrow ? "1fr 1fr" : "repeat(4, max-content)", gap: 8 }} role="group" aria-label="Choose the next word">
          {g.choices.map((w) => (
            <Button key={w} variant={pick === w ? "primary" : "secondary"} small aria-pressed={pick === w}
              style={{ minHeight: 36, minWidth: 64, ...(pick === w ? { background: C.violet, borderColor: C.violet } : null) }}
              onClick={() => choose(w)}>{w}</Button>
          ))}
        </div>
      </div>

      <div style={{ minHeight: 228 }}>
        {pick ? (
          <div className="stack" style={{ gap: 10 }}>
            <Bars rows={rows} rest={others} top={top} pick={pick} topColor={senseColor} />
            <Callout color={pick === top ? C.good : C.amber}>
              <span aria-live="polite">
                <b>{pick === top ? "Same as the model’s top pick." : `The model gives “${pick}” ${pct(lookup[pick])}; its top pick is “${top}”.`}</b>{" "}
                {g.takeaway}
              </span>
            </Callout>
          </div>
        ) : (
          <div style={{ border: `1px dashed ${C.line}`, borderRadius: 8, padding: 16, minHeight: 200, display: "flex", alignItems: "center", justifyContent: "center", textAlign: "center" }}>
            <Caption>Pick a word. Then the model’s scores for the next token appear here.</Caption>
          </div>
        )}
      </div>

      <div className="row" style={{ gap: 8 }}>
        <Button variant="secondary" small style={NAV} onClick={() => setI(i - 1)} disabled={i === 0} aria-label="Previous prompt">◂ Back</Button>
        {last
          ? <Button small style={NAV} onClick={onDone} disabled={!pick}>Watch it write an answer ▸</Button>
          : <Button small style={NAV} onClick={() => setI(i + 1)} aria-label="Next prompt">Next ▸</Button>}
        {answered > 0 && (
          <Button variant="secondary" small style={NAV} onClick={() => { setPicks(GUESSES.map(() => null)); setI(0); }}>Start over</Button>
        )}
      </div>
    </div>
  );
}

function highlightApple(text) {
  const m = text.match(/(.*?)\b(apple|Apple)\b(.*)/);
  if (!m) return text;
  return <>{m[1]}<b style={{ color: C.apple }}>{m[2]}</b>{m[3]}</>;
}

/** Horizontal probability bars on a 0–100% axis. */
function Bars({ rows, rest, top, pick, topColor }) {
  return (
    <div role="img" aria-label={`Model probabilities for the next token: ${rows.map((r) => `${r.t} ${pct(r.p)}`).join(", ")}; every other token ${pct(rest)} together.`}>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
        <span className="label">Model’s next-token probabilities</span>
        <span className="caption">illustrative</span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "minmax(64px, auto) 1fr 48px", columnGap: 8, rowGap: 5, alignItems: "center" }}>
        {rows.map((r) => {
          const isTop = r.t === top, isPick = r.t === pick;
          return [
            <span key={`${r.t}-l`} style={{ fontFamily: FONT.mono, fontSize: 13, color: C.ink, fontWeight: isPick || isTop ? 700 : 400, whiteSpace: "nowrap" }}>
              {r.low && <span style={{ color: C.muted }}>… </span>}{r.t}
            </span>,
            <div key={`${r.t}-b`} style={{ height: 16, background: C.surface2, borderRadius: 3, position: "relative", outline: isPick ? `2px solid ${C.violet}` : "none", outlineOffset: 1 }}>
              <div style={{ position: "absolute", inset: 0, width: `${Math.max(0.6, r.p * 100)}%`, background: isTop ? topColor : C.ink2, opacity: isTop ? 0.9 : 0.45, borderRadius: 3 }} />
            </div>,
            <span key={`${r.t}-v`} style={{ fontFamily: FONT.mono, fontSize: 12, color: isPick ? C.violet : C.ink2, fontWeight: isPick ? 700 : 400, textAlign: "right" }}>{pct(r.p)}</span>,
          ];
        })}
        <span style={{ fontFamily: FONT.mono, fontSize: 12, color: C.muted }}>others</span>
        <div style={{ height: 16, background: C.surface2, borderRadius: 3, position: "relative" }}>
          <div style={{ position: "absolute", inset: 0, width: `${rest * 100}%`, background: C.muted, opacity: 0.3, borderRadius: 3 }} />
        </div>
        <span style={{ fontFamily: FONT.mono, fontSize: 12, color: C.muted, textAlign: "right" }}>{pct(rest)}</span>
      </div>
      <Caption style={{ marginTop: 6 }}>
        The model never picks just one answer: it gives <b style={{ color: C.ink }}>every</b> token in its vocabulary (~100,000) a probability, all adding up to 100%.
        “others” is the rest of them together. {pick !== top && <span style={{ color: C.violet }}>Outlined: your guess.</span>}
      </Caption>
    </div>
  );
}

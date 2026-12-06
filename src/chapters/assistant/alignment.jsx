import { Fragment, useState } from "react";
import { C } from "../../theme.js";
import { Term, Label } from "../../ui/index.js";
import { rng } from "../../lib/math.js";
import { useNarrow } from "../../lib/hooks.js";
import { PrefLab } from "./al-dpo.jsx";

export const meta = {
  title: "From autocomplete to assistant",
  lede: "Same architecture, more training: demonstrations teach the format, preferences teach judgement.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>
        Everything so far describes a <Term k="base model">base model</Term>: a superb autocomplete. Ask it a question and it may
        just continue the page, with more questions or a forum reply. <b>Post-training</b> turns it into an assistant. The network's
        shape never changes; each stage starts from the previous stage's weights and keeps adjusting them.
      </p>
      <p>
        <Term k="SFT">Supervised fine-tuning</Term> shows it somewhere between ten thousand and a million carefully written
        conversations. Each conversation is flattened into one token sequence by a{" "}
        <Term k="chat template">chat template</Term>: special tokens mark where the system instructions, the user and the
        assistant each start and stop, and the assistant's turn ends with an end-of-turn token. It is still next-token prediction, but the loss is only counted on the assistant's reply, so the model learns
        to <i>answer</i>, not to imitate the user.
      </p>
      <p>
        Writing a perfect answer is hard; saying which of two answers is better is easy. So the next stage collects
        <b> preferences</b>: a prompt, a chosen answer and a rejected one, judged by people or by an AI following a written set of
        principles. Try it on the right, then train.
      </p>
      <p>
        There are two routes. <Term k="RLHF">RLHF</Term> first trains a <Term k="reward model">reward model</Term> on the votes,
        then uses reinforcement learning to chase high scores (next step). <Term k="DPO">DPO</Term> skips both: it directly raises
        the probability of the chosen answer and lowers the rejected one, measured relative to a frozen copy of the starting model.
      </p>
      <p className="aside">
        In DPO, β sets how hard the policy is held to the reference. The loss only depends on β times the log-probability shift,
        so a high β is satisfied by a small move. Pushed to the extreme, preference training can also overfit: answers grow
        longer, more hedged or more flattering than anyone wanted.
      </p>
    </>
  );
}

// ---------------------------------------------------------------------------
// Stage rail
// ---------------------------------------------------------------------------
const PROMPT = "My apple tree's leaves have orange spots. What's wrong?";
const STAGES = [
  {
    title: "Pretraining", sub: "trillions of tokens",
    data: "Raw text: web pages, books, code", scale: "~10¹³ tokens", loss: "next token, on every token",
    out: <><span style={{ color: C.muted }}>Posted by orchard_dave · 3 replies</span><br />Re: Same here!! Did you ever find out what it was? Mine are on the fruit too.</>,
    note: "It continues the page. Knowledge, but no habit of answering.",
  },
  {
    title: "Fine-tuning", sub: "SFT · 10k–1M examples",
    data: "Curated (prompt, ideal reply) conversations", scale: "~10⁴–10⁶ demos", loss: "next token, reply tokens only",
    out: <>Orange spots on apple leaves are usually cedar-apple rust, a fungal disease.</>,
    note: "Now it answers, in the assistant format. Correct, but bare.",
  },
  {
    title: "Preferences", sub: "chosen vs rejected",
    data: "Pairs of answers, one preferred", scale: "~10⁴–10⁶ pairs", loss: "DPO, or a reward model + RL",
    out: <>That's most likely cedar-apple rust, a fungus that spreads from nearby junipers. Rake up fallen leaves, and a preventive fungicide in spring helps. If the fruit is spotted too, a local garden advice service can confirm from a photo.</>,
    note: "Same facts, better judgement: what to do next, and how sure to be.",
  },
  {
    title: "RL", sub: "often · next step",
    data: "The model's own attempts, scored", scale: "many rounds of sampling", loss: "reward (+ KL leash)",
    out: <>(Much the same here.) RL earns its keep on problems with checkable answers, like maths and code, where it teaches the model to work step by step before answering.</>,
    note: "Covered in the next step: learning from rewards.",
  },
];

// Token strips that show where the loss is computed.
const PRE_TOKENS = ["Apple", "s", " are", " in", " the", " rose", " family", ",", " and", " grow", " best", " in", " cool", " climates", "."].map((t) => [t, true]);
const SFT_TOKENS = [
  ["<user>", false], ["Why", false], [" do", false], [" apples", false], [" turn", false], [" brown", false], ["?", false],
  ["<assistant>", false], ["Cutting", true], [" lets", true], [" in", true], [" oxygen", true], [";", true], [" an", true], [" enzyme", true],
  [" makes", true], [" brown", true], [" pigment", true], [".", true], ["<end>", true],
];

// A fixed "fingerprint" of a few weights; each stage nudges them a little.
const W_N = 36;
const WEIGHTS = (() => {
  const r = rng(11);
  let cur = Array.from({ length: W_N }, () => 0.15 + 0.8 * r());
  const out = [cur];
  for (let s = 1; s < 4; s++) {
    cur = cur.map((v) => Math.max(0.08, Math.min(1, v + (r() - 0.5) * 0.45)));
    out.push(cur);
  }
  return out;
})();

function TokenStrip({ tokens }) {
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 3, fontFamily: "var(--font-mono)", fontSize: 12 }}>
      {tokens.map(([t, loss], i) => (
        <span key={i} style={{
          padding: "2px 5px", borderRadius: 4, whiteSpace: "pre",
          background: loss ? C.amberTint : "transparent",
          border: `1px ${loss ? "solid" : "dashed"} ${loss ? C.amber : C.line}`,
          color: loss ? C.ink : C.muted,
        }}>{t}</span>
      ))}
    </div>
  );
}

function StripLegend({ masked }) {
  return (
    <div className="legend" style={{ fontSize: 11.5 }}>
      <span><i style={{ background: C.amberTint, border: `1px solid ${C.amber}` }} />loss counted (model must predict it)</span>
      {masked && <span><i style={{ background: "transparent", border: `1px dashed ${C.line}` }} />masked: read, not graded</span>}
    </div>
  );
}

function Fact({ k, v }) {
  return (
    <div style={{ minWidth: 0 }}>
      <div className="label">{k}</div>
      <div style={{ fontSize: 13.5, lineHeight: 1.35, color: C.ink }}>{v}</div>
    </div>
  );
}

function StageDot({ i, on, done }) {
  return (
    <span style={{
      width: 18, height: 18, borderRadius: 9, flex: "none", display: "inline-flex", alignItems: "center", justifyContent: "center",
      background: on || done ? C.apple : C.line, color: C.onAccent, fontFamily: "var(--font-mono)", fontSize: 11, fontWeight: 700,
    }}>{done ? "✓" : i + 1}</span>
  );
}

// Phones: a compact four-across stepper (dot over a short title), with the
// selected stage's subtitle spelled out underneath, so all four stay visible.
const SHORT = ["Pretrain", "SFT", "Prefer\u00adences", "RL"];
function NarrowRail({ stage, setStage }) {
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 4 }} role="group" aria-label="Training stage">
        {STAGES.map((st, i) => {
          const on = i === stage, done = i < stage;
          return (
            <button key={st.title} type="button" onClick={() => setStage(i)} aria-pressed={on} aria-label={`${i + 1}: ${st.title}`}
              style={{
                cursor: "pointer", padding: "6px 2px 7px", borderRadius: 8, minHeight: 52, minWidth: 0,
                display: "flex", flexDirection: "column", alignItems: "center", gap: 4,
                background: on ? C.raised : "transparent", color: C.ink,
                borderStyle: "solid", borderWidth: "4px 1px 1px",
                borderColor: `${on || done ? C.apple : C.line} ${on ? C.apple : C.line} ${on ? C.apple : C.line}`,
              }}>
              <StageDot i={i} on={on} done={done} />
              <span style={{ fontFamily: "var(--font-serif)", fontWeight: 700, fontSize: 13, lineHeight: 1.15, textAlign: "center", hyphens: "manual", maxWidth: "100%" }}>{SHORT[i]}</span>
            </button>
          );
        })}
      </div>
      <div className="caption" style={{ textAlign: "center" }}>
        <b style={{ color: C.ink }}>{STAGES[stage].title}</b> · {STAGES[stage].sub}
      </div>
    </div>
  );
}

export function Visual() {
  const [stage, setStage] = useState(0);
  const s = STAGES[stage];
  const w = WEIGHTS[stage];
  const narrow = useNarrow();
  return (
    <div className="stack" style={{ gap: 14 }}>
      {/* rail */}
      {narrow ? <NarrowRail stage={stage} setStage={setStage} /> : (
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))", gap: 6 }} role="group" aria-label="Training stage">
        {STAGES.map((st, i) => {
          const on = i === stage, done = i < stage;
          return (
            <button key={st.title} type="button" onClick={() => setStage(i)} aria-pressed={on}
              style={{
                textAlign: "left", cursor: "pointer", padding: "8px 10px", borderRadius: 8,
                background: on ? C.raised : "transparent", color: C.ink,
                borderStyle: "solid", borderWidth: "4px 1px 1px",
                borderColor: `${on || done ? C.apple : C.line} ${on ? C.apple : C.line} ${on ? C.apple : C.line}`,
              }}>
              <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <StageDot i={i} on={on} done={done} />
                <span style={{ fontFamily: "var(--font-serif)", fontWeight: 700, fontSize: 14 }}>{st.title}</span>
              </span>
              <span style={{ display: "block", fontFamily: "var(--font-mono)", fontSize: 11, color: C.muted, marginTop: 3 }}>{st.sub}</span>
            </button>
          );
        })}
      </div>
      )}

      {/* what this stage trains on */}
      {narrow ? (
        <div style={{ display: "grid", gridTemplateColumns: "auto minmax(0, 1fr)", gap: "6px 12px", alignItems: "baseline", background: C.surface2, borderRadius: 8, padding: "9px 12px" }}>
          {[["data", s.data], ["scale", s.scale], ["objective", s.loss]].map(([k, v]) => (
            <Fragment key={k}>
              <span className="label">{k}</span>
              <span style={{ fontSize: 14, lineHeight: 1.35, color: C.ink }}>{v}</span>
            </Fragment>
          ))}
        </div>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 10, background: C.surface2, borderRadius: 8, padding: "10px 12px" }}>
          <Fact k="data" v={s.data} />
          <Fact k="scale" v={s.scale} />
          <Fact k="objective" v={s.loss} />
        </div>
      )}

      <div className="row" style={{ gap: "4px 12px", alignItems: "center" }}>
        <svg viewBox={`0 0 ${W_N * 8} 14`} style={{ width: 290, maxWidth: "100%", flex: "none" }} aria-hidden="true">
          {w.map((v, i) => (
            <rect key={i} x={i * 8} y={1} width={6.5} height={12} rx={1.5} fill={C.violet} opacity={v} style={{ transition: "opacity 0.5s" }} />
          ))}
        </svg>
        <span className="caption">
          sample weights θ<sub style={{ fontSize: 11 }}>{stage}</sub>: same architecture, {stage === 0 ? "values learned from scratch" : "values nudged again"}
        </span>
      </div>

      {/* stage-specific illustration */}
      {stage === 0 && (
        <div className="stack" style={{ gap: 8 }}>
          <Label>every token is a training target</Label>
          <TokenStrip tokens={PRE_TOKENS} />
          <StripLegend />
        </div>
      )}
      {stage === 1 && (
        <div className="stack" style={{ gap: 8 }}>
          <Label>one SFT example: grade only the reply</Label>
          <TokenStrip tokens={SFT_TOKENS} />
          <StripLegend masked />
        </div>
      )}
      {stage === 2 && <PrefLab />}

      {/* same prompt, evolving answer */}
      <div>
        <Label style={{ marginBottom: 5 }}>same prompt, this stage's model</Label>
        <div style={{ background: C.raised, border: `1px solid ${C.line}`, borderLeft: `3px solid ${C.apple}`, borderRadius: 8, padding: "10px 14px" }}>
          <div style={{ fontSize: 14, color: C.ink2, marginBottom: 6 }}><span className="label" style={{ marginRight: 8 }}>prompt</span>{PROMPT}</div>
          <div style={{ height: 1, background: C.line2, margin: "0 0 8px" }} />
          <div style={{ fontFamily: "var(--font-serif)", fontSize: 15.5, lineHeight: 1.5, color: C.ink }}>{s.out}</div>
        </div>
        <div className="caption" style={{ marginTop: 6 }}>{s.note}</div>
      </div>
    </div>
  );
}

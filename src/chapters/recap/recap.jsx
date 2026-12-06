import { Fragment, useRef, useState } from "react";
import { C } from "../../theme.js";
import { STEPS } from "../../content.js";
import { useAnimationFrame, useElementWidth, useCoarsePointer } from "../../lib/hooks.js";
import { Term, Button, Label, Segmented } from "../../ui/index.js";

export const meta = {
  title: "The whole pipeline",
  lede: "Every stage, from text in to answer out — and how it was trained.",
  layout: "wide",
};

export function Body() {
  const coarse = useCoarsePointer();
  return (
    <>
      <p>
        <b>In one breath:</b> the model splits text into <Term k="token">tokens</Term>, turns each into a <Term k="vector">vector</Term>,
        and marks its position by rotation. <Term k="attention">Attention</Term> blends in the tokens that matter, so “apple” after
        “orchard” drifts toward fruit; an <Term k="MLP">MLP</Term> refines each vector and recalls what it knows; a tall stack of these
        blocks repeats the refinement. The final vector is scored against the whole vocabulary, one token is <b>sampled</b>, appended,
        and the loop runs again.
      </p>
      <p>
        None of that was programmed by hand. <Term k="pretraining">Pretraining</Term> on next-token prediction set every weight;
        supervised examples and preference or reward training turned the autocomplete into an assistant; and small adapters such as
        LoRA tailor it cheaply. Tools and retrieval feed it facts its weights lack; quantisation and prompt caching make it
        affordable to run; and evaluations check it does what it should. {coarse ? "Tap" : "Hover or focus"} any stage for a one-line reminder, or press play to follow one token through.
      </p>
    </>
  );
}

// ---------------------------------------------------------------------------
// Pipeline data. Each node links to its step. `ex` follows our running
// example: "From the orchard, I'd like an apple" -> "pie".
// ---------------------------------------------------------------------------
const INFER = [
  { id: "tok", step: "tokens", n: 1, label: "Tokenise", sub: "text → tokens", sum: "Text is cut into tokens: word pieces from a fixed vocabulary, each with an ID.", ex: "From · the · orchard · , · I · 'd · like · an · apple" },
  { id: "emb", step: "embeddings", n: 2, label: "Embed", sub: "token → vector", sum: "Each token ID looks up a learned vector: a point where nearby means similar.", ex: "apple → [0.21, −0.73, 0.05, …], halfway between fruit and computers" },
  { id: "pos", step: "position", n: 3, label: "Position", sub: "rotate by place", sum: "RoPE rotates queries and keys by an angle set by position, so order is visible.", ex: "apple is token 9: rotated by 9 steps of every angle" },
  { id: "att", step: "attention", n: 4, label: "Attention", sub: "look back, blend", sum: "Each token compares its query with earlier keys and blends in their values.", ex: "“apple” attends to “orchard” and pulls toward the fruit meaning", group: true },
  { id: "mlp", step: "block", n: 5, label: "MLP", sub: "refine, recall", sum: "A small two-layer neural network, run on each token separately, refines the vector and adds stored knowledge.", ex: "adds fruit-apple facts: sweet, baked, picked in autumn", group: true },
  { id: "out", step: "generation", n: 6, label: "Unembed", sub: "vector → logits", sum: "The last vector is dotted with every vocabulary row; softmax turns scores into probabilities.", ex: "pie 31% · tree 12% · crumble 9% · laptop 1% …" },
  { id: "smp", step: "sampling", n: 7, label: "Sample", sub: "pick one token", sum: "Temperature and top-p shape the distribution, then one token is drawn.", ex: "temperature 0.8, top-p 0.9 → draws “pie”" },
  { id: "loop", step: "context-window", n: 8, label: "Loop", sub: "append, repeat", sum: "The new token is appended and the whole pass runs again, within the context window.", ex: "From the orchard, I'd like an apple pie → next token…" },
];
const BLOCK = { id: "blk", step: "block", n: "4–5", label: "Transformer block × N", sub: "", sum: "Attention + MLP make one block; dozens are stacked, each adding its result to the residual stream.", ex: "after many blocks, the vector at “apple” firmly means the fruit", extra: { step: "context", label: "see also" } };

const TRAIN = [
  { id: "pre", step: "learning", n: "A", label: "Pretraining", sub: "predict the next token", sum: "Trillions of tokens of text; every wrong guess nudges every weight a little (via backpropagation).", ex: "learns that after “orchard”, apple means fruit", extra: { step: "backprop", label: "how: backprop" } },
  { id: "sft", step: "alignment", n: "B", label: "SFT", sub: "learn the assistant format", sum: "Fine-tune on curated prompt → ideal-answer pairs so it answers instead of rambling on.", ex: "“Recommend an apple for baking” → a helpful, direct reply" },
  { id: "rl", step: "rl", n: "C", label: "Preferences / RL", sub: "reward what's better", sum: "Preference pairs (RLHF, DPO) and checkable rewards push it toward better answers.", ex: "the clear, correct recipe beats the waffly one" },
  { id: "lora", step: "lora", n: "D", label: "LoRA fine-tunes", sub: "cheap add-ons", sum: "Freeze the model, train a tiny low-rank adapter for a niche, swap it in when needed.", ex: "an orchard adapter for a farming assistant", optional: true },
];

const ALL = [...INFER, BLOCK, ...TRAIN];
const stepTitle = (id) => {
  try { return STEPS.find((s) => s.id === id)?.mod.meta.title || id; } catch { return id; }
};

const CSS = `
.recap-lane { display: flex; align-items: stretch; gap: 6px; }
.recap-arrow { align-self: center; color: var(--muted); font-size: 15px; flex: 0 0 auto; }
.recap-node {
  flex: 1 1 0; min-width: 0; display: flex; flex-direction: column; gap: 2px; text-decoration: none; color: var(--ink);
  background: var(--raised); border: 1.5px solid var(--line); border-radius: 10px; padding: 9px 10px 10px;
  transition: border-color .2s, background .2s, transform .2s;
}
.recap-node:hover, .recap-node:focus-visible { border-color: var(--ink-2); transform: translateY(-1px); }
.recap-node.is-now { border-color: var(--amber); background: var(--amber-tint); }
.recap-node.is-optional { border-style: dashed; }
.recap-node .n { font-family: var(--font-mono); font-size: 11px; color: var(--muted); }
.recap-node .l { font-family: var(--font-serif); font-weight: 700; font-size: 16px; line-height: 1.15; }
.recap-node .s { font-size: 12px; color: var(--ink-2); line-height: 1.3; }
.recap-group {
  flex: 2.3 1 0; min-width: 0; display: flex; flex-direction: column; gap: 6px; padding: 6px; border-radius: 12px;
  border: 1.5px solid var(--violet); background: var(--violet-tint);
}
.recap-group .recap-lane { flex: 1; }
.recap-group-head { white-space: nowrap; display: flex; justify-content: space-between; gap: 8px; font-family: var(--font-mono); font-size: 11px; color: var(--ink-2); padding: 0 4px; }
.recap-group-head a { color: var(--ink); font-weight: 700; text-decoration: none; border-bottom: 1px dotted var(--violet); }
.recap-loop { height: 16px; margin: 0 6% 0; border: 1.5px dashed var(--line); border-top: 0; border-radius: 0 0 14px 14px; position: relative; }
.recap-loop span { position: absolute; left: 50%; bottom: -9px; transform: translateX(-50%); background: var(--surface); padding: 0 8px; font-family: var(--font-mono); font-size: 11px; color: var(--muted); white-space: nowrap; }
.recap-bridge { display: flex; align-items: center; gap: 10px; font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); }
.recap-bridge::before, .recap-bridge::after { content: ""; flex: 1; border-top: 1.5px dashed var(--line); }
.recap-detail { min-height: 92px; }
.recap-beyond { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 10px 18px; margin: 8px 0 0; padding: 0; list-style: none; font-size: 13.5px; line-height: 1.45; color: var(--ink-2); }
.recap-beyond b { color: var(--ink); }
.recap-beyond a { color: var(--ink); text-decoration: underline dotted var(--violet); text-underline-offset: 3px; }
@media (max-width: 760px) {
  .recap-lane { flex-direction: column; }
  .recap-arrow { transform: rotate(90deg); }
  .recap-node { flex: 0 0 auto; display: grid; grid-template-columns: 26px 1fr; column-gap: 8px; }
  .recap-node .n { grid-row: span 2; align-self: center; font-size: 12px; }
  .recap-group { flex: 0 0 auto; }
  .recap-loop { display: none; }
}
/* inline links: vertical padding grows the tap box without moving the text */
.recap-beyond a { padding: 10px 0; }
@media (pointer: coarse) {
  .recap-group-head a { display: inline-flex; align-items: center; min-height: 36px; margin: -10px 0; }
}
/* phones: one lane at a time, as a vertical list with the detail opened under the current stage */
.rn-lane { display: flex; flex-direction: column; gap: 0; }
.rn-node {
  display: grid; grid-template-columns: 28px 1fr auto; align-items: center; column-gap: 8px; width: 100%; text-align: left;
  font: inherit; color: var(--ink); background: var(--raised); border: 1.5px solid var(--line); border-radius: 10px;
  padding: 8px 10px; min-height: 48px; cursor: pointer;
}
.rn-node.is-optional { border-style: dashed; }
.rn-node.is-sel { border-color: var(--ink-2); }
.rn-node.is-now { border-color: var(--amber); background: var(--amber-tint); }
.rn-node .n { font-family: var(--font-mono); font-size: 12px; color: var(--muted); text-align: center; }
.rn-node .l { font-family: var(--font-serif); font-weight: 700; font-size: 16px; line-height: 1.15; }
.rn-node .s { font-size: 12.5px; color: var(--ink-2); line-height: 1.3; }
.rn-node > span:nth-child(2) { line-height: 1.25; }
.rn-node .chev { font-size: 14px; color: var(--muted); transition: transform .2s; }
.rn-node[aria-expanded="true"] .chev { transform: rotate(90deg); }
.rn-detail { margin: 6px 0 0 14px; padding: 8px 12px 4px; border-left: 3px solid var(--amber); background: var(--surface-2); border-radius: 0 8px 8px 0; font-size: 14px; line-height: 1.5; }
.rn-detail .ex { font-family: var(--font-mono); font-size: 12.5px; color: var(--ink-2); margin-top: 4px; }
.rn-detail a { display: flex; align-items: center; min-height: 38px; font-family: var(--font-mono); font-size: 12px; color: var(--ink); text-decoration: none; }
.rn-detail a span { border-bottom: 1px dotted var(--violet); }
.rn-arrow { text-align: center; color: var(--muted); font-size: 13px; line-height: 1; padding: 3px 0; }
.rn-group { border: 1.5px solid var(--violet); background: var(--violet-tint); border-radius: 12px; padding: 0 6px 6px; }
.rn-group-head { display: flex; justify-content: space-between; align-items: center; font-family: var(--font-mono); font-size: 12px; color: var(--ink-2); padding: 0 4px; }
.rn-group-head a { display: inline-flex; align-items: center; min-height: 38px; color: var(--ink); font-weight: 700; text-decoration: none; }
.rn-group-head a span { border-bottom: 1px dotted var(--violet); }
.rn-foot { font-family: var(--font-mono); font-size: 12px; color: var(--muted); text-align: center; padding-top: 6px; }
.rn-more summary { display: flex; align-items: center; min-height: 40px; cursor: pointer; font-family: var(--font-mono); font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
@media (prefers-reduced-motion: reduce) { .rn-node .chev { transition: none; } }
@media (prefers-reduced-motion: reduce) { .recap-node { transition: none; } .recap-node:hover { transform: none; } }
`;

function Node({ d, now, onShow }) {
  return (
    <a href={`#/${d.step}`} className={`recap-node ${now ? "is-now" : ""} ${d.optional ? "is-optional" : ""}`}
      onMouseEnter={() => onShow(d.id)} onFocus={() => onShow(d.id)} aria-describedby="recap-detail"
      aria-label={`${d.label}: ${d.sum}`}>
      <span className="n">{d.n}</span>
      <span>
        <span className="l">{d.label}</span>
        <span className="s" style={{ display: "block" }}>{d.sub}{d.optional ? " · optional" : ""}</span>
      </span>
    </a>
  );
}
function BeyondList() {
  return (
    <ul className="recap-beyond">
      <li><b>Scaling laws.</b> Loss falls smoothly and predictably as parameters, data and compute grow, which is how labs plan training runs.</li>
      <li><b>Mixture of experts.</b> A router sends each token to a few of many MLPs: more knowledge for the same compute (touched on in <a href="#/block">the block step</a>).</li>
      <li><b>Quantisation and inference tricks.</b> Fewer bits per weight, KV caching, batching, and drafting several tokens at once to check in parallel.</li>
      <li><b>Multimodality.</b> Images and audio cut into patches or frames and embedded as tokens alongside text.</li>
      <li><b>Tool use and agents.</b> The model writes a call (search, code, a calculator), reads the result back as tokens, and keeps going in a loop.</li>
    </ul>
  );
}
function Beyond() {
  return (
    <div style={{ borderTop: `1px solid ${C.line2}`, paddingTop: 12 }}>
      <Label>Still beyond this explainer</Label>
      <BeyondList />
    </div>
  );
}
const Arrow = () => <span className="recap-arrow" aria-hidden="true">→</span>;

function WideVisual() {
  const [hover, setHover] = useState(null);
  const [play, setPlay] = useState(null); // { lane: "infer" | "train", i }
  const acc = useRef(0);
  const lane = play?.lane === "train" ? TRAIN : INFER;

  useAnimationFrame((dt) => {
    acc.current += dt;
    if (acc.current < 1.6) return;
    acc.current = 0;
    if (play.i + 1 >= lane.length) setPlay({ ...play, done: true });
    else setPlay({ ...play, i: play.i + 1 });
  }, !!play && !play.done);

  const start = (which) => { acc.current = 0; setHover(null); setPlay({ lane: which, i: 0 }); };
  const stepBy = (k) => {
    if (!play) return;
    const i = Math.max(0, Math.min(lane.length - 1, play.i + k));
    acc.current = 0;
    setPlay({ ...play, i, done: true });
  };
  const nowId = play ? lane[play.i].id : null;
  const shownId = play && !play.done ? nowId : hover || nowId;
  const shown = ALL.find((d) => d.id === shownId);
  const pre = INFER.slice(0, 3), grp = INFER.slice(3, 5), post = INFER.slice(5);

  return (
    <div className="stack" style={{ gap: 16 }} onMouseLeave={() => setHover(null)}>
      <style>{CSS}</style>

      <div className="row" style={{ justifyContent: "space-between" }}>
        <div className="row">
          <Button small onClick={() => start("infer")}>▶ Follow one token</Button>
          <Button small variant="secondary" onClick={() => start("train")}>▶ Follow training</Button>
        </div>
        <div className="row" style={{ gap: 6 }}>
          <Button small variant="secondary" onClick={() => stepBy(-1)} disabled={!play || play.i === 0} aria-label="previous stage" style={{ minWidth: 38 }}>‹</Button>
          <span className="caption" style={{ minWidth: 54, textAlign: "center" }}>{play ? `${play.i + 1} / ${lane.length}` : "–"}</span>
          <Button small variant="secondary" onClick={() => stepBy(1)} disabled={!play || play.i === lane.length - 1} aria-label="next stage" style={{ minWidth: 38 }}>›</Button>
        </div>
      </div>

      {/* inference lane */}
      <div>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
          <Label style={{ color: C.ink }}>Inference · every time it writes a token</Label>
          <span className="caption">milliseconds per token</span>
        </div>
        <div className="recap-lane">
          {pre.map((d) => <Fragment key={d.id}><Node d={d} now={nowId === d.id} onShow={setHover} /><Arrow /></Fragment>)}
          <div className="recap-group">
            <div className="recap-group-head">
              <a href={`#/${BLOCK.step}`} onMouseEnter={() => setHover("blk")} onFocus={() => setHover("blk")}>block × N</a>
              <span>N ≈ 30–100</span>
            </div>
            <div className="recap-lane">
              <Node d={grp[0]} now={nowId === grp[0].id} onShow={setHover} /><Arrow /><Node d={grp[1]} now={nowId === grp[1].id} onShow={setHover} />
            </div>
          </div>
          {post.map((d) => <Fragment key={d.id}><Arrow /><Node d={d} now={nowId === d.id} onShow={setHover} /></Fragment>)}
        </div>
        <div className="recap-loop" aria-hidden="true"><span>↺ the new token goes back in</span></div>
      </div>

      <div className="recap-bridge">↑ training sets the weights that inference uses ↑</div>

      {/* training lane */}
      <div>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
          <Label style={{ color: C.ink }}>Training · once, before you ever chat</Label>
          <span className="caption">weeks to months of compute</span>
        </div>
        <div className="recap-lane">
          {TRAIN.map((d, i) => <Fragment key={d.id}>{i > 0 && <Arrow />}<Node d={d} now={nowId === d.id} onShow={setHover} /></Fragment>)}
        </div>
      </div>

      {/* detail */}
      <div id="recap-detail" className="callout recap-detail" aria-live="polite" style={{ "--callout": shown ? C.amber : C.line }}>
        {shown ? (
          <>
            <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
              <span className="label" style={{ color: C.ink }}>{shown.n} · {shown.label}</span>
              <a href={`#/${shown.step}`} className="caption" style={{ color: C.ink2 }}>open “{stepTitle(shown.step)}” →</a>
            </div>
            <div style={{ margin: "4px 0 6px" }}>{shown.sum}</div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 12.5, color: C.ink2 }}>
              <span style={{ color: C.apple, fontWeight: 700 }}>apple ›</span> {shown.ex}
            </div>
            {shown.extra && <a href={`#/${shown.extra.step}`} className="caption" style={{ color: C.ink2 }}>{shown.extra.label}: “{stepTitle(shown.extra.step)}” →</a>}
          </>
        ) : (
          <div className="caption" style={{ fontSize: 12.5 }}>
            Hover or tab to any stage for a one-line summary and what happens to our example,
            “From the orchard, I'd like an apple”. Click a stage to open its step.
          </div>
        )}
      </div>

      <Beyond />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Phones: one lane at a time (Inference / Training), a compact vertical list,
// and the detail opens right under the current stage. Tapping a stage selects
// it; the detail holds the link to its step.
// ---------------------------------------------------------------------------
function NarrowNode({ d, open, now, onTap }) {
  return (
    <div>
      <button type="button" className={`rn-node ${now ? "is-now" : ""} ${open ? "is-sel" : ""} ${d.optional ? "is-optional" : ""}`}
        aria-expanded={open} onClick={() => onTap(d.id)}>
        <span className="n">{d.n}</span>
        <span>
          <span className="l">{d.label}</span>
          {d.sub && <span className="s"> · {d.sub}{d.optional ? " (optional)" : ""}</span>}
        </span>
        <span className="chev" aria-hidden="true">›</span>
      </button>
      {open && (
        <div className="rn-detail" aria-live="polite">
          <div>{d.sum}</div>
          <div className="ex"><span style={{ color: C.apple, fontWeight: 700 }}>apple ›</span> {d.ex}</div>
          <a href={`#/${d.step}`}><span>open “{stepTitle(d.step)}”</span>&nbsp;→</a>
          {d.extra && <a href={`#/${d.extra.step}`} style={{ marginTop: -8 }}><span>also: “{stepTitle(d.extra.step)}”</span>&nbsp;→</a>}
        </div>
      )}
    </div>
  );
}

function NarrowVisual() {
  const [laneKey, setLaneKey] = useState("infer");
  const [sel, setSel] = useState(null);
  const [play, setPlay] = useState(null); // { i, done }
  const acc = useRef(0);
  const lane = laneKey === "train" ? TRAIN : INFER;

  useAnimationFrame((dt) => {
    acc.current += dt;
    if (acc.current < 2.2) return;
    acc.current = 0;
    if (play.i + 1 >= lane.length) setPlay({ ...play, done: true });
    else setPlay({ ...play, i: play.i + 1 });
  }, !!play && !play.done);

  const switchLane = (k) => { setLaneKey(k); setPlay(null); setSel(null); };
  const start = () => { acc.current = 0; setSel(null); setPlay({ i: 0 }); };
  const stepBy = (k) => {
    const cur = play ? play.i : lane.findIndex((d) => d.id === sel);
    const i = Math.max(0, Math.min(lane.length - 1, cur + k));
    acc.current = 0; setSel(null); setPlay({ i, done: true });
  };
  const tap = (id) => {
    const i = lane.findIndex((d) => d.id === id);
    if (i < 0) { setPlay(null); setSel(sel === id ? null : id); return; } // the block header
    const openNow = play ? lane[play.i].id === id : sel === id;
    if (openNow) { setPlay(null); setSel(null); } else { acc.current = 0; setSel(null); setPlay({ i, done: true }); }
  };
  const openId = play ? lane[play.i].id : sel;
  const cur = play ? play.i : -1;
  const node = (d) => <NarrowNode key={d.id} d={d} open={openId === d.id} now={play && openId === d.id} onTap={tap} />;
  const arrow = (k) => <div key={k} className="rn-arrow" aria-hidden="true">↓</div>;

  return (
    <div className="stack" style={{ gap: 12, maxWidth: 620, margin: "0 auto" }}>
      <style>{CSS}</style>
      <Segmented ariaLabel="which pipeline" value={laneKey} onChange={switchLane}
        options={[{ value: "infer", label: "Inference" }, { value: "train", label: "Training" }]} />
      <div className="caption" style={{ marginTop: -4 }}>
        {laneKey === "infer" ? "Every time it writes a token · milliseconds." : "Once, before you ever chat · weeks to months."} Tap a stage to open it.
      </div>
      <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
        <Button small onClick={start} style={{ flex: "1 1 auto" }}>▶ {laneKey === "infer" ? "Follow one token" : "Follow training"}</Button>
        <Button small variant="secondary" onClick={() => stepBy(-1)} disabled={cur <= 0 && !sel} aria-label="previous stage" style={{ minWidth: 42, minHeight: 40 }}>‹</Button>
        <span className="caption" style={{ minWidth: 40, textAlign: "center" }}>{cur >= 0 ? `${cur + 1}/${lane.length}` : "–"}</span>
        <Button small variant="secondary" onClick={() => stepBy(1)} disabled={cur === lane.length - 1} aria-label="next stage" style={{ minWidth: 42, minHeight: 40 }}>›</Button>
      </div>

      {laneKey === "infer" ? (
        <div className="rn-lane">
          {INFER.slice(0, 3).flatMap((d, i) => [node(d), arrow(`a${i}`)])}
          <div className="rn-group">
            <div className="rn-group-head">
              <a href={`#/${BLOCK.step}`}><span>block × N</span>&nbsp;→</a>
              <span>repeated N ≈ 30–100×</span>
            </div>
            {node(INFER[3])}{arrow("ag")}{node(INFER[4])}
          </div>
          {INFER.slice(5).flatMap((d, i) => [arrow(`b${i}`), node(d)])}
          <div className="rn-foot">↺ the new token goes back in at step 1</div>
        </div>
      ) : (
        <div className="rn-lane">
          {TRAIN.flatMap((d, i) => (i ? [arrow(`t${i}`), node(d)] : [node(d)]))}
          <div className="rn-foot">↓ these set the weights that inference uses</div>
        </div>
      )}

      <details className="rn-more" style={{ borderTop: `1px solid ${C.line2}`, paddingTop: 4 }}>
        <summary>Still beyond this explainer ›</summary>
        <BeyondList />
      </details>
    </div>
  );
}

// The horizontal two-lane board needs ~860px; below that (phones, phone landscape,
// tablets) the one-lane-at-a-time vertical list reads far better than a squeezed board.
export function Visual() {
  const [measure, width] = useElementWidth(1000);
  return <div ref={measure} style={{ width: "100%", minWidth: 0 }}>{width < 860 ? <NarrowVisual /> : <WideVisual />}</div>;
}

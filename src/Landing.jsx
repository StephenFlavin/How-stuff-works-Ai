import { useEffect, useState } from "react";
import { CHAPTERS, STEPS } from "./content.js";
import { C, FONT } from "./theme.js";
import { lerp } from "./lib/math.js";
import { useElementWidth, useReducedMotion, useTween } from "./lib/hooks.js";

// One line per chapter for the journey map (keyed by chapter id).
const BLURBS = {
  text: "How your words become token ids, and the ids become points in space.",
  transformer: "Neurons, attention and position: how “apple” learns which apple it is.",
  generation: "Scoring every possible next token, sampling one, and how much the model can see.",
  learning: "Loss, gradient descent, backpropagation, and why bigger models improve predictably.",
  assistant: "Fine-tuning, preferences, RL, LoRA, tools, MCP and retrieval.",
  practice: "Quantisation, what a request really costs (cached tokens!), and how models are tested.",
  recap: "The whole pipeline on one screen.",
};

// The hero demo: where does "apple" land, given its context?
// t = how far toward the company meaning (0 = fruit, 1 = company). Illustrative.
const CONTEXTS = [
  { id: "bare", words: ["apple"], t: 0.5, note: "On its own, apple sits between the two meanings." },
  { id: "pie", words: ["I", "baked", "an", "apple", "pie"], clues: ["baked"], t: 0.1, note: "“baked” comes first, so attention pulls apple toward the fruit." },
  { id: "laptop", words: ["my", "new", "Apple", "laptop"], clues: ["new"], t: 0.86, note: "“my new” plus the capital A: the company is likely, even before “laptop”." },
  { id: "day", words: ["an", "apple", "a", "day"], clues: [], t: 0.3, note: "Little to go on yet, but the phrase leans fruit." },
  { id: "chip", words: ["the", "latest", "Apple", "chip"], clues: ["latest"], t: 0.9, note: "“the latest” and a capital A: a product, so the company." },
  { id: "juicy", words: ["the", "apple", "was", "juicy"], clues: [], t: 0.47, note: "The clue “juicy” comes after apple, and the model only looks back, so apple itself stays undecided." },
];

const FRUIT = [["pear", 0.08, 0.28], ["cherry", 0.17, 0.72], ["orchard", 0.05, 0.55], ["pie", 0.22, 0.18], ["juice", 0.27, 0.86]];
const TECH = [["iPhone", 0.92, 0.25], ["Mac", 0.8, 0.14], ["laptop", 0.95, 0.6], ["chip", 0.76, 0.84], ["software", 0.86, 0.43]];

function HeroDemo() {
  const reduced = useReducedMotion();
  const [setEl, width] = useElementWidth(520);
  const [idx, setIdx] = useState(1);
  const [auto, setAuto] = useState(!reduced);
  const ctx = CONTEXTS[idx];
  const t = useTween(ctx.t, 5);

  useEffect(() => {
    if (!auto || reduced) return undefined;
    const id = setInterval(() => setIdx((i) => (i + 1) % CONTEXTS.length), 3200);
    return () => clearInterval(id);
  }, [auto, reduced]);

  const pick = (i) => { setAuto(false); setIdx(i); };

  const W = Math.max(260, width);
  const H = Math.round(Math.min(300, Math.max(210, W * 0.52)));
  const pad = 16;
  const px = (x) => pad + x * (W - 2 * pad);
  const py = (y) => 26 + y * (H - 52);
  const ax = px(lerp(0.33, 0.67, t));
  const ay = py(0.5 - Math.sin(Math.PI * t) * 0.12);
  const near = [...FRUIT.map((w) => [...w, C.fruit]), ...TECH.map((w) => [...w, C.tech])]
    .map(([word, x, y, col]) => ({ word, x: px(x), y: py(y), col, d: Math.hypot(px(x) - ax, py(y) - ay) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, 2);
  const fruitPct = Math.round((1 - t) * 100);

  return (
    <div className="lp-demo">
      <div className="lp-demo-head">
        <span className="lp-eyebrow">Try it · which apple?</span>
        {auto && !reduced && <button className="lp-link" onClick={() => setAuto(false)}>Pause</button>}
      </div>
      <div className="lp-chips" role="group" aria-label="Choose a sentence">
        {CONTEXTS.map((c, i) => (
          <button key={c.id} className={`lp-chip ${i === idx ? "is-on" : ""}`} aria-pressed={i === idx} onClick={() => pick(i)}>
            {c.words.join(" ")}
          </button>
        ))}
      </div>

      <div ref={setEl} style={{ width: "100%", minWidth: 0 }}>
        <svg width={W} height={H} style={{ display: "block" }} role="img"
          aria-label={`Meaning map: in “${ctx.words.join(" ")}”, apple sits ${fruitPct}% toward the fruit meaning.`}>
          <rect x={0.5} y={0.5} width={W - 1} height={H - 1} rx={8} fill={C.surface2} stroke={C.line2} />
          <text x={pad} y={18} fontSize={11} fontFamily={FONT.mono} fill={C.fruit} fontWeight={700}>FRUIT</text>
          <text x={W - pad} y={18} fontSize={11} fontFamily={FONT.mono} fill={C.tech} fontWeight={700} textAnchor="end">COMPANY</text>
          {near.map((n) => (
            <line key={n.word} x1={ax} y1={ay} x2={n.x} y2={n.y} stroke={n.col} strokeWidth={1.5} strokeDasharray="3 4" opacity={0.8} />
          ))}
          {[...FRUIT.map((w) => [...w, C.fruit]), ...TECH.map((w) => [...w, C.tech])].map(([word, x, y, col]) => (
            <g key={word}>
              <circle cx={px(x)} cy={py(y)} r={5} fill={col} stroke={C.surface} strokeWidth={2} />
              <text x={px(x) + (x > 0.5 ? -9 : 9)} y={py(y) + 4} fontSize={13} fill={C.ink2} textAnchor={x > 0.5 ? "end" : "start"}
                paintOrder="stroke" stroke={C.surface2} strokeWidth={4} strokeLinejoin="round">{word}</text>
            </g>
          ))}
          <circle cx={ax} cy={ay} r={16} fill={C.apple} opacity={0.14} />
          <circle cx={ax} cy={ay} r={8} fill={C.apple} stroke={C.surface} strokeWidth={2.5} />
          <text x={ax} y={ay - 16} fontSize={15} fontWeight={700} fill={C.ink} textAnchor="middle" fontFamily={FONT.serif}
            paintOrder="stroke" stroke={C.surface2} strokeWidth={5} strokeLinejoin="round">apple</text>
        </svg>
      </div>

      <div className="lp-meter" aria-hidden="true">
        <span style={{ width: `${fruitPct}%`, background: C.fruit }} />
        <span style={{ width: `${100 - fruitPct}%`, background: C.tech }} />
      </div>
      <div className="lp-meter-labels">
        <span>fruit {fruitPct}%</span>
        <span>company {100 - fruitPct}%</span>
      </div>
      <p className="lp-sentence">
        {ctx.words.map((w, i) => {
          const isApple = w.toLowerCase() === "apple";
          const isClue = ctx.clues?.includes(w);
          return (
            <span key={i}>
              {i > 0 && " "}
              <span className={isApple ? "lp-w-apple" : isClue ? "lp-w-clue" : ""}>{w}</span>
            </span>
          );
        })}
      </p>
      <p className="lp-note">{ctx.note}</p>
      <p className="lp-small">Positions are illustrative. Chapter 2 shows the real mechanism: attention.</p>
    </div>
  );
}

function nextToRead(visited) {
  if (!visited.size) return null;
  const lastIdx = Math.max(...STEPS.filter((s) => visited.has(s.id)).map((s) => s.index));
  const after = STEPS.slice(lastIdx + 1).find((s) => !visited.has(s.id));
  const any = after || STEPS.find((s) => !visited.has(s.id));
  return any || null;
}

export default function Landing({ visited, theme, toggleTheme }) {
  const first = STEPS[0];
  const resume = nextToRead(visited);
  const readCount = STEPS.filter((s) => visited.has(s.id)).length;

  return (
    <div className="landing">
      <header className="lp-top">
        <a className="brand" href="#/">
          <span className="brand-title">Apple in space<span className="dot">.</span></span>
          <span className="brand-sub">how large language models work</span>
        </a>
        <button className="icon-btn" onClick={toggleTheme} aria-label="Toggle dark mode">
          {theme === "dark" ? "☀ Light" : "☾ Dark"}
        </button>
      </header>

      <main className="lp-main">
        <section className="lp-hero">
          <div className="lp-hero-text">
            <div className="kicker">An interactive explainer</div>
            <h1 className="lp-title">How large language models work</h1>
            <p className="lp-lede">
              Follow one ambiguous word, <b className="lp-w-apple">apple</b>, from the moment you type it to the
              answer that comes back, then see how the model was trained to give it and what it costs to run.
            </p>
            <div className="lp-cta">
              {resume ? (
                <>
                  <a className="btn lp-btn" href={`#/${resume.id}`}>Continue: {resume.mod.meta.title} →</a>
                  <a className="btn secondary lp-btn" href={`#/${first.id}`}>Start from the beginning</a>
                </>
              ) : readCount === STEPS.length ? (
                <>
                  <a className="btn lp-btn" href={`#/${STEPS[STEPS.length - 1].id}`}>Revisit the recap →</a>
                  <a className="btn secondary lp-btn" href={`#/${first.id}`}>Start again</a>
                </>
              ) : (
                <a className="btn lp-btn" href={`#/${first.id}`}>Start reading →</a>
              )}
            </div>
            <ul className="lp-facts">
              <li><b>{STEPS.length}</b> steps in <b>{CHAPTERS.length}</b> chapters</li>
              <li>Every step has a visual you can play with</li>
              <li>No maths background needed</li>
              {readCount > 0 && <li><b>{readCount}</b> of {STEPS.length} read on this device</li>}
            </ul>
          </div>
          <HeroDemo />
        </section>

        <section className="lp-journey" aria-labelledby="lp-journey-title">
          <h2 id="lp-journey-title" className="lp-h2">The journey</h2>
          <p className="lp-sub">Read it in order, or jump to whatever you are curious about.<span className="lp-keys"> ← → keys move between steps.</span></p>
          <ol className="lp-chapters">
            {CHAPTERS.map((ch, ci) => {
              const done = ch.steps.filter((s) => visited.has(s.id)).length;
              return (
                <li key={ch.id} className="lp-card">
                  <div className="lp-card-head">
                    <span className="lp-num">{String(ci + 1).padStart(2, "0")}</span>
                    <h3 className="lp-card-title"><a href={`#/${ch.steps[0].id}`}>{ch.title}</a></h3>
                  </div>
                  <p className="lp-blurb">{BLURBS[ch.id]}</p>
                  <ol className="lp-steps">
                    {ch.steps.map((s) => (
                      <li key={s.id} className="lp-step">
                        <a href={`#/${s.id}`} className={visited.has(s.id) ? "is-visited" : ""}>
                          <span className="lp-tick" aria-hidden="true">{visited.has(s.id) ? "✓" : ""}</span>
                          {s.mod.meta.title}
                          {visited.has(s.id) && <span className="sr-only"> (read)</span>}
                        </a>
                      </li>
                    ))}
                  </ol>
                  {done > 0 && (
                    <div className="lp-progress" aria-label={`${done} of ${ch.steps.length} read`}>
                      <span style={{ width: `${(done / ch.steps.length) * 100}%` }} />
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
        </section>

        <footer className="lp-foot">
          Figures in the visuals are illustrative unless a step says otherwise.
          {" "}<a href="https://github.com/StephenFlavin/How-stuff-works-Ai">Source on GitHub</a>
        </footer>
      </main>
    </div>
  );
}

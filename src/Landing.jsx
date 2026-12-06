import { useEffect, useRef, useState } from "react";
import { CHAPTERS, STEPS } from "./content.js";
import { C } from "./theme.js";
import { useReducedMotion, useTween } from "./lib/hooks.js";
import { Scene } from "./chapters/text/Scene.jsx";
import { WORDS, WORD, TECH_C, FRUIT_C, toXYZ, cos } from "./chapters/text/space.js";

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

// The hero: an apple in space. The same toy 3D word space as the embeddings
// and context steps; asking a question pulls apple's meaning toward the
// computer or the fruit neighbourhood. Illustrative values.
const QUESTIONS = [
  { id: "bare", text: "apple", triggers: [], sense: null, pull: 0,
    note: "Related words clump together: computer words on one side, fruit words on the other, unrelated words like river and Tuesday off on their own. On its own, apple floats between the two clumps." },
  { id: "chip", text: "How much faster is the new Apple chip?", triggers: ["faster", "chip", "new"], sense: "tech", pull: 0.72,
    note: "“new”, “faster” and “chip” live in the tech neighbourhood. Attention blends them in, and apple drifts toward computer." },
  { id: "orchard", text: "Is that apple ripe enough to pick from the tree?", triggers: ["ripe", "pick", "tree"], sense: "fruit", pull: 0.74,
    note: "“ripe”, “pick” and “tree” are orchard words, so apple slides toward the fruit." },
  { id: "screen", text: "Does the Apple laptop screen support that software update?", triggers: ["laptop", "screen", "software", "update"], sense: "tech", pull: 0.7,
    note: "“laptop”, “screen” and “software”: unmistakably the company." },
  { id: "pie", text: "Which apple makes the best pie or juice?", triggers: ["pie", "juice"], sense: "fruit", pull: 0.66,
    note: "Baking and juicing: apple settles on the fruit side." },
];

const A = WORD.apple.v;
const senseVec = (q) => {
  if (!q.sense) return A;
  const c = q.sense === "tech" ? TECH_C : FRUIT_C;
  return [0, 1, 2].map((k) => A[k] + q.pull * (c[k] - A[k]));
};
const HERO_CENTER = { x: 0, y: 0.3, z: -0.3 };
const COS_ROWS = [{ id: "computer", color: C.tech }, { id: "fruit", color: C.fruit }];

function Question({ q }) {
  return q.text.split(/(\s+)/).map((part, i) => {
    const w = part.replace(/[^\w']/g, "").toLowerCase();
    const cls = w === "apple" ? "lp-w-apple" : q.triggers.includes(w) ? (q.sense === "tech" ? "lp-w-tech" : "lp-w-fruit") : "";
    return cls ? <span key={i} className={cls}>{part}</span> : part;
  });
}

function HeroDemo() {
  const reduced = useReducedMotion();
  const [idx, setIdx] = useState(1);
  const [auto, setAuto] = useState(!reduced);
  const q = QUESTIONS[idx];
  const target = senseVec(q);
  const v = [useTween(target[0], 4), useTween(target[1], 4), useTween(target[2], 4)];
  const moved = Math.hypot(v[0] - A[0], v[1] - A[1], v[2] - A[2]);

  useEffect(() => {
    if (!auto || reduced) return undefined;
    const id = setInterval(() => setIdx((i) => (i + 1) % QUESTIONS.length), 4200);
    return () => clearInterval(id);
  }, [auto, reduced]);
  const pick = (i) => { setAuto(false); setIdx(i); };

  // phones show the questions as one swipeable row: keep the active one in view
  // by scrolling the row itself (never the page)
  const rowRef = useRef(null);
  useEffect(() => {
    const row = rowRef.current;
    const chip = row?.children[idx];
    if (!row || !chip || row.scrollWidth <= row.clientWidth) return;
    const left = chip.offsetLeft - row.offsetLeft - 12;
    row.scrollTo({ left, behavior: reduced ? "auto" : "smooth" });
  }, [idx, reduced]);

  const triggerWords = new Set(q.triggers);
  const points = [
    ...WORDS.filter((w) => w.group !== "apple").map((w) => {
      const hit = triggerWords.has(w.id), anchor = w.id === "computer" || w.id === "fruit";
      // once apple has moved into a clump, labels of the words right around it would collide with
      // apple's own: their dots stay (the clump is still visible), the sentence and bars name the clues
      const crowded = moved > 0.15 && Math.hypot(w.v[0] - v[0], w.v[1] - v[1], w.v[2] - v[2]) < 0.42;
      // every word keeps a (faded) label so you can see related words clumping together
      return { ...w, dim: !hit && !anchor, ring: hit, bold: hit || anchor, label: crowded ? "" : w.label };
    }),
    { id: "static", label: moved > 0.15 ? "apple on its own" : "", group: "apple", ghost: true, below: true, p: toXYZ(A) },
    { id: "ctx", label: "apple", group: "apple", bold: true, size: 1.25, below: true, p: toXYZ(v) },
  ];
  const lines = [{ a: toXYZ(A), b: toXYZ(v), color: C.apple, dash: "4 4", width: 1.5, opacity: Math.min(1, moved * 6) }];

  return (
    <div className="lp-demo">
      <div className="lp-demo-head">
        <span className="lp-eyebrow">Ask it something · drag to rotate</span>
        {auto && !reduced && <button className="lp-link" onClick={() => setAuto(false)}>Pause</button>}
      </div>
      <div className="lp-chips" role="group" aria-label="Choose a question" ref={rowRef}>
        {QUESTIONS.map((x, i) => (
          <button key={x.id} className={`lp-chip ${i === idx ? "is-on" : ""}`} aria-pressed={i === idx} onClick={() => pick(i)}>
            {x.text}
          </button>
        ))}
      </div>
      <div className="lp-space">
        <Scene points={points} lines={lines} center={HERO_CENTER} height={300} width={520} zoom={0.8} axisLabels={false}
          initialRot={0.12} phoneMaxAspect={0.8}
          ariaLabel={`3D word space: for “${q.text}”, apple sits nearer the ${q.sense === "tech" ? "computer" : q.sense === "fruit" ? "fruit" : "middle"} words. Drag to rotate.`} />
      </div>
      <div className="lp-legend" aria-hidden="true">
        <span><i style={{ background: C.tech }} />computer words</span>
        <span><i style={{ background: C.fruit }} />fruit words</span>
        <span><i style={{ background: C.muted }} />unrelated</span>
      </div>
      <div className="lp-cos" aria-label="How close apple is to each meaning (cosine similarity)">
        {COS_ROWS.map((r) => {
          const val = cos(v, WORD[r.id].v);
          return (
            <div key={r.id} className="lp-cos-row">
              <span>{r.id}</span>
              <span className="lp-cos-track"><span style={{ width: `${Math.max(3, Math.min(1, val) * 100)}%`, background: r.color }} /></span>
              <b>{val.toFixed(2)}</b>
            </div>
          );
        })}
      </div>
      <p className="lp-sentence"><Question q={q} /></p>
      <p className="lp-note">{q.note}</p>
      <p className="lp-small">
        Shown: where apple’s meaning lands by the end of the question. The model only looks back, so clues after the word resolve it
        further along; chapter 2 shows how. Positions are illustrative.
      </p>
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
            <div className="kicker">How large language models work</div>
            <h1 className="lp-title">An apple in space<span className="lp-dot">.</span></h1>
            <p className="lp-lede">
              To a language model, every word is a point in space. <b className="lp-w-apple">apple</b> sits halfway
              between computers and fruit, until your question pulls it one way or the other.
            </p>
            <p className="lp-lede lp-lede-2">
              Follow that one word from the moment you type it to the answer that comes back, then see how the model
              was trained to give it, and what it costs to run.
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

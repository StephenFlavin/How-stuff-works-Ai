import { useState } from "react";
import { C } from "../../theme.js";
import { Term, Segmented } from "../../ui/index.js";
import { NoiseTab } from "./evals-noise.jsx";
import { LeakTab } from "./evals-leak.jsx";
import { JudgeTab } from "./evals-judge.jsx";

export const meta = {
  title: "How do we know it’s good?",
  lede: "Benchmarks, their blind spots, and why a two-point lead can mean nothing.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>Training <Term k="loss">loss</Term> says how well a model predicts text. It does not say whether the model can do your taxes, fix a bug or tell the <b style={{ color: C.fruit }}>fruit</b> from the <b style={{ color: C.tech }}>company</b>. So models are tested on <Term k="benchmark">benchmarks</Term>: fixed sets of questions whose answers can be checked automatically. Maths problems with a final number, code that must pass unit tests, multiple-choice knowledge questions, agentic tasks where the model has to finish a job in a sandbox. The questions must be <b>held out</b>: never seen in training, or the score measures memory.</p>
      <p>A score is a measurement, and measurements are noisy. A benchmark is a sample of all the questions it stands for, so a model that truly gets 72% right will score anywhere from about 63% to 81% on 100 questions. In the first tab, give model B a real three-point edge and see how many questions it takes before “B beats A” holds up run after run. Sampling adds more wobble: at a <Term k="temperature">temperature</Term> above zero the same model gives different answers each run. Coding results are often quoted as <b>pass@1</b> (the first try is right) or <b>pass@k</b> (any of k tries passes), and pass@10 can be far higher than pass@1, so check which one you are reading.</p>
      <p>Benchmarks also wear out. <Term k="contamination">Contamination</Term>: questions published on the web end up in the next model’s training text, and the score climbs while real skill does not (tab 2). <b>Saturation</b>: once every good model scores 90% or more, the test no longer separates them, and a harder one replaces it. The usual check is a fresh set of questions written after the model’s training data was collected.</p>
      <p>Open-ended answers, like an essay or advice, have no single right answer. People compare two answers side by side and vote, and many votes become Elo-style ratings, as in chess. Or an <Term k="LLM-as-judge">LLM-as-judge</Term> grades them against a rubric: cheap and fast, but judges tend to prefer longer answers, answers in their own style, or whichever was shown first. Tab 3 shows how a modest length bias can reorder a leaderboard.</p>
      <p>Evals cover behaviour too: does the model refuse genuinely harmful requests without refusing harmless ones, admit when it does not know, and resist being talked out of its rules? And a company deploying a model usually builds its own eval from its real tasks, because no public leaderboard measures exactly what it needs. Underneath all of it sits Goodhart’s law: once a score becomes the target, it stops being a good measure. That is <Term k="reward hacking">reward hacking</Term> again, at the scale of a whole field.</p>
      <p className="aside">The margins of error here are real binomial statistics; the models, skills, leak rates and judge biases are illustrative. Popular benchmarks have from a few hundred to several thousand questions, and published leaderboards often separate models by a point or two, sometimes within the noise. Labs use tricks like canary strings and n-gram overlap checks to detect leaks, which catch exact copies better than paraphrases.</p>
    </>
  );
}

export function Visual() {
  const [tab, setTab] = useState("noise");
  return (
    <div className="stack">
      <Segmented ariaLabel="Choose view" value={tab} onChange={setTab}
        options={[{ value: "noise", label: "Noise" }, { value: "leak", label: "Contamination" }, { value: "judge", label: "Judges" }]} />
      {tab === "noise" && <NoiseTab />}
      {tab === "leak" && <LeakTab />}
      {tab === "judge" && <JudgeTab />}
    </div>
  );
}

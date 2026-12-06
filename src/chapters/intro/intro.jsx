import { useState } from "react";
import { C } from "../../theme.js";
import { Term, Segmented } from "../../ui/index.js";
import { GuessTab } from "./intro-guess.jsx";
import { WriteTab } from "./intro-write.jsx";
import { TripTab } from "./intro-trip.jsx";

export const meta = {
  title: "What a language model does",
  lede: "It continues text, one small piece at a time. Everything else is built on that.",
  layout: "split",
};

const ROAD = [
  ["#/tokens", "Text into numbers", "how words become tokens, and tokens become vectors."],
  ["#/network", "Inside the model", "the layers, and how attention lets context in."],
  ["#/generation", "Writing an answer", "the loop that picks one token after another."],
  ["#/learning", "How it learns", "loss, gradients and why bigger keeps helping."],
  ["#/alignment", "Becoming an assistant", "from autocomplete to a helper that uses tools."],
  ["#/quantisation", "In practice", "making it smaller, what it costs, how we test it."],
  ["#/recap", "Recap", "the whole pipeline on one page."],
];

export function Body() {
  return (
    <>
      <p>A large language model is a program that <b>continues text</b>. Give it everything written so far and it returns a probability for every possible next <Term k="token">token</Term>, a word or a piece of one. Answering a question, writing code, chatting: all of it is that one prediction, made over and over, one token at a time.</p>
      <p>Nobody wrote rules for it. During <Term k="pretraining">pretraining</Term> it read a vast amount of text and, at every position, guessed the next token. After each wrong guess, billions of numbers called <Term k="weight">weights</Term> (or <Term k="parameter">parameters</Term>) were nudged so that guess would come out a little better next time. Then <Term k="post-training">post-training</Term> turned that very good autocomplete into a helpful assistant. Nothing is looked up from a database of answers: whatever it knows is spread through those numbers.</p>
      <p>We follow one ambiguous word all the way through: <b style={{ color: C.apple }}>apple</b>, which might be the <b style={{ color: C.fruit }}>fruit</b> or the <b style={{ color: C.tech }}>company</b>. You will see how it becomes numbers, how the words around it decide which apple is meant, how an answer about it gets written, how the model learned all this, and what it costs to run.</p>
      <p>The road ahead:</p>
      <ul>
        {ROAD.map(([href, name, what]) => (
          <li key={href}><a href={href}>{name}</a>: {what}</li>
        ))}
      </ul>
      <p>Every step has a visual to play with (on a phone it comes first). Terms with a dotted underline show a definition when you hover or tap them. Use the ← → keys, or the bar at the bottom on a phone, to move between steps. Nothing needs maths beyond multiplying and adding.</p>
      <p className="aside">Probabilities and figures in the visuals are illustrative unless a step says otherwise: chosen to be plausible, not measured from a particular model. We simplify freely, for example by showing whole words where real tokenisers often split them, and by using vectors of 3 or 8 numbers where real ones have thousands.</p>
    </>
  );
}

export function Visual() {
  const [tab, setTab] = useState("guess");
  return (
    <div className="stack">
      <Segmented ariaLabel="Choose view" value={tab} onChange={setTab}
        options={[{ value: "guess", label: "Guess the next word" }, { value: "write", label: "Write an answer" }, { value: "trip", label: "The trip" }]} />
      {tab === "guess" && <GuessTab onDone={() => setTab("write")} />}
      {tab === "write" && <WriteTab />}
      {tab === "trip" && <TripTab />}
    </div>
  );
}

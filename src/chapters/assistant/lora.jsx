import { useState } from "react";
import { Term, Segmented } from "../../ui/index.js";
import { MatrixPanel } from "./lora-matrices.jsx";
import { BudgetPanel } from "./lora-budget.jsx";
import { AdapterPanel } from "./lora-adapters.jsx";

export const meta = {
  title: "LoRA: fine-tuning on a budget",
  lede: "Freeze the model and train a tiny low-rank add-on instead.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>
        <Term k="fine-tuning">Fine-tuning</Term> every weight is expensive: each of billions of <Term k="parameter">parameters</Term> needs
        a <Term k="gradient">gradient</Term> and optimiser state, and every task ends up as a full copy of the model. <Term k="LoRA">LoRA</Term> bets
        that the <i>change</i> a task needs is simple, even if the model isn't.
      </p>
      <p>
        So it freezes each weight matrix <b>W</b> (d×d) and learns an update <b>ΔW = B·A</b>, where B is d×r, A is r×d, and
        the <Term k="rank">rank</Term> r is tiny, often 4 to 64. The layer now uses <b>W + (α/r)·B·A</b>. B starts at zero,
        so training begins exactly at the original model.
      </p>
      <p>
        Slide the rank in tab 1: a handful of patterns already captures most of a real-looking update. For a 4096-wide,
        32-layer model, rank 8 on the query and value matrices is about 4 million numbers, under 0.1% of the model, and
        the memory bill shrinks with it (tab 2). <Term k="QLoRA">QLoRA</Term> goes further by storing the frozen base in 4-bit (more on that in <a href="#/quantisation">Quantisation</a>).
      </p>
      <p>
        The result is an <Term k="adapter">adapter</Term>: a file of a few megabytes. Our <b>orchard</b> adapter turns a general model
        into a farming assistant; a <b>legal-tone</b> one makes it formal. Both plug into the same frozen base (tab 3), and for serving
        you can merge one into W so it costs nothing extra.
      </p>
      <p className="aside">
        α is a fixed scaling hyperparameter; dividing by r keeps the update's size roughly steady when you change rank. A gets a small
        random start, B gets zeros. Why low rank works: fine-tuning updates in practice are dominated by a few directions. It isn't
        free, though: for big shifts (a new language, lots of new knowledge) full fine-tuning or higher rank can still win.
      </p>
    </>
  );
}

const TABS = [
  { value: "matrix", label: "1 · Low-rank update" },
  { value: "budget", label: "2 · Budget" },
  { value: "adapters", label: "3 · Swap adapters" },
];

export function Visual() {
  const [tab, setTab] = useState("matrix");
  return (
    <div className="stack" style={{ gap: 18 }}>
      <Segmented ariaLabel="LoRA view" options={TABS} value={tab} onChange={setTab} />
      {tab === "matrix" && <MatrixPanel />}
      {tab === "budget" && <BudgetPanel />}
      {tab === "adapters" && <AdapterPanel />}
    </div>
  );
}

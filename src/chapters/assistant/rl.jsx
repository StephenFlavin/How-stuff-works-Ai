import { useState } from "react";
import { Term, Segmented } from "../../ui/index.js";
import { GrpoLab } from "./al-grpo.jsx";
import { RlhfLab } from "./al-rlhf.jsx";
import { useNarrow } from "../../lib/hooks.js";

export const meta = {
  title: "Learning from rewards",
  lede: "Reinforcement learning: let the model try, score the attempts, and make the better ones more likely.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>
        Fine-tuning copies examples. <b>Reinforcement learning</b> lets the model learn from its <i>own</i> attempts: it writes
        answers, each gets a score (a <i>reward</i>), and the weights are nudged so high-scoring answers become more likely. Nobody
        has to write the perfect answer, only recognise one.
      </p>
      <p>
        The cleanest rewards come from <b>checkers</b>: does the maths answer match, do the code's tests pass? This is
        <Term k="RLVR"> RL with verifiable rewards</Term>. A popular recipe, <Term k="GRPO">GRPO</Term>, samples a group of answers to
        one question and scores each against the group: its <Term k="advantage">advantage</Term> is how far it beat the group average.
        Answers before the final line are free-form <Term k="chain of thought">chain of thought</Term>, so the model is rewarded for
        whatever reasoning reliably lands on the right answer, and often learns to think longer.
      </p>
      <p>
        Checkers scale: millions of problems, no human in the loop, and a reward that is hard to fool. For open-ended things like
        tone or helpfulness there is no checker, so <Term k="RLHF">RLHF</Term> uses a <Term k="reward model">reward model</Term>{" "}
        trained on human preferences instead, updated with an algorithm such as <Term k="PPO">PPO</Term>.
      </p>
      <p>
        A reward model is only an approximation, with blind spots. Optimise it too hard and the policy finds them:{" "}
        <Term k="reward hacking">reward hacking</Term>. The usual leash is a <Term k="KL penalty">KL penalty</Term> that charges for
        drifting away from the starting model. Try the second tab with the leash loose, then tight.
      </p>
      <p className="aside">
        The left tab runs real policy-gradient maths on a toy policy (a softmax over five strategies): each sampled answer's
        log-probability gradient is weighted by its advantage. Real GRPO also clips each update and adds a KL term, like PPO, but
        needs no separate value network: the group average is the baseline.
      </p>
    </>
  );
}

export function Visual() {
  const [tab, setTab] = useState("grpo");
  const narrow = useNarrow();
  return (
    <div className="stack" style={{ gap: narrow ? 10 : 14 }}>
      <Segmented ariaLabel="Kind of reward" value={tab} onChange={setTab}
        options={narrow
          ? [{ value: "grpo", label: "✓ Checker · GRPO" }, { value: "rlhf", label: "Reward model" }]
          : [{ value: "grpo", label: "✓ Verifiable rewards (GRPO)" }, { value: "rlhf", label: "Reward model + KL (RLHF)" }]} />
      {tab === "grpo" ? <GrpoLab /> : <RlhfLab />}
    </div>
  );
}

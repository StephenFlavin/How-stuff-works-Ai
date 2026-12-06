// The table of contents. Each step module exports:
//   meta   - { title, lede, layout: "split" | "wide" }
//   Body   - the explanatory text (React component)
//   Visual - the interactive visualisation (React component)
import * as s_intro from "./chapters/intro/intro.jsx";
import * as s_tokens from "./chapters/text/tokens.jsx";
import * as s_embeddings from "./chapters/text/embeddings.jsx";
import * as s_network from "./chapters/transformer/network.jsx";
import * as s_position from "./chapters/transformer/position.jsx";
import * as s_attention from "./chapters/transformer/attention.jsx";
import * as s_block from "./chapters/transformer/block.jsx";
import * as s_context from "./chapters/transformer/context.jsx";
import * as s_generation from "./chapters/generation/generation.jsx";
import * as s_sampling from "./chapters/generation/sampling.jsx";
import * as s_context_window from "./chapters/generation/context-window.jsx";
import * as s_learning from "./chapters/learning/learning.jsx";
import * as s_backprop from "./chapters/learning/backprop.jsx";
import * as s_alignment from "./chapters/assistant/alignment.jsx";
import * as s_rl from "./chapters/assistant/rl.jsx";
import * as s_lora from "./chapters/assistant/lora.jsx";
import * as s_scaling from "./chapters/learning/scaling.jsx";
import * as s_tools from "./chapters/assistant/tools.jsx";
import * as s_retrieval from "./chapters/assistant/retrieval.jsx";
import * as s_quant from "./chapters/practice/quantisation.jsx";
import * as s_cost from "./chapters/practice/cost.jsx";
import * as s_evals from "./chapters/practice/evals.jsx";
import * as s_recap from "./chapters/recap/recap.jsx";

export const CHAPTERS = [
  { id: "intro", title: "Start here", steps: [{ id: "intro", mod: s_intro }] },
  { id: "text", title: "Text into numbers", steps: [{ id: "tokens", mod: s_tokens }, { id: "embeddings", mod: s_embeddings }] },
  { id: "transformer", title: "Inside the model", steps: [{ id: "network", mod: s_network }, { id: "attention", mod: s_attention }, { id: "position", mod: s_position }, { id: "block", mod: s_block }, { id: "context", mod: s_context }] },
  { id: "generation", title: "Writing an answer", steps: [{ id: "generation", mod: s_generation }, { id: "sampling", mod: s_sampling }, { id: "context-window", mod: s_context_window }] },
  { id: "learning", title: "How it learns", steps: [{ id: "learning", mod: s_learning }, { id: "backprop", mod: s_backprop }, { id: "scaling", mod: s_scaling }] },
  { id: "assistant", title: "Becoming an assistant", steps: [{ id: "alignment", mod: s_alignment }, { id: "rl", mod: s_rl }, { id: "lora", mod: s_lora }, { id: "tools", mod: s_tools }, { id: "retrieval", mod: s_retrieval }] },
  { id: "practice", title: "In practice", steps: [{ id: "quantisation", mod: s_quant }, { id: "cost", mod: s_cost }, { id: "evals", mod: s_evals }] },
  { id: "recap", title: "Recap", steps: [{ id: "recap", mod: s_recap }] },
];

/** Flat list of steps with chapter info and global index. */
export const STEPS = CHAPTERS.flatMap((ch, ci) =>
  ch.steps.map((s) => ({ ...s, chapter: ch, chapterIndex: ci })),
).map((s, i) => ({ ...s, index: i }));

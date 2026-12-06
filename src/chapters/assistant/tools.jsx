import { useState } from "react";
import { Term, Segmented } from "../../ui/index.js";
import { LoopPanel } from "./tools-loop.jsx";
import { McpPanel } from "./tools-mcp.jsx";

export const meta = {
  title: "Tools and MCP",
  lede: "The model can only write text. Let software act on some of that text, and it can look things up and do things.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>
        A trained model knows what is in its weights, frozen at a training cutoff, plus whatever is in its <Term k="context window">context window</Term>.
        Ask it whether Apple's stock is up today and it can only guess. Retraining every morning is not an option. Giving it tools is.
      </p>
      <p>
        A <Term k="tool call">tool call</Term> is just text. Through the <Term k="chat template">chat template</Term>, the app puts a list of tools in the
        context: each one's name, what it does and its arguments. When the model wants one, it writes a call in an agreed format and stops. The app (often
        called the harness) reads that text, runs the tool, pastes the result into the context and lets the model carry on. Step through tab 1:
        every part of the context is the same kind of thing, tokens, just written by different parties.
      </p>
      <p>
        Repeat that loop, call after call, until the model writes a final answer instead, and you have an <Term k="agent">agent</Term>. The model
        never runs anything itself; it only decides what to ask for. Knowing <i>when</i> to call a tool, and when it already knows the answer, is taught
        in <Term k="post-training">post-training</Term> with examples and reinforcement learning.
      </p>
      <p>
        <Term k="MCP">MCP</Term> (Model Context Protocol) is an open standard for that plumbing. An <Term k="MCP server">MCP server</Term> wraps a
        calendar, a database, GitHub or a folder of files, and advertises its tools (name, plain-language description, a JSON schema for the arguments)
        plus readable resources. The app connects to one or more servers, copies their tool lists into the context and routes each call to the right
        server (tab 2). Nothing about the model changes; the point is that a tool written once works in any app that speaks MCP.
      </p>
      <p>
        Two costs come with it. Every connected tool's description takes up context tokens on every message, so dozens of servers crowd out the actual
        conversation. And whatever comes back is just more text in the context. A web page, email or tool reply can contain instructions aimed at the
        model (<Term def="Hiding instructions in text the model will read, such as a web page, email or tool result, hoping it obeys them as if they came from the user.">prompt injection</Term>),
        so apps should treat it as data, and ask before anything risky. The next step covers the most common tool of all: searching your own documents.
      </p>
      <p className="aside">
        The prices, times, recipes and token counts here are illustrative; real tool lists are often hundreds to thousands of tokens, and agents can make
        dozens of calls for one task. The exact call format differs between model families (JSON, XML-like tags or special tokens), but the loop is the same.
        Models can also request several calls at once, which the app runs in parallel.
      </p>
    </>
  );
}

const TABS = [
  { value: "loop", label: "1 · Tool loop" },
  { value: "mcp", label: "2 · MCP" },
];

export function Visual() {
  const [tab, setTab] = useState("loop");
  return (
    <div className="stack" style={{ gap: 18 }}>
      <Segmented ariaLabel="Tools view" options={TABS} value={tab} onChange={setTab} />
      {tab === "loop" && <LoopPanel />}
      {tab === "mcp" && <McpPanel />}
    </div>
  );
}

// Retrieval, tab 4: under the hood. A step-through of the messages between the
// app, the embedding model, the vector database and the LLM, for classic RAG
// ("app retrieves first") and agentic RAG ("model decides", search as a tool).
import { useState } from "react";
import { C } from "../../theme.js";
import { Button, Segmented, Caption } from "../../ui/index.js";
import { useElementWidth, useReducedMotion } from "../../lib/hooks.js";

const LANES = [
  { id: "you", label: "you", color: C.apple },
  { id: "app", label: "app", color: C.violet },
  { id: "emb", label: "embedder", short: ["embed", "model"], color: C.amber },
  { id: "db", label: "vector DB", short: ["vector", "DB"], color: C.fruit },
  { id: "llm", label: "LLM", color: C.tech },
];
const LI = Object.fromEntries(LANES.map((l, i) => [l.id, i]));
const Q = "Which apple keeps its shape in a pie?";
const CHUNK_TOK = 300; // typical chunk size, for the token tally

const INDEX = [
  { from: "app", to: "emb", phase: "index", payload: `embed([\n  "Apples › Cooking: For a pie that keeps its shape, choose a firm variety. Granny Smith…",\n  "Apples › Growing: Apple trees are grown from grafts…",\n  … 1,240 chunks\n])`,
    note: "Done earlier, offline: every chunk goes through the embedding model once." },
  { from: "emb", to: "app", phase: "index", payload: `[[0.12, −0.48, 0.03, 0.31, …1,024 numbers],\n [0.40, 0.07, −0.22, …],\n …]`,
    note: "One vector per chunk. Similar meanings get similar vectors." },
  { from: "app", to: "db", phase: "index", payload: `upsert({\n  "id": "guide#7",\n  "vector": [0.12, −0.48, 0.03, …],\n  "text": "For a pie that keeps its shape…",\n  "metadata": {"source": "apple-guide.md", "topic": "fruit", "date": "2026-10-02"}\n})`,
    note: "The database stores vector, text and metadata together, and builds its search index." },
  { from: "you", to: "app", phase: "query", payload: Q, note: "Now a question arrives." },
];
const embedQ = (text, n) => [
  { from: "app", to: "emb", phase: "query", rt: "emb", payload: `{"input": "${text}"}`, note: `Embed the ${n} with the same model that embedded the chunks.` },
  { from: "emb", to: "app", phase: "query", payload: `{"vector": [0.09, −0.51, 0.22, …]}`, note: "The query is now a point in the same space as the chunks." },
];
const RESULTS = `[{"id": "guide#7", "score": 0.83, "text": "For a pie that keeps its shape…"},\n {"id": "guide#8", "score": 0.79, "text": "Many cooks mix a firm apple…"},\n {"id": "tips#2",  "score": 0.71, "text": "Bake at 190 °C until…"}]`;

const CLASSIC = [
  ...INDEX,
  ...embedQ(Q, "question"),
  { from: "app", to: "db", phase: "query", rt: "db", payload: `query({\n  "vector": [0.09, −0.51, 0.22, …],\n  "top_k": 3,\n  "filter": {"topic": "fruit"}\n})`, note: "Nearest 3 vectors, only among fruit chunks (a metadata filter)." },
  { from: "db", to: "app", phase: "query", payload: RESULTS, note: "Scores are similarities: higher means closer in meaning." },
  { from: "app", to: "llm", phase: "query", rt: "llm", chunks: 3, payload: `<|system|> Answer using only the sources; cite them.\n[1] apple-guide.md: For a pie that keeps its shape…\n[2] apple-guide.md: Many cooks mix a firm apple…\n[3] baking-tips.md: Bake at 190 °C until…\n<|user|> ${Q}`,
    note: "The app pastes the chunks into the prompt, with source tags so the model can cite them." },
  { from: "llm", to: "app", phase: "query", payload: "Choose a firm apple such as Granny Smith or Braeburn [1]. Bramley goes soft, so mix it with a firmer one [2].", note: "The answer, with citations you can check." },
  { from: "app", to: "you", phase: "query", payload: "Answer + links to apple-guide.md", note: "Every question cost one embedding call, one search and one LLM call." },
];
const AGENTIC = [
  ...INDEX,
  { from: "app", to: "llm", phase: "query", rt: "llm", payload: `<|system|> Tools: search_docs(query, top_k): search the user's documents [docs MCP server]\n<|user|> ${Q}`,
    note: "No search yet. The app offers search as a tool, perhaps through an MCP server." },
  { from: "llm", to: "app", phase: "query", payload: `<tool_call>{"name": "search_docs", "args": {"query": "apple varieties that stay firm when baked", "top_k": 3}}</tool_call>`,
    note: "The model writes its own search query, often better than the user's wording." },
  ...embedQ("apple varieties that stay firm when baked", "model's query"),
  { from: "app", to: "db", phase: "query", rt: "db", payload: `query({"vector": [0.11, −0.47, …], "top_k": 3})`, note: "Same database call as before." },
  { from: "db", to: "app", phase: "query", payload: RESULTS, note: "Results come back to the app…" },
  { from: "app", to: "llm", phase: "query", rt: "llm", chunks: 3, payload: `<|tool|> [1] For a pie that keeps its shape…\n[2] Many cooks mix a firm apple…\n[3] Bake at 190 °C until…`,
    note: "…and go into the context as a tool result." },
  { from: "llm", to: "app", phase: "query", payload: `<tool_call>{"name": "search_docs", "args": {"query": "Bramley texture when baked", "top_k": 2}}</tool_call>`,
    note: "Not satisfied, it searches again with a sharper query." },
  { from: "app", to: "db", phase: "query", rt: "both", payload: `(embed the new query first, as above)\nquery({"vector": [0.02, −0.39, …], "top_k": 2})`, note: "Second embedding call and second search, shown as one step." },
  { from: "db", to: "app", phase: "query", payload: `[{"id": "guide#8", "score": 0.81, …}, {"id": "var#4", "score": 0.77, …}]`, note: "Two more chunks." },
  { from: "app", to: "llm", phase: "query", rt: "llm", chunks: 2, payload: `<|tool|> [4] Bramley collapses into a fluffy filling…\n[5] Bramley: a sharp cooking apple…`, note: "Appended to the context." },
  { from: "llm", to: "app", phase: "query", payload: "Choose a firm apple such as Granny Smith or Braeburn [1]. Bramley collapses into a fluffy filling [4], so mix it with a firmer one [2].", note: "Done: a final answer instead of another call." },
  { from: "app", to: "you", phase: "query", payload: "Answer + links to apple-guide.md", note: "More calls and tokens, but the model chose what to look for." },
];

function tally(steps, upto) {
  let emb = 0, db = 0, llm = 0, chunks = 0;
  steps.slice(0, upto + 1).forEach((s) => {
    if (s.rt === "emb") emb++;
    if (s.rt === "db") db++;
    if (s.rt === "both") { emb++; db++; }
    if (s.rt === "llm") llm++;
    chunks += s.chunks || 0;
  });
  return { emb, db, llm, chunks, total: emb + db + llm };
}

function Lanes({ step }) {
  const [attach, width] = useElementWidth(520);
  const reduced = useReducedMotion();
  const w = width, slot = w / LANES.length, bh = 34, H = bh + 30;
  const a = LI[step.from], b = LI[step.to];
  const xa = slot * a + slot / 2, xb = slot * b + slot / 2, dir = Math.sign(xb - xa);
  const ay = bh + 16;
  return (
    <div ref={attach} style={{ width: "100%", minWidth: 0 }}>
      <svg width={w} height={H} style={{ display: "block" }} role="img" aria-label={`Message from ${LANES[a].label} to ${LANES[b].label}`}>
        {LANES.map((l, i) => {
          const on = i === a || i === b;
          return (
            <g key={l.id}>
              <rect x={slot * i + 2} y={1} width={slot - 4} height={bh} rx={6} fill={on ? C.surface2 : "transparent"} stroke={on ? l.color : C.line} strokeWidth={on ? 2 : 1} />
              <text x={slot * i + slot / 2} y={bh / 2 + (slot < 76 && l.short ? -1 : 5)} textAnchor="middle" fontSize={slot < 76 ? 11 : 12.5} fill={on ? C.ink : C.muted} fontWeight={on ? 700 : 400}>
                {slot < 76 && l.short ? l.short.map((s, k) => <tspan key={k} x={slot * i + slot / 2} dy={k ? 12 : 0}>{s}</tspan>) : l.label}
              </text>
              <line x1={slot * i + slot / 2} x2={slot * i + slot / 2} y1={bh + 1} y2={H} stroke={C.line2} strokeDasharray="2 3" />
            </g>
          );
        })}
        <line x1={xa} x2={xb - dir * 8} y1={ay} y2={ay} stroke={LANES[a].color} strokeWidth={2.2} />
        <path d={`M${xb},${ay} l${-dir * 9},-5 v10 z`} fill={LANES[a].color} />
        <circle key={`${a}-${b}-${step.payload.length}`} cx={xa} cy={ay} r={4} fill={LANES[a].color}>
          {!reduced && <animate attributeName="cx" from={xa} to={xb - dir * 10} dur="0.6s" fill="freeze" />}
        </circle>
      </svg>
    </div>
  );
}

export function FlowPanel() {
  const [mode, setMode] = useState("classic");
  const [i, setI] = useState(INDEX.length);
  const steps = mode === "classic" ? CLASSIC : AGENTIC;
  const s = steps[Math.min(i, steps.length - 1)];
  const t = tally(steps, i);
  const fin = tally(steps, steps.length - 1);
  const last = i >= steps.length - 1;
  return (
    <div className="stack" style={{ gap: 12 }}>
      <Segmented ariaLabel="Retrieval pattern" value={mode} onChange={(m) => { setMode(m); setI(INDEX.length); }}
        options={[{ value: "classic", label: "App retrieves first" }, { value: "agentic", label: "Model decides" }]} />
      <div className="row" style={{ gap: 8 }}>
        <Button variant="secondary" small onClick={() => setI(i - 1)} disabled={i === 0} aria-label="Previous message">← Back</Button>
        <Button small onClick={() => setI(last ? INDEX.length : i + 1)} aria-label={last ? "Back to the question" : "Next message"}>{last ? "↺ Again" : "Next →"}</Button>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted, marginLeft: "auto" }}>{i + 1} / {steps.length}</span>
      </div>
      <Lanes step={s} />
      <div style={{ border: `1px solid ${C.line}`, borderRadius: 8, background: C.surface, padding: "8px 10px" }} aria-live="polite">
        <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap", fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted }}>
          <span><b style={{ color: C.ink }}>{LANES[LI[s.from]].label} → {LANES[LI[s.to]].label}</b></span>
          <span style={{ color: s.phase === "index" ? C.amber : C.ink2 }}>{s.phase === "index" ? "indexing · earlier, offline" : "at question time"}</span>
        </div>
        <pre style={{ fontFamily: "var(--font-mono)", fontSize: 12, lineHeight: 1.5, whiteSpace: "pre-wrap", overflowWrap: "anywhere", margin: "6px 0", color: C.ink, background: C.surface2, borderRadius: 6, padding: "6px 8px" }}>{s.payload}</pre>
        <div style={{ fontSize: 14, color: C.ink2, lineHeight: 1.45 }}>{s.note}</div>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8, fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted }}>
        <div>calls this question<br /><b style={{ color: C.ink, fontSize: 14 }}>{t.total}</b> <span>of {fin.total} · LLM {t.llm}, embed {t.emb}, search {t.db}</span></div>
        <div>chunks in context<br /><b style={{ color: C.ink, fontSize: 14 }}>{t.chunks}</b> <span>≈ {(t.chunks * CHUNK_TOK).toLocaleString("en-GB")} tokens</span></div>
      </div>
      <Caption>Payloads are simplified and shortened; real chunks are often ~{CHUNK_TOK} tokens each, which is what the token tally assumes.</Caption>
    </div>
  );
}

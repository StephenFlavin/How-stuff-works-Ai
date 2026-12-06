// Tools, tab 2: MCP. Connect servers, see their tool descriptions land in the
// context (and what that costs), then watch a call get routed to the right server.
import { useState } from "react";
import { C } from "../../theme.js";
import { Segmented, Caption, Label } from "../../ui/index.js";
import { countToks } from "./tools-stream.jsx";

const str = (description) => ({ type: "string", description });
const SERVERS = [
  { id: "stocks", color: C.tech, tools: [
    { name: "stock_price", description: "Latest price and today's change for a stock ticker.", props: { ticker: str("Ticker symbol, e.g. AAPL") } },
  ] },
  { id: "recipes", color: C.fruit, tools: [
    { name: "find_recipe", description: "Search the user's saved recipes by dish name.", props: { dish: str("Dish to look for") } },
    { name: "save_recipe", description: "Save a new recipe to the user's collection.", props: { title: str("Recipe title"), text: str("Full recipe") } },
  ] },
  { id: "calendar", color: C.violet, tools: [
    { name: "list_events", description: "List events in the user's calendar between two times.", props: { start: str("ISO date-time"), end: str("ISO date-time") } },
    { name: "create_event", description: "Add an event to the user's calendar.", props: { title: str("Event title"), start: str("ISO date-time"), end: str("ISO date-time") } },
  ] },
  { id: "files", color: C.amber, tools: [
    { name: "search_files", description: "Find files whose name or text matches a query.", props: { query: str("Words to search for") } },
    { name: "read_file", description: "Return the text of a file.", props: { path: str("File path") } },
    { name: "write_file", description: "Create or overwrite a file.", props: { path: str("File path"), text: str("New contents") } },
  ] },
];
// What the server advertises for each tool, as the app passes it into the context.
const toolJson = (t) => JSON.stringify({ name: t.name, description: t.description, input_schema: { type: "object", properties: t.props, required: Object.keys(t.props) } });
for (const s of SERVERS) for (const t of s.tools) t.tokens = countToks(toolJson(t));
const serverTokens = (s) => s.tools.reduce((a, t) => a + t.tokens, 0);
const ALL_TOKENS = SERVERS.reduce((a, s) => a + serverTokens(s), 0);

const QUESTIONS = [
  { value: "stock", label: "Is AAPL up?", q: "Is Apple's stock up today?", tool: "stock_price", args: { ticker: "AAPL" },
    result: '{"price": 231.40, "change_pct": 1.8}', answer: "Yes, up 1.8% today at $231.40.",
    without: "I can't check live prices from here, so I don't know whether it is up today." },
  { value: "recipe", label: "My pie recipe", q: "Find my apple pie recipe.", tool: "find_recipe", args: { dish: "apple pie" },
    result: '{"title": "Gran\'s apple pie", "apples": "700 g Bramley + 300 g Cox"}', answer: "Your saved one is Gran's apple pie: 700 g Bramley with 300 g Cox.",
    without: "I can't see your saved recipes. Here is a typical apple pie recipe instead…" },
  { value: "cal", label: "Free Friday?", q: "Am I free on Friday afternoon?", tool: "list_events", args: { start: "2026-12-11T12:00", end: "2026-12-11T18:00" },
    result: '[{"title": "Orchard visit", "start": "14:00", "end": "16:00"}]', answer: "Not entirely: you have an orchard visit from 14:00 to 16:00.",
    without: "I don't have access to your calendar, so I can't tell." },
];

function Box({ color, title, children, dim }) {
  return (
    <div style={{ borderLeft: `3px solid ${dim ? C.line : color}`, background: C.surface2, borderRadius: "0 8px 8px 0", padding: "6px 10px", opacity: dim ? 0.6 : 1 }}>
      <div style={{ fontFamily: "var(--font-mono)", fontSize: 11.5, color: C.muted, textTransform: "uppercase", letterSpacing: "0.05em" }}>{title}</div>
      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: C.ink, overflowWrap: "anywhere", lineHeight: 1.5 }}>{children}</div>
    </div>
  );
}
const Arrow = () => <div aria-hidden="true" style={{ color: C.muted, fontSize: 13, lineHeight: 1, paddingLeft: 12 }}>↓</div>;

export function McpPanel() {
  const [on, setOn] = useState({ stocks: true, recipes: true, calendar: false, files: false });
  const [qv, setQv] = useState("recipe");
  const q = QUESTIONS.find((x) => x.value === qv);
  const connected = SERVERS.filter((s) => on[s.id]);
  const nTools = connected.reduce((a, s) => a + s.tools.length, 0);
  const ctxTokens = connected.reduce((a, s) => a + serverTokens(s), 0);
  // the app's routing table: tool name -> server, built from what connected servers advertise
  const route = Object.fromEntries(connected.flatMap((s) => s.tools.map((t) => [t.name, s])));
  const target = route[q.tool];
  const tdef = SERVERS.flatMap((s) => s.tools).find((t) => t.name === q.tool);
  const call = `<tool_call>${JSON.stringify({ name: q.tool, args: q.args })}</tool_call>`;

  return (
    <div className="stack" style={{ gap: 12 }}>
      <Label>1 · Connect MCP servers</Label>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(128px, 1fr))", gap: 8 }} role="group" aria-label="MCP servers">
        {SERVERS.map((s) => {
          const p = on[s.id];
          return (
            <button key={s.id} type="button" aria-pressed={p} onClick={() => setOn({ ...on, [s.id]: !p })}
              style={{
                textAlign: "left", minHeight: 44, padding: "6px 10px", borderRadius: 8, cursor: "pointer", font: "inherit",
                border: `1.5px solid ${p ? s.color : C.line}`, background: p ? C.surface2 : "transparent", color: C.ink,
              }}>
              <span style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, fontSize: 14 }}>
                <i aria-hidden="true" style={{ width: 10, height: 10, borderRadius: 3, background: p ? s.color : C.line, display: "inline-block" }} />
                {s.id}<span style={{ marginLeft: "auto", fontSize: 12, color: p ? C.good : C.muted, fontFamily: "var(--font-mono)" }}>{p ? "on" : "off"}</span>
              </span>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: 11.5, color: C.muted }}>{s.tools.length} tool{s.tools.length > 1 ? "s" : ""} · <span style={{ whiteSpace: "nowrap" }}>≈{serverTokens(s)} tok</span></span>
            </button>
          );
        })}
      </div>

      <div className="stack" style={{ gap: 6 }}>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8, fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted }}>
          <span>tool descriptions in the context</span>
          <b style={{ color: C.ink }}>{nTools} tools · ≈ {ctxTokens} tokens, every message</b>
        </div>
        <div role="img" aria-label={`Tool descriptions take about ${ctxTokens} of ${ALL_TOKENS} tokens if every server were connected`}
          style={{ display: "flex", height: 10, background: C.line2, borderRadius: 5, overflow: "hidden" }}>
          {connected.map((s) => <div key={s.id} style={{ width: `${(serverTokens(s) / ALL_TOKENS) * 100}%`, background: s.color }} />)}
        </div>
        <div style={{ fontFamily: "var(--font-mono)", fontSize: 11.5, color: C.muted, lineHeight: 1.5 }}>
          {connected.length ? connected.flatMap((s) => s.tools.map((t) => t.name)).join(" · ") : "no tools: the model can only answer from memory"}
        </div>
      </div>

      <Label>2 · Ask</Label>
      <Segmented ariaLabel="Question" value={qv} onChange={setQv} options={QUESTIONS.map(({ value, label }) => ({ value, label }))} />

      <div className="stack" style={{ gap: 4 }} aria-live="polite">
        <Box color={C.apple} title="you">{q.q}</Box>
        <Arrow />
        {target ? (
          <>
            <Box color={C.tech} title="model writes (just text)">{call}</Box>
            <Arrow />
            <Box color={C.violet} title="app (MCP client) routes it">
              {q.tool} → <b>{target.id}</b> server
              <span style={{ color: C.muted }}> (looked up in the tool list the servers sent)</span>
            </Box>
            <Arrow />
            <Box color={target.color} title={`${target.id} server replies`}>{q.result}</Box>
            <Arrow />
            <Box color={C.tech} title="model answers">{q.answer}</Box>
          </>
        ) : (
          <>
            <Box color={C.tech} title="model answers, no tool to call">{q.without}</Box>
            <Box dim color={C.violet} title="nothing to route">Connect the server that offers <b>{q.tool}</b> to let the model call it.</Box>
          </>
        )}
      </div>

      <details>
        <summary style={{ cursor: "pointer", fontFamily: "var(--font-mono)", fontSize: 12, color: C.ink2, padding: "8px 0" }}>
          What the server advertises for {q.tool} (≈{tdef.tokens} tokens)
        </summary>
        <pre style={{ fontFamily: "var(--font-mono)", fontSize: 11.5, background: C.surface2, borderRadius: 8, padding: "8px 10px", margin: "6px 0 0", whiteSpace: "pre-wrap", overflowWrap: "anywhere", color: C.ink }}>
          {JSON.stringify(JSON.parse(toolJson(tdef)), null, 1)}
        </pre>
      </details>
      <Caption>
        The model is identical in every case; connecting a server only adds text to its context. MCP fixes the format of the tool list, the calls and the replies, so any MCP app can use these servers. Token counts are rough.
      </Caption>
    </div>
  );
}

import { useState } from "react";
import { C } from "../../theme.js";
import { Term, Button, Segmented, Caption, Legend, useTip } from "../../ui/index.js";
import { useElementWidth, useNarrow } from "../../lib/hooks.js";
import { rng, fmtInt, fmtCompact } from "../../lib/math.js";
import { PrefillDecodeTab, PriceTab, prefillTime, decodeTime, Tile, TILES } from "./cost-gpu.jsx";

export const meta = {
  title: "What a request costs",
  lede: "Prefill, decode, and why a cached prompt is cheaper than a fresh one.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>Every request runs in two phases. In <Term k="prefill">prefill</Term> the model reads your whole prompt in one parallel pass, building its <a href="#/context-window">KV cache</a>. The GPU does the work for thousands of tokens at once, so this is fast per token and limited by arithmetic. It sets the <Term k="time to first token">time to first token</Term>. Then comes <Term k="decode">decode</Term>: one token at a time, each needing a full pass that rereads every weight from memory. That is limited by <Term k="memory bandwidth">memory bandwidth</Term>, not arithmetic.</p>
      <p>That split explains the price list. Providers charge per token, and output tokens typically cost several times as much as input tokens (around 4–5× in our illustrative prices). It is also why a long answer takes longer than a long prompt. Serving many users at once on one GPU (batching) lets them share each read of the weights, which is what keeps output only a few times dearer rather than a hundred: try it in the third tab.</p>
      <p>The model keeps nothing between requests. In a chat, every new turn re-sends the whole conversation: the system prompt, any documents, every earlier question and answer, laid out by the <Term k="chat template">chat template</Term>. So each turn costs more than the last, and its prefill takes longer, even if your new message is one line.</p>
      <p><Term k="prompt caching">Prompt caching</Term> fixes most of that. The server keeps the KV cache of a prompt for a few minutes; a later request that starts with <i>exactly</i> the same tokens reuses it instead of recomputing. Cached input is billed at a fraction of the price (about 10% here; writing to the cache may cost a little extra, here 1.25×) and skips most of the prefill. The match is by prefix, so one changed token early on, such as a timestamp at the top of the system prompt, makes everything after it new again. Put stable content first (instructions, tools, documents) and the parts that change last.</p>
      <p>Other levers: shorter answers (the dear tokens), smaller or <a href="#/quantisation">quantised</a> models, which need fewer bytes read per token, and batch APIs that run non-urgent work within a day at roughly half price, because the provider can schedule it when GPUs are idle.</p>
      <p className="aside">All prices, speeds and the GPU here are illustrative, not any provider’s. Real details vary: some providers cache automatically, others need you to mark where the cacheable prefix ends; there is usually a minimum length (often around 1,000 tokens); caches typically last about 5 minutes after last use, sometimes longer for a fee. <Term k="chain of thought">Reasoning</Term> tokens are billed as output even when you do not see them. Our timing model ignores network delays and queueing.</p>
    </>
  );
}

// ---------------------------------------------------------------------------
export function Visual() {
  const [tab, setTab] = useState("chat");
  return (
    <div className="stack">
      <Segmented ariaLabel="Choose view" value={tab} onChange={setTab}
        options={[{ value: "chat", label: "A conversation" }, { value: "phases", label: "Prefill vs decode" }, { value: "price", label: "Why output costs more" }]} />
      {tab === "chat" && <ChatTab />}
      {tab === "phases" && <PrefillDecodeTab />}
      {tab === "price" && <PriceTab />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab 1: a multi-turn chat about an apple-varieties guide.
// ---------------------------------------------------------------------------
const SYS = 1400;  // system prompt + tool definitions
const DOC = 7200;  // "A grower's guide to apple varieties"
const PREFIX = SYS + DOC;
const EDIT_POS = 600; // where an edit to the system prompt lands
// illustrative prices, $ per million tokens
const PRICE = { input: 2, read: 0.2, write: 2.5, output: 10 };

const QUESTIONS = [
  "Which apples are best for baking?",
  "How does Bramley compare with Granny Smith in a pie?",
  "What does the guide say about storing apples over winter?",
  "Which varieties are good for cider?",
  "Is Cox’s Orange Pippin hard to grow?",
  "Summarise the advice on pollination partners.",
  "Which of these suit a small garden?",
  "And which of those taste best eaten raw?",
];
const TURNS = (() => {
  const r = rng(11);
  return QUESTIONS.map((q) => ({
    q,
    u: Math.round(q.length / 4 + 6 + r() * 14),
    a: Math.round((200 + r() * 380) / 10) * 10,
  }));
})();
const N = TURNS.length;

/** Per-turn requests for a caching mode and per-turn events. */
function simulate(mode, events) {
  const rows = [];
  let history = 0, prevInput = 0;
  for (let k = 0; k < N; k++) {
    const { u, a } = TURNS[k];
    const input = PREFIX + history + u;
    let read = 0, fresh = input;
    if (mode !== "off") {
      const ev = mode === "on" ? events[k] : null;
      const change = mode === "stamp" ? 0 : ev === "edit" ? EDIT_POS : ev === "pause" ? 0 : Infinity;
      read = k === 0 ? 0 : Math.min(prevInput, change);
      fresh = input - read;
    }
    const cost = mode === "off"
      ? (input * PRICE.input + a * PRICE.output) / 1e6
      : (read * PRICE.read + fresh * PRICE.write + a * PRICE.output) / 1e6;
    const ttft = prefillTime(fresh) + 0.02 * prefillTime(Math.max(read, 1)) + 0.15;
    rows.push({ k, input, read, fresh, out: a, cost, ttft, ev: mode === "on" ? events[k] : null, stamp: mode === "stamp" && k > 0,
      parts: [read * PRICE.read / 1e6, fresh * (mode === "off" ? PRICE.input : PRICE.write) / 1e6, a * PRICE.output / 1e6] });
    history += u + a;
    prevInput = input;
  }
  return rows;
}

const cents = (v) => { const c = v * 100; return `${c < 1 ? c.toFixed(2) : c.toFixed(1)}¢`; };
const secs = (s) => `${s.toFixed(s < 10 ? 1 : 0)} s`;

const NAV = { minWidth: 40, minHeight: 40, padding: "0 10px" };

function ChatTab() {
  const narrow = useNarrow();
  const [turn, setTurn] = useState(4); // turns shown (1..N)
  const [mode, setMode] = useState("on");
  const [events, setEvents] = useState({});
  const [view, setView] = useState("tokens");
  const rows = simulate(mode, events);
  const base = simulate("off", {});
  const shown = rows.slice(0, turn);
  const total = shown.reduce((s, r) => s + r.cost, 0);
  const totalOff = base.slice(0, turn).reduce((s, r) => s + r.cost, 0);
  const saved = 1 - total / totalOff;
  const cur = rows[turn - 1];
  const t = TURNS[turn - 1];
  const ev = events[turn - 1] || "none";
  const setEv = (v) => setEvents({ ...events, [turn - 1]: v === "none" ? undefined : v });

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
        <Button small variant="secondary" style={NAV} aria-label="Previous turn" onClick={() => setTurn(Math.max(1, turn - 1))} disabled={turn <= 1}>◂</Button>
        <div style={{ flex: "1 1 auto", minWidth: 0, fontSize: 14, lineHeight: 1.35 }}>
          <span className="label">Turn {turn} of {N} · you ask</span>
          <div style={{ color: C.ink }}>“{t.q}”</div>
        </div>
        <Button small style={NAV} aria-label="Next turn" onClick={() => setTurn(Math.min(N, turn + 1))} disabled={turn >= N}>{narrow ? "Next ▸" : "Next turn ▸"}</Button>
      </div>
      <RequestBars rows={rows} turn={turn} view={view} mode={mode} />
      <div style={TILES} aria-live="polite">
        <Tile label={`cost, turns 1–${turn}`} value={cents(total)} note={mode === "off" ? "no caching" : `vs ${cents(totalOff)} uncached`} />
        <Tile label={saved >= 0 ? "saved by caching" : "caching costs more"} value={mode === "off" ? "—" : `${Math.abs(Math.round(saved * 100))}%`}
          color={mode !== "off" && saved < 0 ? C.bad : undefined} note={mode === "off" ? "switch caching on" : saved < 0 ? "cache never hit" : "of input + output"} />
        <Tile label="first token" value={secs(cur.ttft)} note={`turn ${turn}: ${fmtInt(cur.input)} in`} />
        <Tile label="answer time" value={secs(decodeTime(cur.input, cur.out))} note={`${fmtInt(cur.out)} tokens out`} />
      </div>
      <div className="row" style={{ gap: 8 }}>
        <span className="label">caching</span>
        <Segmented ariaLabel="Prompt caching" value={mode} onChange={setMode}
          options={[{ value: "off", label: "Off" }, { value: "on", label: "On" }, { value: "stamp", label: "On + timestamp first" }]} />
      </div>
      <div className="row" style={{ gap: 8, minHeight: 40 }}>
        {mode === "on" && turn > 1 ? (
          <>
            <span className="label">before turn {turn}</span>
            <Segmented ariaLabel={`Event before turn ${turn}`} value={ev} onChange={setEv}
              options={[{ value: "none", label: "Nothing" }, { value: "edit", label: "Edit system prompt" }, { value: "pause", label: "10-min pause" }]} />
          </>
        ) : (
          <Caption>{mode === "on" ? "Go to a later turn to edit the system prompt or take a break." : mode === "stamp" ? "The prompt starts with the current time, so no request ever matches the last one." : "Every turn pays full price for the whole conversation."}</Caption>
        )}
      </div>
      <div className="row" style={{ gap: 8, justifyContent: "space-between" }}>
        <Legend items={[{ label: "cached input", color: C.fruit }, { label: mode === "off" ? "input" : "new input (written to cache)", color: C.tech }, { label: "output", color: C.apple }]} />
        <Segmented ariaLabel="Bar length shows" value={view} onChange={setView}
          options={[{ value: "tokens", label: "Tokens" }, { value: "cost", label: "Cost" }]} />
      </div>
      <Caption>{view === "tokens" ? `Dashed line: end of the system prompt + apple guide (${fmtInt(PREFIX)} tokens). ` : ""}Illustrative prices per million tokens: input ${PRICE.input.toFixed(2)} · cached ${PRICE.read.toFixed(2)} · cache write ${PRICE.write.toFixed(2)} · output ${PRICE.output.toFixed(2)}. Not any provider’s.</Caption>
    </div>
  );
}

function RequestBars({ rows, turn, view, mode }) {
  const [attach, width] = useElementWidth(560);
  const { ref: attachTip, on: tipOn, node: tipNode } = useTip();
  const W = Math.max(260, width);
  const labW = 40, valW = 50;
  const bw = W - labW - valW - 6;
  const rowH = 20, gap = 7, top = 22;
  const H = top + N * (rowH + gap) + 20;
  const tokenMax = rows[N - 1].input + rows[N - 1].out;
  const costMax = Math.max(...simulate("stamp", {}).map((r) => r.cost));
  const vmax = view === "tokens" ? tokenMax : costMax;
  const step = view === "tokens" ? 2500 : 0.01;
  const ticks = [];
  for (let v = 0; v <= vmax + 1e-12; v += step) ticks.push(v);
  const X = (v) => labW + (v / vmax) * bw;
  const colors = [C.fruit, C.tech, C.apple];
  const cur = rows[turn - 1];
  return (
    <div ref={attach} style={{ width: "100%", minWidth: 0 }}>
      <div ref={attachTip} style={{ position: "relative" }}>
        <svg width={W} height={H} style={{ display: "block" }} role="img"
          aria-label={`Requests for turns 1 to ${turn}. Turn ${turn} sends ${fmtInt(cur.input)} input tokens, ${fmtInt(cur.read)} of them cached, and gets ${fmtInt(cur.out)} output tokens, costing ${cents(cur.cost)}.`}>
          <text x={labW} y={12} fontSize={11.5} fill={C.muted}>{view === "tokens" ? "tokens in each request" : "cost of each request"}</text>
          <text x={W} y={12} fontSize={11.5} fill={C.muted} textAnchor="end">cost</text>
          {ticks.map((v) => (
            <g key={v}>
              <line x1={X(v)} x2={X(v)} y1={top - 4} y2={top + N * (rowH + gap) - gap + 4} stroke={C.line2} />
              <text x={X(v)} y={H - 4} fontSize={11} fill={C.muted} textAnchor={v === 0 ? "start" : "middle"}>{view === "tokens" ? fmtCompact(v) : v === 0 ? "0" : cents(v)}</text>
            </g>
          ))}
          {view === "tokens" && (
            <line x1={X(PREFIX)} x2={X(PREFIX)} y1={top - 4} y2={top + N * (rowH + gap) - gap + 4} stroke={C.muted} strokeDasharray="3 3" />
          )}
          {rows.map((r, i) => {
            const y = top + i * (rowH + gap);
            const on = i < turn;
            const segs = view === "tokens" ? [r.read, r.fresh, r.out] : r.parts;
            let x0 = 0;
            const tip = `Turn ${i + 1}: ${fmtInt(r.input)} in${mode === "off" ? "" : ` (${fmtInt(r.read)} cached, ${fmtInt(r.fresh)} new)`} · ${fmtInt(r.out)} out · ${cents(r.cost)} · first token ${secs(r.ttft)}${r.ev === "edit" ? " · system prompt edited: cache matches only up to the edit" : r.ev === "pause" ? " · 10-min pause: cache expired" : r.stamp ? " · timestamp changed token 1: no match" : ""}`;
            return (
              <g key={i} {...(on ? tipOn(tip) : {})}>
                <rect x={0} y={y - gap / 2} width={W} height={rowH + gap} fill="transparent" />
                <text x={0} y={y + 14} fontSize={12} fill={on ? (i === turn - 1 ? C.ink : C.ink2) : C.muted} fontWeight={i === turn - 1 ? 700 : 400} opacity={on ? 1 : 0.6}>
                  T{i + 1}{on && r.ev === "edit" ? " ✎" : on && r.ev === "pause" ? " ⏸" : ""}
                </text>
                {on ? segs.map((s, j) => {
                  const x = X(x0);
                  x0 += s;
                  return s > 0 ? <rect key={j} x={x} y={y} width={Math.max(1, X(x0) - x)} height={rowH} fill={colors[j]} fillOpacity={j === 0 ? 0.75 : 0.9} /> : null;
                }) : (
                  <rect x={labW} y={y + rowH / 2 - 1} width={bw} height={2} fill={C.line2} />
                )}
                {on && view === "tokens" && r.ev === "edit" && r.read > 0 && (
                  <line x1={X(EDIT_POS)} x2={X(EDIT_POS)} y1={y - 3} y2={y + rowH + 3} stroke={C.amber} strokeWidth={2.5} />
                )}
                {on && <text x={W} y={y + 14} fontSize={12} fill={i === turn - 1 ? C.ink : C.ink2} textAnchor="end" fontWeight={i === turn - 1 ? 700 : 400}>{cents(r.cost)}</text>}
              </g>
            );
          })}
        </svg>
        {tipNode}
      </div>
    </div>
  );
}

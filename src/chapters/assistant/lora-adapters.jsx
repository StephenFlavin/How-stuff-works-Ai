// LoRA, part 3: adapters on a shared frozen base. Pick an adapter, dial its
// strength, merge it into W, and watch the next-token distribution move.
import { useState } from "react";
import { C } from "../../theme.js";
import { useElementWidth } from "../../lib/hooks.js";
import { softmax } from "../../lib/math.js";
import { Slider, Segmented, Caption, Legend, Label, useTip } from "../../ui/index.js";

// Illustrative logits for "I'd like an apple ___" (top candidates only).
const TOKENS = [
  { t: "laptop", kind: "tech", base: 2.0, orchard: -2.2, legal: 0.4, line: "with more memory." },
  { t: "charger", kind: "tech", base: 1.5, orchard: -2.2, legal: 0.3, line: "for my phone." },
  { t: "pie", kind: "fruit", base: 1.5, orchard: 0.3, legal: -1.0, line: "for dessert." },
  { t: "tree", kind: "fruit", base: 1.0, orchard: 2.0, legal: -0.6, line: "that crops well in heavy clay." },
  { t: "sapling", kind: "fruit", base: -1.0, orchard: 3.0, legal: -0.5, line: "on a dwarfing rootstock." },
  { t: "warranty", kind: "other", base: -0.6, orchard: -0.5, legal: 3.2, line: "claim assessed under clause 4(b)." },
];
const KIND = {
  tech: { color: C.tech, label: "computer sense" },
  fruit: { color: C.fruit, label: "fruit sense" },
  other: { color: C.muted, label: "other" },
};
const ADAPTERS = {
  none: { label: "none (base)", desc: "Just the frozen base model." },
  orchard: { label: "orchard", desc: "Trained on a few thousand farming-assistant chats." },
  legal: { label: "legal-tone", desc: "Trained on contracts and formal correspondence." },
};

function Diagram({ adapter, strength, merged, w }) {
  const has = adapter !== "none";
  const side = has && !merged;
  const name = ADAPTERS[adapter].label;
  // Desktop: a 414-wide viewBox scaled up. Phones (w < 414): laid out in real pixels at
  // the measured width so the labels keep their true size.
  const narrow = w < 414;
  const W = narrow ? Math.max(280, w) : 414;
  const bx = narrow ? 50 : 74, sum = narrow ? W - 46 : 302, out = narrow ? W - 15 : 392;
  const bw = sum - 38 - bx; // box x, box width, sum node x, output x
  const pill = bw - 116;
  const inX = narrow ? 15 : 20, br = narrow ? 36 : 50; // input node x, branch x
  return (
    <svg viewBox={`0 0 ${W} 172`} width={narrow ? W : "100%"} style={{ maxWidth: narrow ? undefined : 540, display: "block", margin: "0 auto" }} role="img"
      aria-label={!has ? "Frozen weight W with no adapter" : merged ? `${name} adapter merged into W` : `Frozen W with the ${name} adapter B·A on a side path`}>
      <defs>
        <marker id="lora-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">
          <path d="M0,0 L8,4 L0,8 z" fill={C.muted} />
        </marker>
      </defs>
      {/* input */}
      <circle cx={inX} cy={84} r={14} fill={C.surface2} stroke={C.line} />
      <text x={inX} y={88} fontSize={12} textAnchor="middle" fill={C.ink}>x</text>
      <path d={`M${inX + 14},84 L${br},84 L${br},45 L${bx - 4},45`} fill="none" stroke={C.muted} strokeWidth={1.5} markerEnd="url(#lora-arr)" />
      {/* frozen W */}
      <rect x={bx} y={18} width={bw} height={54} rx={8} fill={merged && has ? C.violetTint : C.surface2} stroke={merged && has ? C.violet : C.line} strokeWidth={1.5} />
      <text x={bx + bw / 2} y={42} fontSize={13} textAnchor="middle" fill={C.ink} fontWeight={700}>
        {merged && has ? "W + (α/r)·B·A" : "W  (frozen)"}
      </text>
      <text x={bx + bw / 2} y={60} fontSize={11} textAnchor="middle" fill={C.muted}>
        {merged && has ? `${name} merged in` : narrow ? "shared by all adapters" : "shared by every adapter"}
      </text>
      <path d={`M${bx + bw},45 L${sum},45 L${sum},66`} fill="none" stroke={C.muted} strokeWidth={1.5} markerEnd="url(#lora-arr)" />

      {/* adapter side path */}
      <g opacity={side ? 1 : 0.4}>
        <path d={`M${br},84 L${br},130 L${bx - 4},130`} fill="none" stroke={side ? C.violet : C.line} strokeWidth={1.5} strokeDasharray={side ? undefined : "4 3"} />
        {side ? (
          <>
            <text x={bx} y={101} fontSize={11} fill={C.violet} fontWeight={700}>{name} adapter</text>
            <polygon points={`${bx},108 ${bx + 44},120 ${bx + 44},140 ${bx},152`} fill={C.violetTint} stroke={C.violet} strokeWidth={1.5} />
            <text x={bx + 19} y={134} fontSize={12} textAnchor="middle" fill={C.ink} fontWeight={700}>A</text>
            <line x1={bx + 44} x2={bx + 60} y1={130} y2={130} stroke={C.violet} strokeWidth={1.5} />
            <polygon points={`${bx + 60},120 ${bx + 104},108 ${bx + 104},152 ${bx + 60},140`} fill={C.violetTint} stroke={C.violet} strokeWidth={1.5} />
            <text x={bx + 85} y={134} fontSize={12} textAnchor="middle" fill={C.ink} fontWeight={700}>B</text>
            <text x={bx + 52} y={167} fontSize={narrow ? 11.5 : 10} textAnchor="middle" fill={C.muted}>d → r → d</text>
            <line x1={bx + 104} x2={bx + 116} y1={130} y2={130} stroke={C.violet} strokeWidth={1.5} />
            <rect x={bx + 116} y={116} width={pill} height={28} rx={14} fill={C.surface} stroke={C.violet} />
            <text x={bx + 116 + pill / 2} y={134} fontSize={narrow ? 12 : 11.5} textAnchor="middle" fill={C.ink}>× {strength.toFixed(2)}</text>
            <path d={`M${bx + bw},130 L${sum},130 L${sum},103`} fill="none" stroke={C.violet} strokeWidth={1.5 + 1.5 * strength} markerEnd="url(#lora-arr)" />
          </>
        ) : (
          <>
            <rect x={bx} y={110} width={bw} height={40} rx={8} fill="none" stroke={C.line} strokeDasharray="4 3" />
            <text x={bx + bw / 2} y={134} fontSize={11} textAnchor="middle" fill={C.muted}>{has ? (narrow ? "side path merged away" : "side path gone after merge") : "empty adapter slot"}</text>
          </>
        )}
      </g>

      {/* sum + output */}
      <circle cx={sum} cy={84} r={15} fill={C.surface} stroke={C.ink2} strokeWidth={1.5} />
      <text x={sum} y={89} fontSize={16} textAnchor="middle" fill={C.ink}>+</text>
      <path d={`M${sum + 15},84 L${out - 18},84`} fill="none" stroke={C.muted} strokeWidth={1.5} markerEnd="url(#lora-arr)" />
      <circle cx={out} cy={84} r={14} fill={C.surface2} stroke={C.line} />
      <text x={out} y={88} fontSize={12} textAnchor="middle" fill={C.ink}>h</text>
      {narrow
        ? <text x={out} y={116} fontSize={11.5} textAnchor="middle" fill={C.muted}><tspan x={out}>Wx +</tspan><tspan x={out} dy={14}>ΔWx</tspan></text>
        : <text x={(sum + out) / 2} y={76} fontSize={10} textAnchor="middle" fill={C.muted}>Wx + ΔWx</text>}
    </svg>
  );
}

export function AdapterPanel() {
  const [adapter, setAdapter] = useState("orchard");
  const [strength, setStrength] = useState(1);
  const [merged, setMerged] = useState(false);
  const has = adapter !== "none";
  const s = has ? strength : 0;

  const base = softmax(TOKENS.map((k) => k.base));
  const probs = softmax(TOKENS.map((k) => k.base + s * (has ? k[adapter] : 0)));
  const top = probs.indexOf(Math.max(...probs));
  const { ref: attachTip, on: tipOn, node: tipNode } = useTip();
  const [attachSize, width] = useElementWidth(600);

  return (
    <div className="stack">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div className="stack" style={{ gap: 4 }}>
          <Label>plug in an adapter</Label>
          <Segmented ariaLabel="adapter" value={adapter} onChange={setAdapter}
            options={Object.entries(ADAPTERS).map(([k, a]) => ({ value: k, label: a.label }))} />
        </div>
        <div className="stack" style={{ gap: 4 }}>
          <Label>for serving</Label>
          <Segmented ariaLabel="merge adapter" value={merged} onChange={setMerged}
            options={[{ value: false, label: "side path" }, { value: true, label: "merged into W" }]} />
        </div>
      </div>

      <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}>
        <Diagram adapter={adapter} strength={s} merged={merged} w={width} />
      </div>

      <Slider label="adapter strength" value={strength} min={0} max={1} step={0.05} onChange={setStrength} color={C.violet}
        format={(v) => (has ? v.toFixed(2) : "–")} ticks={["0 = base model", "1 = as trained"]} />

      <div>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
          <Label>next token after “I'd like an apple ___”</Label>
          <span className="caption">tick = base model</span>
        </div>
        <div className="stack" style={{ gap: 5, position: "relative" }} ref={attachTip}>
          {TOKENS.map((k, i) => {
            const p = probs[i];
            return (
              <div key={k.t} style={{ display: "grid", gridTemplateColumns: "72px 1fr 44px", gap: 8, alignItems: "center" }}
                {...tipOn(`${k.t} · base ${Math.round(base[i] * 100)}% → now ${Math.round(p * 100)}%`)}>
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, textAlign: "right", color: C.ink, fontWeight: i === top ? 700 : 400 }}>{k.t}</span>
                <div style={{ position: "relative", height: 14, background: C.line2, borderRadius: 7 }}>
                  <div style={{ position: "absolute", inset: "0 auto 0 0", width: `${p * 100}%`, background: KIND[k.kind].color, borderRadius: 7, transition: "width .3s ease" }} />
                  <div style={{ position: "absolute", top: -3, bottom: -3, left: `calc(${base[i] * 100}% - 1px)`, width: 2, background: C.ink, opacity: 0.55, borderRadius: 1 }} />
                </div>
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 12.5, color: C.ink }}>{Math.round(p * 100)}%</span>
              </div>
            );
          })}
          {tipNode}
        </div>
        <div style={{ marginTop: 8 }}><Legend items={Object.values(KIND).map((k) => ({ label: k.label, color: k.color }))} /></div>
      </div>

      <div className="callout" style={{ "--callout": has ? C.violet : C.line }}>
        <span className="label" style={{ display: "block", marginBottom: 2 }}>likeliest continuation</span>
        I'd like an apple <b>{TOKENS[top].t}</b> {TOKENS[top].line}
      </div>
      <Caption>
        {ADAPTERS[adapter].desc} {has && (merged ? "Merged: same outputs ✓, no extra latency; subtract B·A to unmerge. " : "Side path: swap adapters per request on one copy of W. ")}
        Probabilities are illustrative, shown among these six candidates.
      </Caption>
    </div>
  );
}

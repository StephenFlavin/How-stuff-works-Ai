// Tab 3 of "What a neural network does": the hidden layer of tab 2 written as
// one matrix multiplication, with the live (trained) weights.
import { C } from "../../theme.js";
import { Slider, Caption, Callout } from "../../ui/index.js";
import { useElementWidth } from "../../lib/hooks.js";
import { forward } from "./network-net.js";

const sgn = (v, d) => (v < -0.5 * 10 ** -d ? "−" : "+") + Math.abs(v).toFixed(d);

export function MatrixTab({ net }) {
  const [attachSize, width] = useElementWidth(600);
  const W = Math.max(260, width);
  const { n, P, bend, probe, setProbe, sel, setSel, steps } = net;
  const f = forward(P, probe.x, probe.y, bend);

  const ops = W < 400 ? { mul: 13, add: 13, eq: 13, bend: 20 } : { mul: 20, add: 20, eq: 20, bend: 34 };
  const cw = Math.max(38, Math.min(64, (W - 4 - ops.mul - ops.add - ops.eq - ops.bend) / 6));
  const d = cw < 50 ? 1 : 2;
  const rowH = 34, top = 40;
  const H = top + n * rowH + 4;
  // column x positions (left edges)
  const xW = 2, xX = xW + 2 * cw + ops.mul, xB = xX + cw + ops.add, xZ = xB + cw + ops.eq, xH = xZ + cw + ops.bend;
  const total = xH + cw;
  const off = Math.max(0, (W - total) / 2);
  const maxW = Math.max(1e-6, ...P.W1.flat().map(Math.abs), ...P.b1.map(Math.abs));
  const maxZ = Math.max(1e-6, ...f.z.map(Math.abs));

  const cell = (x, y, v, scale, key, bold) => {
    const t = Math.min(1, Math.abs(v) / scale);
    return (
      <g key={key}>
        <rect x={x + 1} y={y + 2} width={cw - 2} height={rowH - 4} rx={4} fill={v >= 0 ? C.violet : C.amber} fillOpacity={0.08 + 0.32 * t} />
        <text x={x + cw / 2} y={y + rowH / 2 + 4} textAnchor="middle" fontSize={11.5} fill={C.ink} fontWeight={bold ? 700 : 400}>{sgn(v, d)}</text>
      </g>
    );
  };
  const op = (x, wdt, t, size = 15) => (
    <text x={x + wdt / 2} y={top + (Math.min(n, 2) * rowH) / 2 + 5} textAnchor="middle" fontSize={size} fill={C.ink2}>{t}</text>
  );
  const toggle = (i) => setSel(sel === i ? null : i);

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div ref={attachSize} style={{ width: "100%", minWidth: 0 }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} role="group"
          aria-label={`The hidden layer as one matrix multiplication: ${n} by 2 weight matrix times the input, plus biases, then ${bend ? "ReLU" : "no bend"}.`}>
          <g transform={`translate(${off},0)`}>
            <text x={xW + cw} y={14} textAnchor="middle" fontSize={12} fill={C.ink} fontWeight={700}>W</text>
            <text x={xW + cw} y={30} textAnchor="middle" fontSize={11} fill={C.muted}>{n}×2 weights</text>
            <text x={xX + cw / 2} y={14} textAnchor="middle" fontSize={12} fill={C.apple} fontWeight={700}>x</text>
            <text x={xX + cw / 2} y={30} textAnchor="middle" fontSize={11} fill={C.muted}>input</text>
            <text x={xB + cw / 2} y={14} textAnchor="middle" fontSize={12} fill={C.ink} fontWeight={700}>b</text>
            <text x={xB + cw / 2} y={30} textAnchor="middle" fontSize={11} fill={C.muted}>bias</text>
            <text x={xZ + cw / 2} y={14} textAnchor="middle" fontSize={12} fill={C.ink} fontWeight={700}>z</text>
            <text x={xZ + cw / 2} y={30} textAnchor="middle" fontSize={11} fill={C.muted}>sum</text>
            <text x={xH + cw / 2} y={14} textAnchor="middle" fontSize={12} fill={C.ink} fontWeight={700}>h</text>
            <text x={xH + cw / 2} y={30} textAnchor="middle" fontSize={11} fill={C.muted}>{bend ? "ReLU(z)" : "= z"}</text>
            {op(xW + 2 * cw, ops.mul, "×")}
            {op(xX + cw, ops.add, "+")}
            {op(xB + cw, ops.eq, "=")}
            {op(xZ + cw, ops.bend, bend ? "→" : "=")}
            {/* input vector: 2 rows */}
            {[probe.x, probe.y].map((v, j) => (
              <g key={j}>
                <rect x={xX + 1} y={top + j * rowH + 2} width={cw - 2} height={rowH - 4} rx={4} fill={C.appleTint} stroke={C.apple} strokeWidth={1} />
                <text x={xX + cw / 2} y={top + j * rowH + rowH / 2 + 4} textAnchor="middle" fontSize={11.5} fill={C.ink}>{sgn(v, d)}</text>
              </g>
            ))}
            {P.W1.map((wr, i) => {
              const y = top + i * rowH, on = sel === i;
              return (
                <g key={i} role="button" tabIndex={0} aria-pressed={on} style={{ cursor: "pointer", outline: "none" }}
                  aria-label={`Neuron ${i + 1}: weights ${wr[0].toFixed(2)} and ${wr[1].toFixed(2)}, bias ${P.b1[i].toFixed(2)}, sum ${f.z[i].toFixed(2)}, output ${f.h[i].toFixed(2)}`}
                  onClick={() => toggle(i)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(i); } }}>
                  <rect x={xW - 2} y={y} width={2 * cw + 4} height={rowH} rx={5} fill={on ? C.amberTint : "transparent"} stroke={on ? C.amber : "none"} />
                  {cell(xW, y, wr[0], maxW, "a")}
                  {cell(xW + cw, y, wr[1], maxW, "b")}
                  <rect x={xB - 2} y={y} width={cw + 4} height={rowH} rx={5} fill={on ? C.amberTint : "transparent"} />
                  {cell(xB, y, P.b1[i], maxW, "c")}
                  <rect x={xZ - 2} y={y} width={xH + cw - xZ + 4} height={rowH} rx={5} fill={on ? C.amberTint : "transparent"} />
                  {cell(xZ, y, f.z[i], maxZ, "d")}
                  {cell(xH, y, f.h[i], maxZ, "e", true)}
                </g>
              );
            })}
          </g>
        </svg>
      </div>
      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12.5, color: C.ink2, lineHeight: 1.5 }} aria-live="polite">
        then one more neuron: output = w₂·h {sgn(P.b2, 2)} = <b style={{ color: C.ink }}>{sgn(f.out, 2)}</b> →{" "}
        <b style={{ color: f.p > 0.5 ? C.tech : C.fruit }}>{Math.round(f.p * 100)}% tech</b>
        {steps === 0 && <span style={{ color: C.muted }}> (untrained: train it in “A network”)</span>}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: "6px 16px" }}>
        <Slider label="input x₁ (dim 1)" ariaLabel="input x1" value={round2(probe.x)} min={-1.1} max={1.1} step={0.05} color={C.apple}
          onChange={(v) => setProbe({ ...probe, x: v })} format={(v) => sgn(v, 2)} />
        <Slider label="input x₂ (dim 2)" ariaLabel="input x2" value={round2(probe.y)} min={-1.1} max={1.1} step={0.05} color={C.apple}
          onChange={(v) => setProbe({ ...probe, y: v })} format={(v) => sgn(v, 2)} />
      </div>
      <Caption>Each row of W is one neuron’s weights; row · x + b is that neuron’s sum. The whole layer is one matrix multiply. Tap a row to pick that neuron (its line shows in “A network”).</Caption>
      <Callout color={C.violet} style={{ fontSize: 14 }}>
        Same shape, real scale: in a 7-billion-parameter model each block’s <b>MLP</b> has a 16,384 × 4,096 grid like W (67 million weights) to widen the vector, the bend, then a 4,096 × 16,384 grid to narrow it back. Over 32 blocks that is about 4.3 billion of the 7 billion.
      </Callout>
    </div>
  );
}

const round2 = (v) => Math.round(v * 20) / 20;

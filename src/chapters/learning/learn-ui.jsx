// Small helpers shared by the "How it learns" chapter.
import { useState } from "react";
import { C } from "../../theme.js";
import { useAnimationFrame, useReducedMotion, useElementWidth } from "../../lib/hooks.js";
import { useTip } from "../../ui/index.js";

/** Ease an array of numbers toward `target` (same length). Snaps with reduced motion. */
export function useTweenArray(target, speed = 9) {
  const reduced = useReducedMotion();
  const [value, setValue] = useState(target);
  const settled = value.length === target.length && value.every((v, i) => Math.abs(v - target[i]) < 1e-3);
  useAnimationFrame((dt) => {
    const k = 1 - Math.exp(-speed * dt);
    setValue((cur) => target.map((t, i) => {
      const c = cur[i] ?? t;
      const n = c + (t - c) * k;
      return Math.abs(n - t) < 1e-3 ? t : n;
    }));
  }, !reduced && !settled);
  return reduced || value.length !== target.length ? target : value;
}

/**
 * Minimal line chart: one y-axis, recessive gridlines, 2px lines, hover/tap dots.
 * Laid out at its real pixel width (measured), so labels stay readable on phones.
 * series: [{ values:number[], color, label?, opacity? }]; tipAt(i) -> tooltip text for step i.
 * marker: optional (({ X, Y, x0, x1 }) => svg) drawn under the lines.
 * w is the fallback width before measuring; h is the pixel height.
 */
export function MiniLine({ series, tipAt, xMax, yMax, yMin = 0, w = 300, h = 140, yTicks = [], xLabel, yLabel, fmtY = (v) => v.toFixed(2), directLabels = false, marker, ariaLabel }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const [measureRef, mw] = useElementWidth(w);
  const W = Math.max(160, mw);
  const fs = 12;
  const pad = { l: 34, r: directLabels ? 30 : 10, t: yLabel ? 22 : 10, b: xLabel ? 30 : 16 };
  const iw = W - pad.l - pad.r, ih = h - pad.t - pad.b;
  const X = (i) => pad.l + (xMax <= 0 ? 0 : (i / xMax) * iw);
  const Y = (v) => pad.t + ih - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * ih;
  const n = Math.max(0, ...series.map((s) => s.values.length));
  const every = Math.max(1, Math.ceil(n / 120)); // thin long series to ~120 hover targets
  const colW = Math.max(6, (iw / Math.max(1, xMax)) * every);
  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
      <div style={{ position: "relative" }} ref={tipEl}>
        <svg width={W} height={h} viewBox={`0 0 ${W} ${h}`} style={{ display: "block", overflow: "visible" }} role="img" aria-label={ariaLabel || (yLabel ? `${yLabel} chart` : "line chart")}>
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke={C.line2} strokeWidth={1} />
              <text x={pad.l - 6} y={Y(t) + 4} textAnchor="end" fontSize={fs} fill={C.muted}>{fmtY(t)}</text>
            </g>
          ))}
          <line x1={pad.l} x2={W - pad.r} y1={pad.t + ih} y2={pad.t + ih} stroke={C.line} strokeWidth={1} />
          {xLabel && <text x={pad.l + iw / 2} y={h - 8} textAnchor="middle" fontSize={fs} fill={C.muted}>{xLabel}</text>}
          {xLabel && <text x={pad.l} y={h - 8} textAnchor="start" fontSize={fs} fill={C.muted}>0</text>}
          {xLabel && <text x={W - pad.r} y={h - 8} textAnchor="end" fontSize={fs} fill={C.muted}>{xMax}</text>}
          {yLabel && <text x={pad.l} y={pad.t - 9} fontSize={fs} fill={C.muted} textAnchor="start">{yLabel}</text>}
          {typeof marker === "function" ? marker({ X, Y, x0: pad.l, x1: W - pad.r }) : marker}
          {series.map((s, si) => {
            if (!s.values.length) return null;
            const pts = s.values.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
            const last = s.values.length - 1;
            return (
              <g key={si}>
                <polyline points={pts} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" opacity={s.opacity ?? 1} />
                <circle cx={X(last)} cy={Y(s.values[last])} r={3.2} fill={s.color} />
                {directLabels && s.label && (
                  <text x={X(last) + 6} y={Y(s.values[last]) + 4} fontSize={fs} fontWeight={700} fill={s.color}>{s.label}</text>
                )}
              </g>
            );
          })}
          {tipAt && Array.from({ length: n }, (_, i) => (i % every === 0 || i === n - 1) && (
            <rect key={i} x={X(i) - colW / 2} y={pad.t} width={colW} height={ih} fill="transparent" {...tipOn(tipAt(i))} />
          ))}
        </svg>
        {tipNode}
      </div>
    </div>
  );
}

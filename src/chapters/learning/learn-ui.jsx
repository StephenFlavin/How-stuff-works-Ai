// Small helpers shared by the "How it learns" chapter.
import { useEffect, useState } from "react";
import { C } from "../../theme.js";
import { useAnimationFrame, useReducedMotion } from "../../lib/hooks.js";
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
 * Minimal line chart: one y-axis, recessive gridlines, 2px lines, hover dots.
 * series: [{ values:number[], color, label?, opacity? }]; tipAt(i) -> tooltip text for step i.
 */
export function MiniLine({ series, tipAt, xMax, yMax, yMin = 0, w = 300, h = 140, yTicks = [], xLabel, yLabel, fmtY = (v) => v.toFixed(2), directLabels = false, marker }) {
  const { ref: tipEl, on: tipOn, node: tipNode } = useTip();
  const pad = { l: 34, r: directLabels ? 34 : 10, t: yLabel ? 20 : 10, b: xLabel ? 26 : 14 };
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  const X = (i) => pad.l + (xMax <= 0 ? 0 : (i / xMax) * iw);
  const Y = (v) => pad.t + ih - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * ih;
  const n = Math.max(0, ...series.map((s) => s.values.length));
  const every = Math.max(1, Math.ceil(n / 120)); // thin long series to ~120 hover targets
  const colW = Math.max(6, (iw / Math.max(1, xMax)) * every);
  return (
    <div style={{ position: "relative" }} ref={tipEl}>
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" style={{ display: "block", overflow: "visible" }} role="img" aria-label={yLabel ? `${yLabel} chart` : "line chart"}>
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={w - pad.r} y1={Y(t)} y2={Y(t)} stroke={C.line2} strokeWidth={1} />
            <text x={pad.l - 6} y={Y(t) + 3.5} textAnchor="end" fontSize={10} fill={C.muted}>{fmtY(t)}</text>
          </g>
        ))}
        <line x1={pad.l} x2={w - pad.r} y1={pad.t + ih} y2={pad.t + ih} stroke={C.line} strokeWidth={1} />
        {xLabel && <text x={pad.l + iw / 2} y={h - 6} textAnchor="middle" fontSize={10} fill={C.muted}>{xLabel}</text>}
        {yLabel && <text x={pad.l} y={pad.t - 8} fontSize={10} fill={C.muted} textAnchor="start">{yLabel}</text>}
        {marker}
        {series.map((s, si) => {
          if (!s.values.length) return null;
          const pts = s.values.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
          const last = s.values.length - 1;
          return (
            <g key={si}>
              <polyline points={pts} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" opacity={s.opacity ?? 1} />
              <circle cx={X(last)} cy={Y(s.values[last])} r={3.2} fill={s.color} />
              {directLabels && s.label && (
                <text x={X(last) + 6} y={Y(s.values[last]) + 3.5} fontSize={10} fontWeight={700} fill={s.color}>{s.label}</text>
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
  );
}

/** Callback ref + measured width of an element (ResizeObserver). */
export function useWidth(initial = 600) {
  const [w, setW] = useState(initial);
  const [el, setEl] = useState(null);
  useEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, w];
}

import { createElement } from "react";

/**
 * Slider tick labels at a readable size. The shared .slider-ticks style is
 * 10px, too small on phones, so phones render this row under the Slider instead.
 */
export function Ticks({ items, at }) {
  const base = { fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--muted)", marginTop: -2 };
  if (!at) {
    return createElement("div", { "aria-hidden": true, style: { ...base, display: "flex", justifyContent: "space-between" } },
      items.map((t) => createElement("span", { key: t }, t)));
  }
  // positioned ticks (fractions 0..1 along the track), e.g. for a log-scaled slider
  return createElement("div", { "aria-hidden": true, style: { ...base, position: "relative", height: 16 } },
    items.map((t, i) => createElement("span", {
      key: t,
      style: { position: "absolute", top: 0, whiteSpace: "nowrap", left: `${at[i] * 100}%`, transform: `translateX(${at[i] <= 0 ? 0 : at[i] >= 1 ? -100 : -50}%)` },
    }, t)));
}

/** Format a probability as a percentage with sensible precision. */
export function pct(p) {
  if (p >= 0.995) return "100%";
  if (p >= 0.1) return `${(p * 100).toFixed(0)}%`;
  if (p >= 0.001) return `${(p * 100).toFixed(1)}%`;
  if (p > 0) return "<0.1%";
  return "0%";
}

/** Typographic minus for negative numbers. */
export const signed = (v, d = 1) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);

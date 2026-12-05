import { useEffect, useState } from "react";

/**
 * Measure an element's content width so SVGs can lay out in real pixels
 * (crisp text at every size, rather than scaling a fixed viewBox down).
 * const [ref, width] = useWidth(600); <div ref={ref}>...</div>
 */
export function useWidth(initial = 600) {
  const [el, setEl] = useState(null);
  const [w, setW] = useState(initial);
  useEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setW(Math.max(240, Math.round(entry.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, w];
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

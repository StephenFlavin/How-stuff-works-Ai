// Small shared pieces for the evals step.

/** A labelled number, like a stat tile without the box. */
export function Stat({ label, value, color }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 1, minWidth: 0 }}>
      <span className="label">{label}</span>
      <b style={{ fontFamily: "var(--font-mono)", fontSize: 15, color }}>{value}</b>
    </div>
  );
}

/** Standard normal CDF (Abramowitz-Stegun erf approximation, error < 1e-7). */
export function normCdf(z) {
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-(z * z) / 2);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

/** Half-width of the 95% interval for a binomial proportion, in percentage points. */
export const moe = (p, n) => 1.96 * Math.sqrt((p * (1 - p)) / n) * 100;

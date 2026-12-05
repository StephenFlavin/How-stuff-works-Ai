// Colour tokens as CSS variable references, for use in inline styles and SVG
// attributes (fill={C.apple}). They follow light/dark mode automatically.
// Never hard-code hex colours in components - add a token to theme.css instead.
export const C = {
  bg: "var(--bg)",
  surface: "var(--surface)",
  surface2: "var(--surface-2)",
  raised: "var(--raised)",
  ink: "var(--ink)",
  ink2: "var(--ink-2)",
  muted: "var(--muted)",
  line: "var(--line)",
  line2: "var(--line-2)",
  apple: "var(--apple)",
  tech: "var(--tech)",
  fruit: "var(--fruit)",
  violet: "var(--violet)",
  amber: "var(--amber)",
  appleTint: "var(--apple-tint)",
  techTint: "var(--tech-tint)",
  fruitTint: "var(--fruit-tint)",
  violetTint: "var(--violet-tint)",
  amberTint: "var(--amber-tint)",
  good: "var(--good)",
  bad: "var(--bad)",
  onAccent: "var(--on-accent)",
};

export const FONT = {
  serif: "var(--font-serif)",
  sans: "var(--font-sans)",
  mono: "var(--font-mono)",
};

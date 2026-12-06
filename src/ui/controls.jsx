import { useEffect, useId, useState } from "react";
import { C } from "../theme.js";

/** Primary / secondary button. <Button variant="secondary" small onClick=...> */
export function Button({ variant = "primary", small, className = "", ...rest }) {
  return <button type="button" className={`btn ${variant === "secondary" ? "secondary" : ""} ${small ? "small" : ""} ${className}`} {...rest} />;
}

/**
 * Labelled range slider. Arrow keys on a focused slider never change the step
 * (the app's global keyboard nav ignores form controls).
 * <Slider label="temperature" value={t} min={0} max={2} step={0.05} onChange={setT} color={C.apple} format={(v)=>v.toFixed(2)} ticks={["0","1","2"]} />
 */
export function Slider({ label, value, min, max, step = 1, onChange, color = C.apple, format = (v) => v, ticks, ariaLabel }) {
  const id = useId();
  return (
    <div className="slider" style={{ "--slider-color": color }}>
      <div className="slider-head"><label htmlFor={id}>{label}</label><b>{format(value)}</b></div>
      <input id={id} type="range" min={min} max={max} step={step} value={value} aria-label={ariaLabel || (typeof label === "string" ? label : undefined)}
        onChange={(e) => onChange(parseFloat(e.target.value))} />
      {ticks && <div className="slider-ticks">{ticks.map((t, i) => <span key={i}>{t}</span>)}</div>}
    </div>
  );
}

/** Segmented toggle. options: [{value, label}] */
export function Segmented({ options, value, onChange, ariaLabel }) {
  return (
    <div className="seg" role="group" aria-label={ariaLabel}>
      {options.map((o) => (
        <button key={String(o.value)} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

/** Horizontal meter: label, value text, filled bar (0..1). */
export function Meter({ label, value, display, color = C.apple }) {
  return (
    <div className="meter">
      <div className="meter-head"><span>{label}</span><b>{display ?? value.toFixed(2)}</b></div>
      <div className="meter-track"><div className="meter-fill" style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%`, background: color }} /></div>
    </div>
  );
}

/** Small mono caption under a visual. */
export function Caption({ children, style, center }) {
  return <div className="caption" style={{ textAlign: center ? "center" : undefined, ...style }}>{children}</div>;
}

/** Mono uppercase section label. */
export function Label({ children, style }) {
  return <div className="label" style={style}>{children}</div>;
}

/** Tinted callout box. color is the left rule. */
export function Callout({ children, color = C.amber, style }) {
  return <div className="callout" style={{ "--callout": color, ...style }}>{children}</div>;
}

/** Legend for >= 2 series: items [{label, color}] */
export function Legend({ items }) {
  return <div className="legend">{items.map((it) => <span key={it.label}><i style={{ background: it.color }} />{it.label}</span>)}</div>;
}

/**
 * Hover tooltip layer for SVG/HTML charts. Wrap the chart in a
 * position:relative container, then:
 *   const { ref: attachTip, on: tipOn, node: tipNode } = useTip();   // destructure: lint rejects ref={tip.ref}
 *   <div style={{position:"relative"}} ref={attachTip}> <svg> <rect {...tipOn("fast · 42%")} /> </svg> {tipNode} </div>
 */
export function useTip() {
  const [state, setState] = useState(null);
  const [el, setEl] = useState(null);
  // Touch has no hover: a tap shows the tip and it stays until the next tap
  // elsewhere or a few seconds pass (pointerleave fires right after a tap).
  useEffect(() => {
    if (!state?.touch) return;
    const id = setTimeout(() => setState(null), 3500);
    const away = (e) => { if (!el || !el.contains(e.target)) setState(null); };
    document.addEventListener("pointerdown", away);
    return () => { clearTimeout(id); document.removeEventListener("pointerdown", away); };
  }, [state, el]);
  const place = (e, content) => {
    if (!el) return;
    const r = el.getBoundingClientRect();
    // keep the tip inside the container horizontally
    // the tip is centred on x and up to 260px wide: keep its whole box inside
    const half = Math.min(130, r.width / 2);
    const x = Math.max(half, Math.min(r.width - half, e.clientX - r.left));
    setState({ x, y: e.clientY - r.top, content, touch: e.pointerType === "touch" });
  };
  return {
    ref: setEl,
    on: (content) => ({
      onPointerEnter: (e) => place(e, content),
      onPointerMove: (e) => { if (e.pointerType !== "touch") place(e, content); },
      onPointerDown: (e) => { if (e.pointerType === "touch") place(e, content); },
      onPointerLeave: (e) => { if (e.pointerType !== "touch") setState(null); },
    }),
    node: state ? <div className="chart-tip" style={{ left: state.x, top: state.y }}>{state.content}</div> : null,
  };
}

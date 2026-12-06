import { useEffect, useRef, useState, useSyncExternalStore } from "react";

/** true when the user asked the OS for reduced motion. Animations should then jump to their end state. */
export function useReducedMotion() {
  return useSyncExternalStore(
    (cb) => {
      const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
      mq.addEventListener("change", cb);
      return () => mq.removeEventListener("change", cb);
    },
    () => window.matchMedia("(prefers-reduced-motion: reduce)").matches,
    () => false,
  );
}

/**
 * Run cb(dtSeconds, elapsedSeconds) every animation frame while `active`.
 * The loop stops when active is false - never leave a rAF loop running idle.
 * Keep side effects out of setState updater functions (StrictMode runs them twice).
 */
export function useAnimationFrame(cb, active = true) {
  const cbRef = useRef(cb);
  useEffect(() => { cbRef.current = cb; });
  useEffect(() => {
    if (!active) return;
    let id, last = performance.now();
    const start = last;
    const loop = (now) => {
      cbRef.current(Math.max(0, now - last) / 1000, Math.max(0, now - start) / 1000);
      last = now;
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [active]);
}

/**
 * Smoothly ease a number toward `target`. Returns the current animated value.
 * Stops its rAF loop once settled. With reduced motion it snaps.
 */
export function useTween(target, speed = 8) {
  const reduced = useReducedMotion();
  const [value, setValue] = useState(target);
  const valueRef = useRef(target);
  const settled = Math.abs(value - target) < 1e-3;
  useAnimationFrame((dt) => {
    const k = 1 - Math.exp(-speed * dt);
    let next = valueRef.current + (target - valueRef.current) * k;
    if (Math.abs(next - target) < 1e-3) next = target;
    valueRef.current = next;
    setValue(next);
  }, !reduced && !settled);
  return reduced ? target : value;
}

/**
 * Drag-to-rotate helper for 3D SVG scenes. Returns [rotY, handlers, dragging].
 * Spread the handlers on the <svg>. Uses pointer events (mouse + touch + pen).
 */
export function useDragRotate(initial = 0.5, { autoRotate = false, speed = 0.12 } = {}) {
  const reduced = useReducedMotion();
  const [rot, setRot] = useState(initial);
  const [dragging, setDragging] = useState(false);
  const drag = useRef(null);
  useAnimationFrame((dt) => setRot((r) => r + speed * dt), autoRotate && !dragging && !reduced);
  const handlers = {
    onPointerDown: (e) => { drag.current = { x: e.clientX, r: rot }; setDragging(true); e.currentTarget.setPointerCapture?.(e.pointerId); },
    onPointerMove: (e) => { if (drag.current) setRot(drag.current.r + (e.clientX - drag.current.x) * 0.008); },
    onPointerUp: () => { drag.current = null; setDragging(false); },
    onPointerCancel: () => { drag.current = null; setDragging(false); },
    style: { touchAction: "pan-y", cursor: dragging ? "grabbing" : "grab" },
  };
  return [rot, handlers, dragging];
}

/**
 * Measure an element's content width. Attach the returned callback ref to a
 * block-level wrapper with width:100% and min-width:0 (NOT to something whose
 * width comes from its own content, or it can never shrink). Lay SVGs out at
 * this real pixel width on phones instead of scaling a desktop viewBox down,
 * so text stays >= 11px.
 *   const [measureRef, width] = useElementWidth(640);
 *   <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}> ... </div>
 */
export function useElementWidth(fallback = 640) {
  const [el, setEl] = useState(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, width];
}

function useMedia(query) {
  return useSyncExternalStore(
    (cb) => { const mq = window.matchMedia(query); mq.addEventListener("change", cb); return () => mq.removeEventListener("change", cb); },
    () => window.matchMedia(query).matches,
    () => false,
  );
}

/** true on phone-width screens (<= 560px). Use for mobile-specific layouts of a visual. */
export const useNarrow = () => useMedia("(max-width: 560px)");

/** true when the primary pointer is a finger: no hover, so anything hover-only needs a tap equivalent. */
export const useCoarsePointer = () => useMedia("(pointer: coarse), (hover: none)");

import { useEffect, useState } from "react";
import { useDragRotate } from "../../lib/hooks.js";
import { project3d } from "../../lib/math.js";
import { C } from "../../theme.js";

const GROUP_COLOR = { apple: C.apple, tech: C.tech, fruit: C.fruit, other: C.muted, amber: C.amber };
const ORIGIN = { x: 0, y: 0, z: 0 };
const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });

/**
 * A small rotatable 3D scatter of word vectors, drawn in SVG.
 *
 * points: [{ id, label, p:{x,y,z}, group, size?, ghost?, dim?, ring?, bold?, below? }]
 *   group picks the colour (apple | tech | fruit | other | amber); ghost = hollow
 *   dashed marker; dim = faded; ring = amber highlight ring; size scales radius.
 * lines:  [{ a:{x,y,z}, b:{x,y,z}, color, dash, width, opacity }] (use `origin`
 *   for rays from the origin).
 * active: id to emphasise; onHover(id|null), onSelect(id) for interaction.
 */
export function Scene({ points, lines = [], active, onHover, onSelect, center = ORIGIN, width: maxW = 600, height: maxH = 430, zoom: baseZoom = 0.62, initialRot = 0.35, axisLabels = true, ariaLabel = "3D plot of word vectors. Drag to rotate." }) {
  const [rot, handlers, dragging] = useDragRotate(initialRot);
  // Match the viewBox to the real width so labels stay readable on phones.
  const [el, setEl] = useState(null);
  const [boxW, setBoxW] = useState(maxW);
  useEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setBoxW(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  const narrow = boxW < 520;
  const width = narrow ? Math.max(300, boxW) : maxW;
  // keep the desktop's scale-to-width ratio, with a little extra height
  const height = narrow ? Math.round(Math.max(220, (width * maxH) / maxW * 1.2)) : maxH;
  const zoom = narrow ? (width * baseZoom * Math.min(maxW, maxH)) / maxW / Math.min(width, height) * 1.1 : baseZoom;
  const rotX = -0.32;
  const P = (p) => project3d(sub(p, center), rot, rotX, width, height, zoom);
  const o = P(ORIGIN);
  const axes = [
    { k: "dim 1", p: { x: 1.15, y: 0, z: 0 } },
    { k: "dim 2", p: { x: 0, y: 1.15, z: 0 } },
    { k: "dim 3", p: { x: 0, y: 0, z: 1.15 } },
  ].map((a) => ({ ...a, s: P(a.p) }));

  const drawn = points.map((pt) => ({ ...pt, s: P(pt.p) })).sort((a, b) => b.s.depth - a.s.depth);

  return (
    <div ref={setEl}>
    <svg viewBox={`0 0 ${width} ${height}`} width="100%" role="img" aria-label={ariaLabel}
      {...handlers} style={{ ...handlers.style, display: "block", userSelect: "none", WebkitUserSelect: "none" }}>
      {/* axes from the origin */}
      {axes.map((a) => (
        <g key={a.k}>
          <line x1={o.sx} y1={o.sy} x2={a.s.sx} y2={a.s.sy} stroke={C.line} strokeWidth={1} strokeDasharray="3 4" />
          <text x={a.s.sx} y={a.s.sy} dy={-4} textAnchor="middle" fontSize={10} fill={C.muted}>{axisLabels ? a.k : ""}</text>
        </g>
      ))}
      <circle cx={o.sx} cy={o.sy} r={3} fill={C.muted} />
      <text x={o.sx} y={o.sy + 14} textAnchor="middle" fontSize={10} fill={C.muted}>origin</text>

      {lines.map((l, i) => {
        const a = P(l.a), b = P(l.b);
        return <line key={i} x1={a.sx} y1={a.sy} x2={b.sx} y2={b.sy} stroke={l.color || C.ink2} strokeWidth={l.width || 1.5}
          strokeDasharray={l.dash} strokeOpacity={l.opacity ?? 1} strokeLinecap="round" />;
      })}

      {drawn.map((pt) => {
        const color = GROUP_COLOR[pt.group] || C.ink2;
        const isActive = pt.id === active;
        const big = pt.group === "apple" || pt.group === "amber";
        const r = (big ? 9 : 6.5) * (pt.size || 1) * pt.s.persp * (narrow ? 0.85 : 1);
        const fs = (big || isActive || pt.bold ? 14 : 12) * Math.min(1.1, pt.s.persp) * (narrow ? 0.86 : 1);
        const op = pt.dim ? 0.32 : 1;
        return (
          <g key={pt.id} opacity={pt.opacity ?? 1}
            onPointerEnter={() => !dragging && onHover?.(pt.id)}
            onPointerLeave={() => onHover?.(null)}
            onPointerDown={() => onSelect?.(pt.id)}
            onFocus={() => onHover?.(pt.id)} onBlur={() => onHover?.(null)}
            tabIndex={onSelect || onHover ? 0 : undefined} role={onSelect ? "button" : undefined}
            aria-label={onSelect ? pt.label : undefined}
            onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect?.(pt.id); } }}
            style={{ outline: "none" }}>
            {(pt.ring || isActive) && <circle cx={pt.s.sx} cy={pt.s.sy} r={r + 5} fill="none" stroke={C.amber} strokeWidth={2} />}
            {pt.ghost
              ? <circle cx={pt.s.sx} cy={pt.s.sy} r={r} fill={C.surface} stroke={color} strokeWidth={1.6} strokeDasharray="3 2" opacity={op} />
              : <circle cx={pt.s.sx} cy={pt.s.sy} r={r} fill={color} stroke={C.surface} strokeWidth={1.5} opacity={op} />}
            {pt.label && (
              <text x={pt.s.sx} y={pt.below ? pt.s.sy + r + fs + 2 : pt.s.sy - r - 6} textAnchor="middle" fontSize={fs}
                fontWeight={big || isActive || pt.bold ? 700 : 500} fill={pt.dim ? C.muted : C.ink}
                stroke={C.surface} strokeWidth={3.5} strokeLinejoin="round" paintOrder="stroke"
                style={{ fontFamily: "var(--font-sans)", pointerEvents: "none" }}>{pt.label}</text>
            )}
            <circle cx={pt.s.sx} cy={pt.s.sy} r={Math.max(r + 6, 13)} fill="transparent" />
          </g>
        );
      })}
    </svg>
    </div>
  );
}

import { useMemo, useRef } from "react";
import { useDragRotate, useElementWidth } from "../../lib/hooks.js";
import { project3d } from "../../lib/math.js";
import { C } from "../../theme.js";

const GROUP_COLOR = { apple: C.apple, tech: C.tech, fruit: C.fruit, other: C.muted, amber: C.amber };
const ORIGIN = { x: 0, y: 0, z: 0 };
const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
const TAP_SLOP = 10; // px a finger may wander and still count as a tap
const ROT_X = -0.32;
const AXES = [
  { k: "dim 1", p: { x: 1.15, y: 0, z: 0 } },
  { k: "dim 2", p: { x: 0, y: 1.15, z: 0 } },
  { k: "dim 3", p: { x: 0, y: 0, z: 1.15 } },
];

/**
 * Phone framing: the unit-scale screen extent of the points over a swing of
 * rotation around the starting angle, so the cloud fills the width, the height
 * hugs it, and the zoom stays fixed while the user rotates (far turns may clip).
 */
function extent(ps, rot0, swing = 0.45) {
  let u0 = 0, u1 = 0, v0 = 0, v1 = 0;
  for (let i = 0; i <= 12; i++) {
    const rot = rot0 - swing + (i / 12) * swing * 2;
    for (const p of ps) {
      const s = project3d(p, rot, ROT_X, 1, 1, 1);
      u0 = Math.min(u0, s.sx - 0.5); u1 = Math.max(u1, s.sx - 0.5);
      v0 = Math.min(v0, s.sy - 0.5); v1 = Math.max(v1, s.sy - 0.5);
    }
  }
  return { u: Math.max(-u0, u1), v0, v1 };
}

/**
 * A small rotatable 3D scatter of word vectors, drawn in SVG.
 *
 * points: [{ id, label, p:{x,y,z}, group, size?, ghost?, dim?, ring?, bold?, below? }]
 *   group picks the colour (apple | tech | fruit | other | amber); ghost = hollow
 *   dashed marker; dim = faded; ring = amber highlight ring; size scales radius.
 * lines:  [{ a:{x,y,z}, b:{x,y,z}, color, dash, width, opacity }] (use `origin`
 *   for rays from the origin).
 * active: id to emphasise; onHover(id|null) (mouse/keyboard only), onSelect(id)
 *   fires on a tap or click: the nearest point within a generous radius wins,
 *   so small, crowded markers are easy to hit with a finger.
 * autoRotate: turn slowly on its own (paused while dragging, off with reduced motion).
 * On phones (< 520px wide) the scene is laid out at its real pixel width:
 *   the cloud is fitted to the width over a full turn of rotation, and the height
 *   hugs it (capped at phoneMaxAspect x width).
 */
export function Scene({ points, lines = [], active, onHover, onSelect, center = ORIGIN, width: maxW = 600, height: maxH = 430, zoom: baseZoom = 0.62, initialRot = 0.35, axisLabels = true, phoneMaxAspect = 1.1, autoRotate = false, ariaLabel = "3D plot of word vectors. Drag to rotate." }) {
  const [rot, handlers] = useDragRotate(initialRot, { autoRotate, speed: 0.07 });
  const [measureRef, boxW] = useElementWidth(maxW);
  const svgRef = useRef(null);
  const down = useRef(null);
  const narrow = boxW < 520;
  const width = narrow ? Math.max(280, boxW) : maxW;
  // phones: fit the cloud (over every rotation) to the real width, and let the
  // height follow the content instead of shrinking a desktop viewBox
  const pointKey = points.map((pt) => pt.id).join();
  const ext = useMemo(() => extent([ORIGIN, ...points.map((pt) => pt.p)].map((p) => sub(p, center)), initialRot),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [pointKey, initialRot, center.x, center.y, center.z]);
  const PAD_X = 34, PAD_TOP = 30, PAD_BOT = 24;
  const fitScale = Math.min((width / 2 - PAD_X) / ext.u, (width * phoneMaxAspect - PAD_TOP - PAD_BOT) / (ext.v1 - ext.v0));
  const height = narrow ? Math.round((ext.v1 - ext.v0) * fitScale + PAD_TOP + PAD_BOT) : maxH;
  const P = narrow
    ? (p) => {
      const s = project3d(sub(p, center), rot, ROT_X, 1, 1, 1);
      return { ...s, sx: width / 2 + (s.sx - 0.5) * fitScale, sy: PAD_TOP + (s.sy - 0.5 - ext.v0) * fitScale };
    }
    : (p) => project3d(sub(p, center), rot, ROT_X, width, height, baseZoom);
  const o = P(ORIGIN);
  const axes = AXES.map((a) => ({ ...a, s: P(a.p) }));

  const drawn = points.map((pt) => ({ ...pt, s: P(pt.p) })).sort((a, b) => b.s.depth - a.s.depth);
  const minFs = narrow ? 11.5 : 11;
  const interactive = !!(onSelect || onHover);
  const hovered = useRef(null);

  // The point nearest a pointer event, within reach (css px). Crowded markers
  // stay easy to hit: whichever centre is closest wins, not whichever is on top.
  const nearest = (e, reachPx) => {
    const svg = svgRef.current;
    if (!svg) return null;
    const r = svg.getBoundingClientRect();
    const k = width / r.width; // css px -> viewBox units
    const x = (e.clientX - r.left) * k, y = (e.clientY - r.top) * k;
    let best = null, bestD = Infinity;
    for (const pt of drawn) {
      if (pt.opacity === 0) continue;
      const dist = Math.hypot(pt.s.sx - x, pt.s.sy - y);
      if (dist < bestD) { bestD = dist; best = pt; }
    }
    return best && bestD <= reachPx * k ? best.id : null;
  };
  const setHover = (id) => { if (hovered.current !== id) { hovered.current = id; onHover?.(id); } };

  // Tap / click selects the nearest point; a drag that rotates is not a tap.
  const onDown = (e) => { down.current = { x: e.clientX, y: e.clientY }; handlers.onPointerDown(e); };
  const onMove = (e) => {
    handlers.onPointerMove(e);
    if (onHover && e.pointerType !== "touch" && !down.current) setHover(nearest(e, 22));
  };
  const onUp = (e) => {
    handlers.onPointerUp(e);
    const d = down.current;
    down.current = null;
    if (!onSelect || !d || Math.hypot(e.clientX - d.x, e.clientY - d.y) > TAP_SLOP) return;
    const id = nearest(e, e.pointerType === "touch" ? 32 : 22);
    if (id) onSelect(id);
  };
  const onCancel = (e) => { down.current = null; handlers.onPointerCancel(e); };
  const onLeave = () => setHover(null);

  return (
    <div ref={measureRef} style={{ width: "100%", minWidth: 0 }}>
    <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} width="100%" role="img" aria-label={ariaLabel}
      onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onCancel} onPointerLeave={onLeave}
      style={{ ...handlers.style, display: "block", userSelect: "none", WebkitUserSelect: "none", WebkitTapHighlightColor: "transparent" }}>
      {/* axes from the origin */}
      {axes.map((a) => (
        <g key={a.k}>
          <line x1={o.sx} y1={o.sy} x2={a.s.sx} y2={a.s.sy} stroke={C.line} strokeWidth={1} strokeDasharray="3 4" />
          <text x={a.s.sx} y={a.s.sy} dy={-4} textAnchor="middle" fontSize={minFs} fill={C.muted}>{axisLabels ? a.k : ""}</text>
        </g>
      ))}
      <circle cx={o.sx} cy={o.sy} r={3} fill={C.muted} />
      <text x={o.sx} y={o.sy + 15} textAnchor="middle" fontSize={minFs} fill={C.muted}>origin</text>

      {lines.map((l, i) => {
        const a = P(l.a), b = P(l.b);
        return <line key={i} x1={a.sx} y1={a.sy} x2={b.sx} y2={b.sy} stroke={l.color || C.ink2} strokeWidth={l.width || 1.5}
          strokeDasharray={l.dash} strokeOpacity={l.opacity ?? 1} strokeLinecap="round" />;
      })}

      {drawn.map((pt) => {
        const color = GROUP_COLOR[pt.group] || C.ink2;
        const isActive = pt.id === active;
        const big = pt.group === "apple" || pt.group === "amber";
        const r = (big ? 9 : 6.5) * (pt.size || 1) * pt.s.persp * (narrow ? 0.9 : 1);
        const fs = Math.max(minFs, (big || isActive || pt.bold ? 14 : 12.5) * Math.min(1.1, pt.s.persp) * (narrow ? 0.92 : 1));
        const op = pt.dim ? 0.32 : 1;
        return (
          <g key={pt.id} opacity={pt.opacity ?? 1}
            onFocus={() => onHover?.(pt.id)} onBlur={() => onHover?.(null)}
            tabIndex={interactive ? 0 : undefined} role={onSelect ? "button" : undefined}
            aria-label={onSelect ? pt.label : undefined} aria-pressed={onSelect ? isActive : undefined}
            onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect?.(pt.id); } }}
            style={{ outline: "none", cursor: onSelect ? "pointer" : undefined }}>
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
            {/* invisible 40px target (selection itself uses nearest-centre, see onUp) */}
            {interactive && <circle cx={pt.s.sx} cy={pt.s.sy} r={Math.max(r + 6, 20)} fill="transparent" />}
          </g>
        );
      })}
    </svg>
    </div>
  );
}

// Retrieval, tab 3: exact vs approximate nearest-neighbour search. 80 chunk
// vectors (seeded, 2D for drawing) are clustered into buckets with k-means
// (an IVF-style index); approximate search only scans the nearest buckets.
import { useState } from "react";
import { C } from "../../theme.js";
import { Slider, Segmented, Caption, Legend, Button } from "../../ui/index.js";
import { useElementWidth } from "../../lib/hooks.js";
import { rng, clamp } from "../../lib/math.js";

const TOPICS = [
  { name: "baking", x: 0.18, y: 0.3, t: "fruit" },
  { name: "varieties", x: 0.32, y: 0.52, t: "fruit" },
  { name: "orchards", x: 0.12, y: 0.74, t: "fruit" },
  { name: "cider", x: 0.36, y: 0.84, t: "fruit" },
  { name: "iPhone", x: 0.64, y: 0.38, t: "tech" },
  { name: "Mac", x: 0.86, y: 0.54, t: "tech" },
  { name: "shares", x: 0.8, y: 0.18, t: "tech" },
  { name: "history", x: 0.62, y: 0.78, t: "tech" },
];
const NB = 9; // buckets

function gauss(r) { const u = Math.max(1e-9, r()), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function build() {
  const r = rng(11);
  const pts = [];
  TOPICS.forEach((tp) => { for (let i = 0; i < 10; i++) pts.push({ x: clamp(tp.x + gauss(r) * 0.065, 0.03, 0.97), y: clamp(tp.y + gauss(r) * 0.065, 0.03, 0.97), topic: tp }); });
  pts.forEach((p, i) => { p.id = i + 1; });
  // k-means, seeded init with k-means++ style spreading
  const cents = [{ x: pts[0].x, y: pts[0].y }];
  while (cents.length < NB) {
    let best = null, bd = -1;
    for (const p of pts) { const d = Math.min(...cents.map((c) => Math.hypot(c.x - p.x, c.y - p.y))); if (d > bd) { bd = d; best = p; } }
    cents.push({ x: best.x, y: best.y });
  }
  for (let it = 0; it < 15; it++) {
    pts.forEach((p) => { p.b = nearestIdx(cents, p); });
    cents.forEach((c, k) => { const m = pts.filter((p) => p.b === k); if (m.length) { c.x = m.reduce((s, p) => s + p.x, 0) / m.length; c.y = m.reduce((s, p) => s + p.y, 0) / m.length; } });
  }
  const hulls = cents.map((_, k) => hull(pts.filter((p) => p.b === k)));
  return { pts, cents, hulls };
}
function nearestIdx(cs, p) { let bi = 0, bd = Infinity; cs.forEach((c, i) => { const d = Math.hypot(c.x - p.x, c.y - p.y); if (d < bd) { bd = d; bi = i; } }); return bi; }
function hull(ps) {
  const a = [...ps].sort((p, q) => p.x - q.x || p.y - q.y);
  if (a.length < 3) return a;
  const cross = (o, p, q) => (p.x - o.x) * (q.y - o.y) - (p.y - o.y) * (q.x - o.x);
  const lo = [], up = [];
  for (const p of a) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
  for (const p of [...a].reverse()) { while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}
const IDX = build();

function search(q, k, approx, nprobe) {
  const dist = (p) => Math.hypot(p.x - q.x, p.y - q.y);
  const exact = [...IDX.pts].sort((a, b) => dist(a) - dist(b)).slice(0, k);
  if (!approx) return { found: exact, exact, compared: IDX.pts.length, probed: new Set() };
  const order = IDX.cents.map((c, i) => [Math.hypot(c.x - q.x, c.y - q.y), i]).sort((a, b) => a[0] - b[0]).slice(0, nprobe).map((x) => x[1]);
  const probed = new Set(order);
  const cand = IDX.pts.filter((p) => probed.has(p.b));
  return { found: [...cand].sort((a, b) => dist(a) - dist(b)).slice(0, k), exact, compared: cand.length, probed };
}
// a query spot where 1-bucket search misses the most true neighbours (computed, not hand-picked)
const TRICKY = (() => {
  // among spots where one bucket misses a true top-3 neighbour, take the one closest to a real chunk
  let best = { x: 0.5, y: 0.5 }, bd = Infinity;
  for (let x = 0.1; x <= 0.9; x += 0.02) for (let y = 0.1; y <= 0.9; y += 0.02) {
    const s = search({ x, y }, 3, true, 1);
    const miss = s.exact.filter((p) => !s.found.includes(p)).length;
    const d = Math.hypot(s.exact[0].x - x, s.exact[0].y - y);
    if (miss === 1 && d < bd) { bd = d; best = { x, y }; }
  }
  return best;
})();
const PRESETS = [
  { label: "pie question", q: { x: 0.21, y: 0.33 } },
  { label: "share price", q: { x: 0.77, y: 0.22 } },
  { label: "tricky spot", q: TRICKY },
];

export function SearchPanel() {
  const [q, setQ] = useState(PRESETS[0].q);
  const [approx, setApprox] = useState(true);
  const [nprobe, setNprobe] = useState(1);
  const [k, setK] = useState(3);
  const [attach, width] = useElementWidth(520);
  const w = width, h = Math.round(clamp(w * 0.62, 220, 330)), pad = 10;
  const X = (x) => pad + x * (w - 2 * pad), Y = (y) => pad + y * (h - 2 * pad);
  const res = search(q, k, approx, nprobe);
  const foundSet = new Set(res.found), exactSet = new Set(res.exact);
  const hits = res.found.filter((p) => exactSet.has(p)).length;
  const missed = res.exact.filter((p) => !foundSet.has(p));

  const setFromEvent = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    setQ({ x: clamp((e.clientX - r.left - pad) / (w - 2 * pad), 0.02, 0.98), y: clamp((e.clientY - r.top - pad) / (h - 2 * pad), 0.02, 0.98) });
  };
  const onKey = (e) => {
    const d = { ArrowLeft: [-0.03, 0], ArrowRight: [0.03, 0], ArrowUp: [0, -0.03], ArrowDown: [0, 0.03] }[e.key];
    if (!d) return;
    e.preventDefault(); e.stopPropagation();
    setQ({ x: clamp(q.x + d[0], 0.02, 0.98), y: clamp(q.y + d[1], 0.02, 0.98) });
  };

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: 8 }}>
        <Segmented ariaLabel="Search method" value={approx} onChange={setApprox} options={[{ value: false, label: "Exact" }, { value: true, label: "Approximate" }]} />
      </div>
      <div className="row" style={{ gap: 6 }}>
        <span className="label">query</span>
        {PRESETS.map((p) => (
          <Button key={p.label} small variant={p.q === q ? "primary" : "secondary"} onClick={() => setQ(p.q)}>{p.label}</Button>
        ))}
      </div>
      <div ref={attach} style={{ width: "100%", minWidth: 0 }}>
        <svg width={w} height={h} tabIndex={0} onKeyDown={onKey}
          onPointerDown={setFromEvent} onPointerMove={(e) => { if (e.buttons && e.pointerType !== "touch") setFromEvent(e); }}
          style={{ display: "block", background: C.surface, border: `1px solid ${C.line}`, borderRadius: 8, touchAction: "pan-y", cursor: "crosshair" }}
          role="application" aria-label={`Map of 80 chunk vectors. Tap or use arrow keys to move the query. ${approx ? `Approximate search compared ${res.compared} of 80 and found ${hits} of the true ${k} nearest.` : `Exact search compared all 80.`}`}>
          {approx && IDX.hulls.map((hl, i) => hl.length > 2 && (
            <polygon key={i} points={hl.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")} fill={res.probed.has(i) ? C.violetTint : "none"}
              stroke={res.probed.has(i) ? C.violet : C.line} strokeWidth={res.probed.has(i) ? 1.5 : 1} strokeDasharray={res.probed.has(i) ? "none" : "3 3"} strokeLinejoin="round" />
          ))}
          {res.found.map((p) => <line key={`l${p.id}`} x1={X(q.x)} y1={Y(q.y)} x2={X(p.x)} y2={Y(p.y)} stroke={C.apple} strokeWidth={1.3} />)}
          {IDX.pts.map((p) => {
            const faded = approx && !res.probed.has(p.b);
            return <circle key={p.id} cx={X(p.x)} cy={Y(p.y)} r={foundSet.has(p) ? 5.5 : 4} fill={p.topic.t === "fruit" ? C.fruit : C.tech} opacity={faded ? 0.28 : 1} stroke={foundSet.has(p) ? C.ink : "none"} strokeWidth={1.4} />;
          })}
          {missed.map((p) => <circle key={`m${p.id}`} cx={X(p.x)} cy={Y(p.y)} r={9} fill="none" stroke={C.bad} strokeWidth={1.6} strokeDasharray="3 2" />)}
          {approx && IDX.cents.map((c, i) => (
            <path key={`c${i}`} d={`M${X(c.x) - 5},${Y(c.y)}h10M${X(c.x)},${Y(c.y) - 5}v10`} stroke={res.probed.has(i) ? C.violet : C.muted} strokeWidth={2} />
          ))}
          <circle cx={X(q.x)} cy={Y(q.y)} r={7} fill={C.apple} stroke={C.surface} strokeWidth={2} />
        </svg>
      </div>
      <Legend items={[{ label: "fruit chunk", color: C.fruit }, { label: "company chunk", color: C.tech }, { label: "query (tap the map)", color: C.apple }, ...(approx ? [{ label: "bucket searched", color: C.violet }, { label: "missed", color: C.bad }] : [])]} />
      <div className="row" style={{ gap: 14, alignItems: "flex-end" }}>
        <div style={{ flex: "1 1 140px" }}><Slider label="top k" value={k} min={1} max={6} step={1} onChange={setK} color={C.apple} /></div>
        {approx && <div style={{ flex: "1 1 140px" }}><Slider label="buckets scanned" value={nprobe} min={1} max={NB} step={1} onChange={setNprobe} color={C.violet} format={(v) => `${v}/${NB}`} /></div>}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8, fontFamily: "var(--font-mono)", fontSize: 12, color: C.muted }} aria-live="polite">
        <div>vectors compared<br /><b style={{ color: C.ink, fontSize: 14 }}>{res.compared} of {IDX.pts.length}</b>{approx && <span> (+{NB} centres)</span>}</div>
        <div>true top {k} found<br /><b style={{ color: hits < k ? C.bad : C.ink, fontSize: 14 }}>{hits} of {k}</b></div>
      </div>
      <Caption style={{ color: C.ink2 }}>
        {approx
          ? missed.length
            ? `Missed ${missed.length}: ${missed.length > 1 ? "they sit" : "it sits"} just over a bucket border. Search more buckets to catch ${missed.length > 1 ? "them" : "it"}, at the price of more comparisons.`
            : "The index first compares the query with each bucket's centre (+), then only scans the closest buckets."
          : "Exact search measures the distance to every vector: always right, but the work grows with every chunk you add."}
      </Caption>
      <Caption>
        2D distances stand in for cosine similarity in hundreds of dimensions. At real scale, say 10 million vectors in 4,000 buckets, scanning 20 buckets checks about 0.5% of them (rough figures).
      </Caption>
    </div>
  );
}

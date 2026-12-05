// Mobile audit: emulates touch phones and measures, per step,
//  - horizontal overflow (page or elements wider than the viewport)
//  - rendered SVG/HTML text smaller than 11px on screen (SVG viewBox scaling shrinks text)
//  - tap targets (buttons, range inputs, role=button) smaller than 32px in either dimension
//  - visual height (how much scrolling one visual needs)
// and saves a screenshot of each .visual element.
//
//   node tests/mobile-audit.mjs --base http://localhost:4173/ [--only a,b] [--shots dir] [--json out.json]
import { chromium, devices } from "playwright";
import { mkdirSync, writeFileSync } from "node:fs";

const argv = process.argv.slice(2);
const args = {};
for (let i = 0; i < argv.length; i++) {
  if (!argv[i].startsWith("--")) continue;
  const next = argv[i + 1];
  args[argv[i].slice(2)] = next && !next.startsWith("--") ? next : true;
}
const base = String(args.base || "http://localhost:4173/").replace(/\/?$/, "/");
const only = typeof args.only === "string" ? args.only.split(",") : null;
const shots = typeof args.shots === "string" ? args.shots : null;
if (shots) mkdirSync(shots, { recursive: true });

const PHONES = [
  { tag: "360", ctx: { ...devices["Galaxy S9+"], viewport: { width: 360, height: 740 } } },
  { tag: "390", ctx: devices["iPhone 13"] },
];
const MIN_FONT = 11;
const MIN_TAP = 32;

const browser = await chromium.launch();
const report = {};

for (const phone of PHONES) {
  const ctx = await browser.newContext({ ...phone.ctx, colorScheme: "light" });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(base);
  await page.waitForSelector(".toc-step a", { state: "attached" });
  const ids = await page.$$eval(".toc-step a", (as) => as.map((a) => a.getAttribute("href").replace("#/", "")));
  for (const id of ids) {
    if (only && !only.includes(id)) continue;
    errors.length = 0;
    await page.evaluate((h) => { window.location.hash = h; }, `#/${id}`);
    await page.waitForTimeout(600);
    const r = await page.evaluate(({ MIN_FONT, MIN_TAP }) => {
      const vw = document.documentElement.clientWidth;
      const vis = document.querySelector(".visual");
      const out = { pageOverflow: document.documentElement.scrollWidth - vw, wide: [], smallText: {}, smallTaps: [], visualHeight: 0, hoverOnly: 0 };
      if (!vis) return out;
      out.visualHeight = Math.round(vis.getBoundingClientRect().height);
      for (const el of vis.querySelectorAll("*")) {
        const b = el.getBoundingClientRect();
        if (b.width > 0 && (b.right > vw + 1 || b.left < -1)) {
          const cs = getComputedStyle(el.parentElement || el);
          if (cs.overflowX !== "auto" && cs.overflowX !== "scroll")
            out.wide.push(`${el.tagName.toLowerCase()}.${(el.className?.baseVal ?? el.className) || ""} ${Math.round(b.left)}..${Math.round(b.right)}`);
        }
      }
      // rendered text size
      for (const t of vis.querySelectorAll("text, tspan")) {
        if (t.tagName === "tspan" && t.parentElement?.tagName === "text") continue;
        const svg = t.ownerSVGElement; if (!svg || !t.textContent.trim()) continue;
        const fs = parseFloat(getComputedStyle(t).fontSize);
        const m = t.getScreenCTM(); if (!m) continue;
        const px = fs * Math.hypot(m.a, m.b);
        if (px < MIN_FONT) { const k = px.toFixed(1); out.smallText[k] = (out.smallText[k] || 0) + 1; }
      }
      for (const el of vis.querySelectorAll("div, span, b, label, button, p")) {
        if (![...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
        const px = parseFloat(getComputedStyle(el).fontSize);
        if (px < MIN_FONT && el.getBoundingClientRect().width > 0) { const k = "html " + px.toFixed(1); out.smallText[k] = (out.smallText[k] || 0) + 1; }
      }
      for (const el of vis.querySelectorAll("button, input, [role=button], a, [tabindex]")) {
        const b = el.getBoundingClientRect();
        if (b.width === 0) continue;
        if (b.height < MIN_TAP || b.width < MIN_TAP) out.smallTaps.push(`${el.tagName.toLowerCase()} "${(el.textContent || el.getAttribute("aria-label") || el.type || "").trim().slice(0, 18)}" ${Math.round(b.width)}x${Math.round(b.height)}`);
      }
      // pointerenter-only interactivity on SVG marks (React doesn't expose listeners; approximate by cursor/role)
      out.hoverOnly = vis.querySelectorAll("svg [style*='cursor']").length;
      return out;
    }, { MIN_FONT, MIN_TAP });
    r.errors = [...errors];
    (report[id] ||= {})[phone.tag] = r;
    if (shots) {
      const vis = await page.$(".visual");
      if (vis) await vis.screenshot({ path: `${shots}/${phone.tag}-${id}.png` });
    }
    const st = Object.entries(r.smallText).map(([k, v]) => `${k}px×${v}`).join(" ");
    console.log(`${phone.tag} ${id.padEnd(15)} overflow=${r.pageOverflow} wide=${r.wide.length} h=${r.visualHeight} smallTaps=${r.smallTaps.length} smallText=[${st}]${r.errors.length ? " ERRORS " + r.errors.join("; ") : ""}`);
  }
  await ctx.close();
}
await browser.close();
if (typeof args.json === "string") writeFileSync(args.json, JSON.stringify(report, null, 2));

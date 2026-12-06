// Mobile/tablet audit. Emulates real touch devices and measures, per step
// (and optionally per toggle state inside the visual):
//  - horizontal overflow (page, or elements wider than the viewport)
//  - text rendered smaller than 11px on screen (SVG viewBox scaling shrinks text)
//  - tap targets (buttons, inputs, links, role=button, tabindex) under 32px
//  - the visual's height (how much scrolling one visual needs)
// and saves a screenshot of the .visual for each state.
//
//   node tests/mobile-audit.mjs --base http://localhost:4173/
//        [--only a,b] [--devices 360,390,landscape,tablet] [--states]
//        [--shots dir] [--json out.json]
//
// The landing page is audited as "home" (the whole page is measured).
// --states: also visits every state reachable from the visual's segmented
// toggles (each button of each .seg group, one group at a time).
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

const ALL_DEVICES = [
  { tag: "360", ctx: { ...devices["Galaxy S9+"], viewport: { width: 360, height: 740 } } },
  { tag: "390", ctx: devices["iPhone 13"] },
  { tag: "landscape", ctx: devices["iPhone 13 landscape"] },
  { tag: "tablet", ctx: devices["iPad Mini"] },
];
const wanted = typeof args.devices === "string" ? args.devices.split(",") : ["360", "390", "landscape", "tablet"];
const DEVICES = ALL_DEVICES.filter((d) => wanted.includes(d.tag));
const OPTS = { MIN_FONT: 11, MIN_TAP: 32 };

function measure(page) {
  return page.evaluate(({ MIN_FONT, MIN_TAP }) => {
    const vw = document.documentElement.clientWidth;
    const vis = document.querySelector(".visual") || document.querySelector(".landing");
    const out = { pageOverflow: document.documentElement.scrollWidth - vw, wide: [], smallText: {}, smallTaps: [], visualHeight: 0 };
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
    for (const t of vis.querySelectorAll("text")) {
      if (!t.ownerSVGElement || !t.textContent.trim()) continue;
      const fs = parseFloat(getComputedStyle(t).fontSize);
      const m = t.getScreenCTM();
      if (!m) continue;
      const px = fs * Math.hypot(m.a, m.b);
      if (px < MIN_FONT) {
        const k = `svg ${px.toFixed(1)}`;
        out.smallText[k] = out.smallText[k] || [];
        if (out.smallText[k].length < 4) out.smallText[k].push(t.textContent.trim().slice(0, 14));
      }
    }
    for (const el of vis.querySelectorAll("div, span, b, label, button, p, i, em, strong, code")) {
      if (![...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
      const px = parseFloat(getComputedStyle(el).fontSize);
      if (px < MIN_FONT && el.getBoundingClientRect().width > 0) {
        const k = `html ${px.toFixed(1)}`;
        out.smallText[k] = out.smallText[k] || [];
        if (out.smallText[k].length < 4) out.smallText[k].push(el.textContent.trim().slice(0, 14));
      }
    }
    for (const el of vis.querySelectorAll("button, input, [role=button], a, [tabindex]")) {
      const b = el.getBoundingClientRect();
      if (b.width === 0) continue;
      if (b.height < MIN_TAP || b.width < MIN_TAP)
        out.smallTaps.push(`${el.tagName.toLowerCase()} "${(el.textContent || el.getAttribute("aria-label") || el.type || "").trim().slice(0, 18)}" ${Math.round(b.width)}x${Math.round(b.height)}`);
    }
    return out;
  }, OPTS);
}

const browser = await chromium.launch();
const report = {};
let problems = 0;

for (const device of DEVICES) {
  const ctx = await browser.newContext({ ...device.ctx, colorScheme: "light" });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(base);
  // the bare URL is the landing page ("home"); its journey map lists every step
  await page.waitForSelector(".landing .lp-step a", { state: "attached" });
  const ids = ["home", ...await page.$$eval(".lp-step a", (as) => as.map((a) => a.getAttribute("href").replace("#/", "")))];
  for (const id of ids) {
    if (only && !only.includes(id)) continue;
    await page.evaluate((h) => { window.location.hash = h; }, id === "home" ? "#/" : `#/${id}`);
    await page.waitForTimeout(600);
    const states = [{ name: "default" }];
    if (args.states) {
      const groups = await page.$$eval(".visual .seg", (gs) => gs.map((g) => g.querySelectorAll("button").length));
      groups.forEach((n, gi) => { for (let bi = 0; bi < n; bi++) states.push({ name: `seg${gi}.${bi}`, gi, bi }); });
    }
    for (const st of states) {
      errors.length = 0;
      if (st.gi !== undefined) {
        try {
          const group = (await page.$$(".visual .seg"))[st.gi];
          const btn = group && (await group.$$("button"))[st.bi];
          if (!btn) continue;
          st.name = `${st.name}:${((await btn.textContent()) || "").trim().slice(0, 16)}`;
          await btn.click({ timeout: 1500 });
          await page.waitForTimeout(450);
        } catch { continue; }
      }
      const r = await measure(page);
      r.errors = [...errors];
      ((report[id] ||= {})[device.tag] ||= {})[st.name] = r;
      if (shots) {
        const vis = (await page.$(".visual")) || (await page.$(".landing"));
        const suffix = st.name === "default" ? "" : "-" + st.name.replace(/[^a-z0-9.]+/gi, "_");
        if (vis) await vis.screenshot({ path: `${shots}/${device.tag}-${id}${suffix}.png` });
      }
      const bad = r.pageOverflow > 0 || r.wide.length || r.smallTaps.length || Object.keys(r.smallText).length || r.errors.length;
      if (bad) problems++;
      const st2 = Object.entries(r.smallText).map(([k, v]) => `${k}px[${v.join("|")}]`).join(" ");
      const label = id + (st.name === "default" ? "" : ` [${st.name}]`);
      console.log(`${bad ? "!!" : "ok"} ${device.tag.padEnd(9)} ${label.padEnd(36)} overflow=${r.pageOverflow} wide=${r.wide.length} h=${r.visualHeight} taps=${r.smallTaps.length} small=${st2 || "-"}${r.errors.length ? " ERRORS " + r.errors.join("; ") : ""}`);
    }
  }
  await ctx.close();
}
await browser.close();
if (typeof args.json === "string") writeFileSync(args.json, JSON.stringify(report, null, 2));
console.log(`\n${problems} view(s) with problems`);

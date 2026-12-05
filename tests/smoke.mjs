// Smoke test: open every step (light + dark desktop, mobile), fail on any
// console error / page error / error-boundary message, optionally poke every
// control and save screenshots.
//
//   node tests/smoke.mjs --base http://localhost:4173/ [--only tokens,attention] [--shots dir] [--interact]
//
// Expects a server already running (npm run preview / npm run dev).
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";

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

const browser = await chromium.launch();
const failures = [];

async function run(viewport, theme, tag) {
  const ctx = await browser.newContext({ viewport, colorScheme: theme });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(base);
  await page.waitForSelector(".toc-step a");
  const ids = await page.$$eval(".toc-step a", (as) => as.map((a) => a.getAttribute("href").replace("#/", "")));
  for (const id of ids) {
    if (only && !only.includes(id)) continue;
    errors.length = 0;
    await page.evaluate((h) => { window.location.hash = h; }, `#/${id}`);
    await page.waitForTimeout(500);
    if (args.interact) {
      // click buttons and nudge sliders inside the visual once each
      const buttons = await page.$$(".visual button:not([disabled])");
      for (const b of buttons.slice(0, 14)) {
        try { await b.click({ timeout: 500 }); await page.waitForTimeout(60); } catch { /* covered or detached */ }
      }
      for (const r of await page.$$(".visual input[type=range]")) {
        try { await r.focus(); await page.keyboard.press("ArrowRight"); } catch { /* detached */ }
      }
      await page.waitForTimeout(400);
    }
    const boundary = await page.$$eval(".visual .caption", (els) =>
      els.map((e) => e.textContent).filter((t) => t.includes("hit an error")));
    const now = await page.evaluate(() => window.location.hash);
    if (now !== `#/${id}`) errors.push(`navigation changed while interacting: ${now}`);
    if (shots) await page.screenshot({ path: `${shots}/${tag}-${id}.png`, fullPage: true });
    const all = [...errors, ...boundary];
    if (all.length) failures.push({ id, tag, errors: all });
    console.log(`${all.length ? "FAIL" : "ok  "} ${tag} ${id}${all.length ? "\n      " + all.join("\n      ") : ""}`);
  }
  await ctx.close();
}

await run({ width: 1400, height: 900 }, "light", "desktop-light");
await run({ width: 1400, height: 900 }, "dark", "desktop-dark");
await run({ width: 390, height: 844 }, "light", "mobile");
await browser.close();
if (failures.length) {
  console.error(`\n${failures.length} failing step views`);
  process.exit(1);
}
console.log("\nall steps rendered cleanly");

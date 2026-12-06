import { chromium } from "playwright";
const out = "/tmp/claude-0/s/740691239420/scratchpad/intro/my";
const b = await chromium.launch();
const errs = [];
for (const [tag, vp, scheme] of [["d-light", { width: 1440, height: 900 }, "light"], ["d-dark", { width: 1440, height: 900 }, "dark"], ["phone", { width: 360, height: 780 }, "light"]]) {
  const ctx = await b.newContext({ viewport: vp, colorScheme: scheme, hasTouch: tag === "phone" });
  const p = await ctx.newPage();
  p.on("pageerror", (e) => errs.push(tag + " " + e.message));
  p.on("console", (m) => { if (m.type() === "error") errs.push(tag + " " + m.text()); });
  await p.goto("http://localhost:4197/#/intro"); await p.waitForTimeout(500);
  await p.screenshot({ path: `${out}/${tag}-0.png`, fullPage: tag === "phone" });
  // guess flow: pick wrong on first, right on second
  const v = p.locator(".visual");
  await v.getByRole("button", { name: "London" }).click();
  await p.screenshot({ path: `${out}/${tag}-1guess.png`, fullPage: tag === "phone" });
  await v.getByRole("button", { name: "Next prompt" }).click();
  await v.getByRole("button", { name: "phone", exact: true }).click();
  await v.locator(".visual >> text=x").count();
  await (await v.elementHandle()).screenshot({ path: `${out}/${tag}-2guess.png` });
  await v.getByRole("button", { name: "Next prompt" }).click();
  await v.getByRole("button", { name: "iPhone" }).click();
  await (await v.elementHandle()).screenshot({ path: `${out}/${tag}-3guess.png` });
  // write
  await v.getByRole("button", { name: "Write an answer" }).click();
  for (let i = 0; i < 6; i++) await v.getByRole("button", { name: "Next token" }).click();
  await (await v.elementHandle()).screenshot({ path: `${out}/${tag}-4write.png` });
  await v.getByRole("button", { name: "Sample" }).click();
  await v.getByRole("button", { name: "▶ Play" }).click();
  await p.waitForTimeout(13000);
  await (await v.elementHandle()).screenshot({ path: `${out}/${tag}-5sample.png` });
  console.log(tag, "answer:", await v.locator("[aria-live=polite]").first().getAttribute("aria-label"));
  // audit small text / taps in done state
  const small = await p.$$eval(".visual a, .visual button", (els) => els.filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && (r.width < 32 || r.height < 32); }).map((e) => e.textContent));
  console.log(tag, "small taps:", small);
  await v.getByRole("button", { name: "The trip" }).click();
  await v.getByRole("button", { name: /Layers/ }).click();
  await (await v.elementHandle()).screenshot({ path: `${out}/${tag}-6trip.png` });
  const small2 = await p.$$eval(".visual a, .visual button", (els) => els.filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && (r.width < 32 || r.height < 32); }).map((e) => e.textContent));
  const ov = await p.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  console.log(tag, "small taps trip:", small2, "overflow", ov);
  await ctx.close();
}
// enumerate all sample seeds to check every path terminates
console.log("errors", errs);
await b.close();

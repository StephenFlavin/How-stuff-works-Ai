# How-stuff-works-Ai

**Apple in space** — an interactive explainer for how large language models work,
following one ambiguous word (*apple*: fruit or computer?) all the way through.

🔗 **Live site:** https://stephenflavin.github.io/How-stuff-works-Ai/

## What's inside

Twenty-three interactive steps in eight chapters:

| Chapter | Steps |
|---|---|
| 1 · Start here | what a language model does (guess the next word, the answer loop, the road ahead) |
| 2 · Text into numbers | tokens · embeddings |
| 3 · Inside the model | what a neural network does · attention · position (RoPE) · the transformer block · context bends meaning |
| 4 · Writing an answer | one token at a time · sampling (temperature, top-p) · context window & KV cache |
| 5 · How it learns | loss & gradient descent · backpropagation · scaling laws |
| 6 · Becoming an assistant | SFT & preferences (RLHF/DPO) · reinforcement learning (GRPO, reward models) · LoRA · tools & MCP · retrieval (RAG, chunking, embedding models, vector databases) |
| 7 · In practice | quantisation · cost (prefill vs decode, output pricing, cached tokens) · evaluation (benchmarks, contamination, LLM judges) |
| 8 · Recap | the whole pipeline |

Every step pairs a short explanation with an interactive visual (sliders,
toggles, step-throughs, live training) built on real computed numbers; figures
that are approximate or illustrative say so on the page. Dotted-underlined
terms open a glossary definition.

- **Landing page** (`#/`): the "apple in space" teaser (a slowly turning word
  space where related words clump together, and questions pull *apple* toward
  the company or the fruit), and a map of every chapter showing which steps you've read, with a button to continue
  where you left off.
- **Navigation:** every step has a deep link (`#/attention`); the ← → keys move
  between steps (← on the first step returns home); the sidebar marks steps
  you've visited.
- **Phones and tablets:** on narrow screens the visual comes first and stays in
  view while you read, a bottom bar handles back / next, and visuals are laid
  out for the real screen width with touch-sized controls (tap replaces hover).
- **Light and dark** themes, and reduced-motion settings are respected.

## Project layout

```
src/
  App.jsx              shell: sidebar, drawer and bottom bar, routing, pager, theme
  Landing.jsx          the landing page at #/ (hero demo + chapter map)
  content.js           table of contents (chapters → steps)
  chapters/<chapter>/  one module per step (<id>.jsx: exports meta, Body, Visual),
                       with larger visuals split into helper files beside it
                       (e.g. retrieval-chunk.jsx, scaling-law.js)
  ui/                  shared controls (Button, Slider, Segmented, Meter, Callout,
                       Legend, useTip) plus Term and glossary.js
  lib/                 maths helpers (math.js) and hooks (hooks.js: animation,
                       measured width, narrow/coarse-pointer media queries)
  theme.css / theme.js design tokens (validated light + dark palettes)
tests/
  smoke.mjs            opens every step (desktop light/dark + phone), pokes the
                       controls, fails on any console or render error
  mobile-audit.mjs     emulates phones and a tablet; flags horizontal overflow,
                       text under 11px and tap targets under 32px
```

Chapter folders: `text`, `transformer`, `generation`, `learning`, `assistant`,
`practice`, `recap`.

## Adding or changing a step

1. Create `src/chapters/<chapter>/<id>.jsx` exporting
   `meta = { title, lede, layout: "split" | "wide" }`, `Body` and `Visual`,
   then register it in `src/content.js`.
2. **Colours** only through `C` from `src/theme.js` (CSS variables, so dark mode
   keeps working). Keep text in the ink colours; series colours mark data.
3. **Terms:** wrap jargon in `<Term k="…">` with a definition in
   `src/ui/glossary.js`, or `<Term def="…">` for a one-off.
4. **Mobile:** lay SVGs out at the measured width (`useElementWidth`) rather
   than scaling a fixed `viewBox` down, which shrinks the text; use `useNarrow`
   for phone layouts; give every hover a tap equivalent; use
   `touch-action: pan-y` on drag areas so the page still scrolls.
5. **Motion:** animate with `useAnimationFrame` and jump to the end state when
   `useReducedMotion()` is true.
6. Run lint, the smoke test and the mobile audit (below) for the step.

## Develop locally

Requires Node 22.12+. The tests use Playwright's Chromium
(`npx playwright install chromium` once).

```bash
npm install
npm run dev      # dev server
npm run lint     # ESLint
npm run build    # production build into dist/
npm run preview  # serve the build on :4173

# with a server running:
npm run smoke -- --base http://localhost:4173/                 # every step, controls poked
npm run smoke -- --base http://localhost:4173/ --only cost,evals --shots shots/
node tests/mobile-audit.mjs --base http://localhost:4173/ --states   # every step and tab
node tests/mobile-audit.mjs --base http://localhost:4173/ --only lora --devices 360,tablet --shots shots/
```

Both scripts also check the landing page, under the id `home`.
The audit's devices are `360`, `390`, `landscape` and `tablet`; `--states` also
clicks through each toggle inside the visual; `--json out.json` saves the
measurements. It ends with "N view(s) with problems", which should be 0.

## Deployment

Pushes to `main` run lint, build and the smoke test, then publish `dist/` to
GitHub Pages via the [`Deploy to GitHub Pages`](.github/workflows/deploy.yml)
workflow. Pull requests run the same checks without deploying. The mobile audit
is not part of CI; run it locally when changing a visual.

**One-time setup:** in the repository **Settings → Pages**, set **Source** to
**GitHub Actions**.

> The Vite `base` is `"./"` (relative) in [`vite.config.js`](vite.config.js), so
> assets resolve under the case-sensitive project-pages path.

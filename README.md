# How-stuff-works-Ai

**Apple in space** — an interactive explainer for how large language models work,
following one ambiguous word (*apple*: fruit or computer?) all the way through.

🔗 **Live site:** https://stephenflavin.github.io/How-stuff-works-Ai/

## What's inside

Twenty-two interactive steps in seven chapters:

| Chapter | Steps |
|---|---|
| 1 · Text into numbers | tokens · embeddings |
| 2 · Inside the model | what a neural network does · attention · position (RoPE) · the transformer block · context bends meaning |
| 3 · Writing an answer | one token at a time · sampling (temperature, top-p) · context window & KV cache |
| 4 · How it learns | loss & gradient descent · backpropagation · scaling laws |
| 5 · Becoming an assistant | SFT & preferences (RLHF/DPO) · reinforcement learning (GRPO, reward models) · LoRA · tools & MCP · retrieval & vector databases |
| 6 · In practice | quantisation · cost, prefill vs decode & prompt caching · evaluation |
| 7 · Recap | the whole pipeline |

Every step has a deep link (`#/attention`), and the ← → keys move between steps.
There's a light/dark toggle, and the site respects reduced-motion settings.

## Project layout

```
src/
  App.jsx            shell: sidebar contents, routing, pager, theme
  content.js         table of contents (chapters → steps)
  chapters/<ch>/*.jsx one file per step: exports meta, Body, Visual
  ui/                shared controls (Term + glossary, Slider, Segmented, Meter, …)
  lib/               maths helpers and animation hooks
  theme.css/.js      design tokens (validated light + dark palettes)
tests/smoke.mjs      Playwright: opens every step, pokes the controls, fails on errors
```

To add a step: create `src/chapters/<chapter>/<id>.jsx` exporting
`meta = { title, lede, layout }`, `Body` and `Visual`, then register it in
`src/content.js`. Use colours only through `C` from `src/theme.js` so dark
mode keeps working.

## Develop locally

Requires Node 22.12+.

```bash
npm install
npm run dev      # dev server
npm run lint     # ESLint
npm run build    # production build into dist/
npm run preview  # serve the build on :4173
npm run smoke -- --base http://localhost:4173/   # smoke-test every step (needs a server running)
```

## Deployment

Pushes to `main` run lint, build and the smoke test, then publish `dist/` to
GitHub Pages via the [`Deploy to GitHub Pages`](.github/workflows/deploy.yml)
workflow. Pull requests run the same checks without deploying.

**One-time setup:** in the repository **Settings → Pages**, set **Source** to
**GitHub Actions**.

> The Vite `base` is `"./"` (relative) in [`vite.config.js`](vite.config.js), so
> assets resolve under the case-sensitive project-pages path.

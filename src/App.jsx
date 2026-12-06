import { Component, useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { CHAPTERS, STEPS } from "./content.js";
import Landing from "./Landing.jsx";

// ---------------------------------------------------------------------------
// Routing: #/<step-id>. Empty or unknown hash -> the landing page.
// ---------------------------------------------------------------------------
const subscribeHash = (cb) => { window.addEventListener("hashchange", cb); return () => window.removeEventListener("hashchange", cb); };
const readHash = () => window.location.hash.replace(/^#\/?/, "");
function useStep() {
  const id = useSyncExternalStore(subscribeHash, readHash, () => "");
  return STEPS.find((s) => s.id === id) || null;
}
const href = (step) => `#/${step.id}`;

// ---------------------------------------------------------------------------
// Persisted preferences: theme + visited steps
// ---------------------------------------------------------------------------
function useTheme() {
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem("hsw-theme");
    if (saved) return saved;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("hsw-theme", theme);
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))];
}

function useVisited(current) {
  const [visited, setVisited] = useState(() => {
    try { return new Set(JSON.parse(localStorage.getItem("hsw-visited") || "[]")); } catch { return new Set(); }
  });
  if (current && !visited.has(current)) {
    const next = new Set(visited); next.add(current);
    setVisited(next);
    localStorage.setItem("hsw-visited", JSON.stringify([...next]));
  }
  return visited;
}

// One broken visual shouldn't take down the whole page.
class VisualBoundary extends Component {
  constructor(props) { super(props); this.state = { error: null }; }
  static getDerivedStateFromError(error) { return { error }; }
  componentDidCatch(error) { console.error(error); }
  render() {
    if (this.state.error) return <div className="caption">This visual hit an error: {String(this.state.error.message || this.state.error)}</div>;
    return this.props.children;
  }
}

// A sticky visual taller than the window would hide its lower part until the
// text ends. Pin it so its BOTTOM aligns with the window bottom instead
// (negative top), so every part of it is reachable while scrolling.
function useSmartSticky(key) {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const top = Math.min(24, window.innerHeight - el.offsetHeight - 24);
      el.style.top = `${top}px`;
    };
    const ro = new ResizeObserver(update);
    ro.observe(el);
    window.addEventListener("resize", update);
    update();
    return () => { ro.disconnect(); window.removeEventListener("resize", update); };
  }, [key]); // the visual remounts on every step
  return ref;
}

function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable || el.getAttribute?.("role") === "slider";
}

function Toc({ step, visited, onNavigate }) {
  return (
    <ol className="toc">
      {CHAPTERS.map((ch, ci) => (
        <li key={ch.id} className={`toc-chapter ${step.chapter.id === ch.id ? "is-current" : ""}`}>
          <div className="toc-chapter-label"><span className="num">{String(ci + 1).padStart(2, "0")}</span>{ch.title}</div>
          <ol className="toc-steps">
            {ch.steps.map((s) => {
              const active = s.id === step.id;
              return (
                <li key={s.id} className="toc-step">
                  <a href={`#/${s.id}`} onClick={onNavigate} aria-current={active ? "page" : undefined}
                    className={`${active ? "is-active" : ""} ${visited.has(s.id) ? "is-visited" : ""}`}>
                    {s.mod.meta.title}
                  </a>
                </li>
              );
            })}
          </ol>
        </li>
      ))}
    </ol>
  );
}

export default function App() {
  const step = useStep();
  const [theme, toggleTheme] = useTheme();
  const visited = useVisited(step?.id);
  if (!step) return <Home visited={visited} theme={theme} toggleTheme={toggleTheme} />;
  return <StepPage step={step} visited={visited} theme={theme} toggleTheme={toggleTheme} />;
}

function Home({ visited, theme, toggleTheme }) {
  useEffect(() => {
    document.title = "How large language models work · Apple in space";
    window.scrollTo({ top: 0 });
  }, []);
  useEffect(() => {
    const onKey = (e) => {
      if (e.altKey || e.ctrlKey || e.metaKey || isTypingTarget(e.target)) return;
      if (e.key === "ArrowRight") window.location.hash = href(STEPS[0]);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return <Landing visited={visited} theme={theme} toggleTheme={toggleTheme} />;
}

function StepPage({ step, visited, theme, toggleTheme }) {
  const [drawer, setDrawer] = useState(false);
  const prev = STEPS[step.index - 1];
  const next = STEPS[step.index + 1];
  const { meta, Body, Visual } = step.mod;

  const go = useCallback((s) => { if (s) window.location.hash = href(s); }, []);

  useEffect(() => {
    document.title = `${meta.title} · How LLMs work`;
    window.scrollTo({ top: 0 });
  }, [step.id, meta.title]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.altKey || e.ctrlKey || e.metaKey || isTypingTarget(e.target)) return;
      if (e.key === "ArrowRight") go(STEPS[step.index + 1]);
      if (e.key === "ArrowLeft") { if (step.index === 0) window.location.hash = "#/"; else go(STEPS[step.index - 1]); }
      if (e.key === "Escape") setDrawer(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [go, step.index]);

  const stepInChapter = step.chapter.steps.findIndex((s) => s.id === step.id);
  const visualRef = useSmartSticky(step.id);

  return (
    <div className="shell">
      <div className={`drawer-backdrop ${drawer ? "is-open" : ""}`} onClick={() => setDrawer(false)} />
      <nav className={`sidebar ${drawer ? "is-open" : ""}`} aria-label="Contents">
        <a className="brand" href="#/" onClick={() => setDrawer(false)} aria-label="Apple in space: home">
          <span className="brand-title">Apple in space<span className="dot">.</span></span>
          <span className="brand-sub">how large language models work</span>
        </a>
        <div className="progress-track" aria-hidden="true">
          <div className="progress-fill" style={{ width: `${((step.index + 1) / STEPS.length) * 100}%` }} />
        </div>
        <Toc step={step} visited={visited} onNavigate={() => setDrawer(false)} />
        <div className="sidebar-foot">
          <span>{step.index + 1} / {STEPS.length}</span>
          <button className="icon-btn" onClick={toggleTheme} aria-label="Toggle dark mode">
            {theme === "dark" ? "☀ Light" : "☾ Dark"}
          </button>
        </div>
      </nav>

      <div>
        <header className="topbar">
          <button className="icon-btn" onClick={() => setDrawer(true)} aria-label="Open contents">☰</button>
          <div className="where">
            <div className="ch">{String(step.chapterIndex + 1).padStart(2, "0")} · {step.chapter.title}</div>
            <div className="st">{meta.title}</div>
          </div>
          <span className="caption">{step.index + 1}/{STEPS.length}</span>
        </header>

        <main className="main" key={step.id}>
          <div className="step-head">
            <div className="kicker">
              {String(step.chapterIndex + 1).padStart(2, "0")} {step.chapter.title}
              {step.chapter.steps.length > 1 && ` · ${stepInChapter + 1} of ${step.chapter.steps.length}`}
            </div>
            <h1 className="step-title">{meta.title}</h1>
            {meta.lede && <p className="step-lede">{meta.lede}</p>}
          </div>

          <div className={`step-grid ${meta.layout === "wide" ? "is-wide" : ""}`}>
            <div className="step-body"><Body /></div>
            <section className="visual" ref={visualRef} aria-label="Interactive visual">
              <VisualBoundary><Visual /></VisualBoundary>
            </section>
          </div>

          <nav className="pager" aria-label="Step navigation">
            {prev ? <a href={href(prev)}><span className="dir">← Previous</span><span className="name">{prev.mod.meta.title}</span></a>
              : <a href="#/"><span className="dir">← Home</span><span className="name">Overview</span></a>}
            {next && <a className="next" href={href(next)}><span className="dir">Next →</span><span className="name">{next.mod.meta.title}</span></a>}
          </nav>
          <div className="kbd-hint">← → keys to move between steps</div>
        </main>

        {/* phones: thumb-reachable step navigation */}
        <nav className="bottombar" aria-label="Step navigation (compact)">
          <a className="bb-btn" href={prev ? href(prev) : "#/"} aria-label={prev ? `Previous: ${prev.mod.meta.title}` : "Home"}>‹</a>
          <button className="bb-mid" onClick={() => setDrawer(true)} aria-label="Open contents">
            <span className="bb-dots" aria-hidden="true">
              {STEPS.map((s) => (
                <i key={s.id} className={s.id === step.id ? "on" : s.chapter.id === step.chapter.id ? "ch" : ""} />
              ))}
            </span>
            <span className="bb-next">{next ? <>Next: {next.mod.meta.title}</> : "The end · contents"}</span>
          </button>
          <a className={`bb-btn primary ${next ? "" : "is-disabled"}`} href={next ? href(next) : undefined} aria-label={next ? `Next: ${next.mod.meta.title}` : "No next step"}>›</a>
        </nav>
      </div>
    </div>
  );
}

import { useState } from "react";
import { GLOSSARY } from "./glossary.js";

/**
 * Hover/tap definition card. <Term k="softmax">softmax</Term>, or with an inline
 * definition for one-off terms: <Term def="...">thing</Term>.
 */
export function Term({ k, def, children }) {
  const [open, setOpen] = useState(false);
  const key = k || (typeof children === "string" ? children : "");
  const text = def || GLOSSARY[key];
  if (!text) return <span>{children}</span>;
  return (
    <span style={{ position: "relative", display: "inline" }}
      onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <span className="term" role="button" tabIndex={0} aria-expanded={open}
        onClick={(e) => { e.stopPropagation(); setOpen((o) => !o); }}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setOpen((o) => !o); } }}>
        {children}
      </span>
      {open && (
        <span className="term-pop" role="tooltip">
          <span className="t">{key}</span>{text}
        </span>
      )}
    </span>
  );
}

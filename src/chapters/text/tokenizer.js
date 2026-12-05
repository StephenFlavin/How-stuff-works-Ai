// A tiny, illustrative tokeniser. Real tokenisers learn tens of thousands of
// merges (BPE) from data; this one uses a hand-written vocabulary and greedy
// longest-match splitting, with byte fallback so ANY input can be encoded.
// Ids below 256 are raw UTF-8 bytes (so plain ASCII letters are byte tokens),
// everything else gets a stable, plausible-looking id.

export const SPACE = "␣";

// Whole words, each in two forms: at the start of text ("apple") and after a
// space ("␣apple"). They are different tokens with different ids.
const WORDS = `the a an and or of to in on at is are was it I you we my your this that for with as be have not
new how what why hello world eat ate love like red green sweet ripe apple Apple fruit pie tree orchard
computer laptop chip phone model models language word words text token tokens space today time day good
great fun run runs cat dog sat mat sliced peeled tasted about can will just one two three The It My He She
they their there here when where who all some more most very so but if then than tea coffee
keyboard processor software pear banana juice river Tuesday music shares crisp juicy released update`.split(/\s+/);

// Word pieces that only occur glued to something earlier (no leading space).
const PIECES = `s es ed ing er est ly isation ization ation tion ment ness able ably believ berry raw ism arian
establish dis ish ful less ity ous ive al ic ics ise ize ure ent ence ance`.split(/\s+/);

// Word-start pieces (with a leading space and without).
const STARTS = `un re pre anti dis straw Straw caf token antidis inter trans super`.split(/\s+/);

function fnv(s) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return h >>> 0;
}

const VOCAB = new Map();
const add = (piece, lo, span) => { if (!VOCAB.has(piece)) VOCAB.set(piece, lo + (fnv(piece) % span)); };
WORDS.forEach((w) => { add(SPACE + w, 300, 9000); add(w, 9400, 12000); });
STARTS.forEach((w) => { add(SPACE + w, 9400, 20000); add(w, 22000, 20000); });
PIECES.forEach((p) => add(p, 9400, 30000));
const MAX_LEN = Math.max(...[...VOCAB.keys()].map((k) => k.length));

const enc = new TextEncoder();
export const utf8 = (s) => [...enc.encode(s)];
export const hex = (b) => b.toString(16).toUpperCase().padStart(2, "0");
const show = (s) => s.replaceAll(" ", SPACE);

/** Byte value -> token id. In this toy, ids 0-255 are the raw bytes. */
const isPrintableAscii = (b) => b > 0x20 && b < 0x7f;

/**
 * Split text into tokens. Each token: { piece, id, bytes, kind } where kind is
 * "vocab" (a learned piece), "char" (a single ASCII byte that's also a printable
 * character) or "byte" (raw UTF-8 byte fallback, part of a multi-byte character;
 * `group` ties together the bytes of one character, `char` is that character).
 */
export function tokenize(text) {
  const s = show(text);
  const out = [];
  let i = 0, group = 0;
  while (i < s.length) {
    let match = null;
    for (let L = Math.min(MAX_LEN, s.length - i); L >= 2; L--) {
      const cand = s.slice(i, i + L);
      if (VOCAB.has(cand)) { match = cand; break; }
    }
    if (match) {
      out.push({ piece: match, id: VOCAB.get(match), bytes: utf8(match.replaceAll(SPACE, " ")), kind: "vocab" });
      i += match.length;
      continue;
    }
    const cp = s.codePointAt(i);
    const ch = String.fromCodePoint(cp);
    const real = ch === SPACE ? " " : ch;
    const bytes = utf8(real);
    if (bytes.length === 1) {
      const b = bytes[0];
      out.push({ piece: b === 0x20 ? SPACE : isPrintableAscii(b) ? real : `<${hex(b)}>`, id: b, bytes, kind: isPrintableAscii(b) || b === 0x20 ? "char" : "byte", char: real });
    } else {
      group++;
      bytes.forEach((b, k) => out.push({ piece: `<${hex(b)}>`, id: b, bytes: [b], kind: "byte", group, char: real, k, n: bytes.length }));
    }
    i += ch.length;
  }
  return out;
}

/** The id of a single vocabulary piece (e.g. "␣apple"), or null. */
export const vocabId = (piece) => VOCAB.get(piece) ?? null;

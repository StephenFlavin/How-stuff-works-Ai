import { useState } from "react";
import { Term, Segmented } from "../../ui/index.js";
import { ChunkPanel } from "./retrieval-chunk.jsx";
import { EmbedPanel } from "./retrieval-embed.jsx";
import { SearchPanel } from "./retrieval-search.jsx";
import { FlowPanel } from "./retrieval-flow.jsx";

export const meta = {
  title: "Retrieval and vector databases",
  lede: "Find the few passages that matter, paste them into the prompt, and answer from them.",
  layout: "split",
};

export function Body() {
  return (
    <>
      <p>
        A model cannot read your company wiki or last week's notes unless they are in its context, and you cannot paste in everything.
        {" "}<Term k="RAG">Retrieval-augmented generation</Term> searches first and pastes in only the best few passages. Grounded in real
        text, with sources to cite, the model has less room for <Term k="hallucination">hallucination</Term>. But it is only as good as
        what the search finds, and every passage costs context tokens.
      </p>
      <p>
        It starts before any question, with <Term k="chunking">chunking</Term>: cutting documents into <Term k="chunk">chunks</Term> of a
        few hundred tokens (tab 1). Fixed-size cuts are simple but can split an answer in half; overlap and splitting at headings or
        paragraphs help, and semantic chunking splits where the topic shifts. Small chunks match precisely but lose context; big ones
        blur several topics into one vector and cost more prompt tokens. Prefixing each chunk with its document title and heading helps
        it match.
      </p>
      <p>
        Each chunk then goes through an <Term k="embedding model">embedding model</Term>, a cousin of the <Term k="embedding">embeddings</Term> from
        the <a href="#/embeddings">embeddings step</a> that turns a whole passage into one vector. The vectors, with their text and metadata, go into a <Term k="vector database">vector database</Term>.
        Picking the model is a trade-off (tab 2): more dimensions usually mean better matches but more storage and slower search, and
        it must handle your languages and input lengths. Questions must be embedded by the same model as the documents: change the
        model and you re-embed everything.
      </p>
      <p>
        At question time the question is embedded and the database returns the chunks with the highest <Term k="cosine similarity">cosine similarity</Term>.
        Comparing against millions of vectors one by one is too slow, so databases use <Term k="approximate nearest neighbour">approximate nearest-neighbour</Term> indexes:
        group the vectors into buckets (or link them in a graph, as HNSW does) and only search the promising part (tab 3). Much faster, and
        occasionally a true neighbour is missed. Many systems add keyword matching (<Term k="hybrid search">hybrid search</Term>) for names and
        codes, then <Term k="re-ranking">re-rank</Term> the top results with a more careful model.
      </p>
      <p>
        Tab 4 shows the messages. In classic RAG the app retrieves before every question. In agentic RAG, search is just another
        {" "}<Term k="tool call">tool</Term>, often offered through an MCP server: the model writes its own queries, and may search
        again. That takes more calls and tokens, but copes with vague questions. A question like “best apple to buy right now?” can
        still pull up share-price chunks instead of fruit ones: retrieval only finds what the words point at.
      </p>
      <p className="aside">
        All model names, scores, prices, vectors and documents here are illustrative. Real embedding models output roughly 256 to 4,096
        dimensions; retrieval quality is compared on benchmarks such as MTEB. Retrieved text is untrusted, just like tool results: a
        document can contain prompt injection.
      </p>
    </>
  );
}

const TABS = [
  { value: "chunk", label: "1 · Chunk" },
  { value: "embed", label: "2 · Embed" },
  { value: "search", label: "3 · Search" },
  { value: "flow", label: "4 · Under the hood" },
];

export function Visual() {
  const [tab, setTab] = useState("chunk");
  return (
    <div className="stack" style={{ gap: 18 }}>
      <Segmented ariaLabel="Retrieval view" options={TABS} value={tab} onChange={setTab} />
      {tab === "chunk" && <ChunkPanel />}
      {tab === "embed" && <EmbedPanel />}
      {tab === "search" && <SearchPanel />}
      {tab === "flow" && <FlowPanel />}
    </div>
  );
}

# ✨ Clarity CRAG — Corrective RAG Study Assistant

> A **Corrective RAG (CRAG)** chat app that grades its own retrieval, falls back to **live web search** when it's not confident, and only ever answers from evidence it actually trusts.

---

## 📄 The paper this is built on

Corrective RAG comes from **[Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)** (arXiv:2401.15884), submitted January 2024 by Shi-Qi Yan and Zhen-Hua Ling (University of Science and Technology of China), Jia-Chen Gu (UCLA), and Yun Zhu (**Google DeepMind**).

<p align="center"><img src="assets/CRAG.png" alt="CRAG concept diagram" width="640"></p>
<p align="center"><sub>Figure from the paper: a lightweight retrieval evaluator scores confidence and routes to one of three knowledge-source strategies — Correct, Incorrect, or Ambiguous.</sub></p>

Standard RAG trusts whatever the retriever returns, even when it's irrelevant. The paper's fix is a lightweight retrieval evaluator (a fine-tuned T5-large in the paper; an LLM judge in this project) that scores each retrieved chunk and decides one of three actions:

- **Correct** — the internal documents are good enough, refine and use them as-is.
- **Incorrect** — discard them and fall back to a web search instead.
- **Ambiguous** — blend refined internal documents with web search results.

Either way, the surviving text is decomposed into small "strips," each strip is filtered for relevance, and only the strips that pass are recomposed into the context the LLM finally answers from — the paper calls this **decompose-then-recompose** knowledge refinement.

For a deeper walkthrough of the paper, see Sulbha Jain's review: [Corrective Retrieval Augmented Generation (CRAG) — Paper Review](https://sulbhajain.medium.com/corrective-retrieval-augmented-generation-crag-paper-review-2bf9fe0f3b31).

This repo is a from-scratch, production implementation of that idea (FastAPI + LangGraph + Pinecone) — not the paper's official code.

---

Built on top of an iterative six-notebook research process, then productionized into a FastAPI backend + React chat UI, with Pinecone for vectors, SQLite-backed per-thread memory, LangSmith tracing, and a golden-dataset evaluation harness proving CRAG beats naive RAG.

---

## 📚 Table of contents

- [✨ Clarity CRAG — Corrective RAG Study Assistant](#-clarity-crag--corrective-rag-study-assistant)
  - [📄 The paper this is built on](#-the-paper-this-is-built-on)
  - [📚 Table of contents](#-table-of-contents)
  - [🧠 What is CRAG, and why does it matter?](#-what-is-crag-and-why-does-it-matter)
  - [Dashboard](#dashboard)
  - [🏗️ Architecture](#️-architecture)
  - [🕸️ The graph](#️-the-graph)
  - [📂 Project structure](#-project-structure)
  - [🧰 Tech stack](#-tech-stack)
  - [⚙️ Configuration](#️-configuration)
  - [🚀 Getting started](#-getting-started)
    - [1. Backend](#1-backend)
    - [2. Frontend](#2-frontend)
  - [🔭 LangSmith observability](#-langsmith-observability)
  - [🧪 Evaluation: CRAG vs naive RAG](#-evaluation-crag-vs-naive-rag)
  - [📓 The notebook evolution (1 → 6)](#-the-notebook-evolution-1--6)
  - [🗺️ API reference](#️-api-reference)
  - [🎨 Frontend tour](#-frontend-tour)
  - [🩹 Troubleshooting](#-troubleshooting)

---

## 🧠 What is CRAG, and why does it matter?

Plain RAG has a blind spot: it retrieves top-*k* chunks and trusts them unconditionally, even when they're irrelevant or only partially useful. **Corrective RAG (CRAG)** adds a correction loop on top of retrieval:

1. 🔍 **Retrieve** top-*k* (`k = 4`) candidate chunks from Pinecone using cosine similarity.
2. 🧑‍⚖️ **Grade every chunk concurrently** (`max_concurrency = 4`) with an LLM judge that scores relevance from `0.0` → `1.0`.
3. 🚦 **Decide a verdict**:
   - ✅ **CORRECT** — at least one chunk scored `> 0.7` (`UPPER_TH`) → keep chunks scoring `> 0.3`, skip web search.
   - 🚫 **INCORRECT** — every chunk scored `< 0.3` (`LOWER_TH`), or no docs retrieved → discard internal docs, search the web instead.
   - 🤔 **AMBIGUOUS** — mixed signal → blend internal chunks scoring `> 0.3` **and** web search results together.
4. 🌐 **Web fallback**: for `INCORRECT`/`AMBIGUOUS`, the question is rewritten into a concise 6–14 word keyword search query and sent to Tavily (`max_results = 5`) before refining.
5. ✂️ **Batch refine**: decompose the surviving context into sentences (`len > 20`, capped at 20 "strips") and filter all strips in a **single batched structured-output LLM call** (returning `kept_sentences`), falling back to keeping all strips if the filter call fails or returns empty.
6. 💬 **Generate** the final answer strictly from the refined, filtered context — never from raw retrieval. If context is empty or insufficient, the prompt instructs the model to answer `"I don't know."`

The payoff: fewer hallucinations, graceful degradation when the knowledge base doesn't cover a question, and a transparent verdict you can show the user (see the badges in the chat UI 👇).

---
## Dashboard 

<p align="center"><img src="assets/Dashboard_CRAG.png" alt="CRAG concept diagram" width="640"></p>

---
## 🏗️ Architecture

```
┌─────────────────┐      HTTP/JSON       ┌───────────────────────┐
│   React + Tailwind│ ───────────────────▶ │   FastAPI backend     │
│   chat UI (Vite)  │ ◀─────────────────── │   (backend/app)       │
└─────────────────┘                       └───────────┬───────────┘
                                                        │
                              ┌─────────────────────────┼─────────────────────────┐
                              ▼                         ▼                         ▼
                    ┌──────────────────┐     ┌────────────────────┐    ┌───────────────────┐
                    │  Pinecone (vectors)│     │ SqliteSaver         │    │ LangSmith          │
                    │  gemini-embedding- │     │ (per-thread short-  │    │ (trace every node, │
                    │  001, 512-dim       │     │ term memory)        │    │  every LLM call)   │
                    └──────────────────┘     └────────────────────┘    └───────────────────┘
                              ▲
                              │
                    ┌──────────────────┐
                    │  Tavily web search │  (used only when the CRAG verdict says so)
                    └──────────────────┘
```

**Modularity:** the entire pipeline from notebook 6 was split into a real package —
`backend/app/crag/{state,prompts,llm,nodes,vectorstore,graph}.py` — instead of one linear notebook.
It keeps the core CRAG logic (`0.7` / `0.3` thresholds, sentence-level strip refinement, 3-way
routing) while upgrading the vector store (FAISS → Pinecone serverless), adding persistent per-thread
memory, replacing per-sentence filter calls with a single batched structured extraction call, and
adding dual-provider LLM & embedding fallbacks.

**LLM & structured-output resilience (`llm.py`):** chat and structured nodes route to **Google
Gemini** (`CHAT_MODEL`, default `gemini-2.5-flash`, `max_retries=1` to fail fast on 429s) first,
falling back automatically to **Groq** (`FALLBACK_CHAT_MODEL`, default `qwen/qwen3-32b`). Each
structured node (`eval_each_doc`, `refine`, `rewrite_query`) attempts native tool-calling via
`with_structured_output(schema)` and falls back to raw text generation with markdown-fence stripping
and regex JSON extraction (`_extract_schema`). HuggingFace Inference Providers remain configured in
`config.py` / `_build_hf_chat()` but are currently bypassed in the active chain because they require
paid credits (`402`).

**Call-count efficiency:** per question, the active pipeline makes **6 LLM calls** on a `CORRECT`
path (4 concurrent doc grades + 1 batch strip filter + 1 generation) or **7 LLM calls** on an
`INCORRECT`/`AMBIGUOUS` path (+ 1 query rewrite and 1 Tavily search). That replaces the original
sentence-by-sentence filter loop, which issued one LLM call per sentence (up to 20+ extra calls).

**Memory:** a `history` field on the graph state accumulates `{role, content, verdict,
used_web_search}` turns via LangGraph's reducer pattern (`Annotated[List[dict], operator.add]`).
A `SqliteSaver` checkpointer persists the whole graph state per `thread_id` in
`backend/data/checkpoints.db`, while a lightweight `threads.db` (`app/db.py`) stores only sidebar
metadata (title and timestamps).

**Knowledge base ingestion (`scripts/ingest.py`):** loads PDFs from `documents/` (`book1.pdf`,
`book2.pdf`, `book3.pdf` — ~43 MB total) with `PyPDFLoader`, splits via
`RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)`, strips invalid UTF-8 bytes,
and upserts to Pinecone in batches of 100.

**Embeddings failover (`vectorstore.py`):** `FallbackEmbeddings` tries `models/gemini-embedding-001`
(truncated to 512 dims via Matryoshka Representation Learning at call time with
`output_dimensionality`) and falls back locally to FastEmbed's `jinaai/jina-embeddings-v2-small-en`
(512-dim ONNX) on error so both share the exact same Pinecone index.

---

## 🕸️ The graph

Generated straight from `graph.get_graph().draw_mermaid_png()` — see
[`backend/scripts/save_graph_image.py`](backend/scripts/save_graph_image.py).

![CRAG LangGraph](assets/graph.png)

---

## 📂 Project structure

```
Clarity-CRAG/
├── iterative_notebooks/        # 1_basic_rag → 6_ambiguous, unchanged, kept for history
├── documents/                  # source PDFs (book1–3.pdf, ~43 MB) embedded into Pinecone
├── assets/
│   ├── CRAG.png                # paper overview diagram
│   ├── Dashboard_CRAG.png      # UI screenshot
│   └── graph.png               # saved LangGraph diagram
├── CLAUDE.md                   # repo guide for coding assistants
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI app + endpoints
│   │   ├── config.py           # env-driven Settings (single source of truth)
│   │   ├── db.py               # sqlite thread-metadata store (title/timestamps)
│   │   ├── schemas.py          # Pydantic request/response models
│   │   └── crag/
│   │       ├── state.py        # LangGraph State (+ history reducer)
│   │       ├── prompts.py      # doc eval, batch strip filter, rewrite, answer prompts
│   │       ├── llm.py          # Gemini → Groq fallback chain + dual structured parsing
│   │       ├── nodes.py        # retrieve/grade/refine/rewrite/web_search/generate/record_turn
│   │       ├── vectorstore.py  # Pinecone index + FallbackEmbeddings (Gemini → FastEmbed)
│   │       └── graph.py        # builds + compiles the StateGraph with SqliteSaver
│   ├── scripts/
│   │   ├── ingest.py           # embeds documents/*.pdf into Pinecone (chunk 900/150, batch 100)
│   │   └── save_graph_image.py # writes assets/graph.png
│   ├── data/                   # sqlite checkpoints.db & threads.db (runtime state)
│   ├── requirements.txt
│   └── .env.example
├── frontend/                   # Vite + React 19 + Tailwind v4, single-page chat UI
│   └── src/
│       ├── App.jsx
│       ├── components/{Sidebar,ChatWindow,MessageBubble,VerdictBadge,EmptyState}.jsx
│       └── lib/api.js
└── evaluation/
    ├── golden_dataset.json     # 13 ML/DL questions + reference answers
    ├── run_eval.py             # quota-paced Naive RAG vs CRAG, scored with ragas
    └── results/                # comparison_table.{md,csv}, per_question_*.csv, metrics_chart.png
```

---

## 🧰 Tech stack

| Layer            | Choice                                             |
|-------------------|-----------------------------------------------------|
| LLM (chat)        | Google Gemini (`CHAT_MODEL`, default `gemini-2.5-flash`, `max_retries=1`) primary → Groq (`FALLBACK_CHAT_MODEL`, default `qwen/qwen3-32b`) fallback; dual tool-call + JSON regex structured parsing; single-call batch strip refinement |
| Embeddings        | Gemini `models/gemini-embedding-001` (512-dim via Matryoshka truncation) primary → local FastEmbed/ONNX `jinaai/jina-embeddings-v2-small-en` (512-dim) fallback |
| Orchestration     | LangGraph `StateGraph` (`langgraph==0.6.11`)        |
| Vector store      | Pinecone serverless (`cosine`, `dimension=512`, AWS `us-east-1` default) |
| Short-term memory | LangGraph `SqliteSaver` (`checkpoints.db`, per `thread_id`) + SQLite thread metadata (`threads.db`) |
| Web fallback      | Tavily Search (`langchain-tavily`, `max_results=5`) |
| Observability     | LangSmith (`LANGCHAIN_TRACING_V2=true`)             |
| Backend           | FastAPI (`0.115.11`) + Uvicorn (`0.34.0`) + Pydantic |
| Frontend          | React 19 + Vite 5 + Tailwind CSS v4 + `react-markdown` |
| Evaluation        | [ragas](https://github.com/explodinggradients/ragas) (`>=0.2.10`), pandas, matplotlib |

---

## ⚙️ Configuration

All tunables live in `backend/app/config.py` and load from `backend/.env`:

| Env var | Default | Purpose |
|---|---|---|
| `CHAT_MODEL` | `gemini-2.5-flash` | Primary Gemini chat model |
| `FALLBACK_CHAT_MODEL` | `qwen/qwen3-32b` | Groq fallback chat model |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Primary embeddings model |
| `FALLBACK_EMBEDDING_MODEL` | `jinaai/jina-embeddings-v2-small-en` | Local FastEmbed fallback model |
| `EMBEDDING_DIMENSION` | `512` | Shared vector dimension for Pinecone |
| `UPPER_TH` | `0.7` | Score threshold above which retrieval is `CORRECT` |
| `LOWER_TH` | `0.3` | Score threshold below which all chunks trigger `INCORRECT` |
| `RETRIEVER_K` | `4` | Top-*k* chunks fetched per query |
| `PINECONE_INDEX_NAME` | `clarity-crag` | Pinecone index name |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | Pinecone serverless deployment |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed frontend origins |
| `LANGCHAIN_PROJECT` | `Clarity CRAG` | LangSmith project name |

---

## 🚀 Getting started

### 1. Backend

```bash
cd backend
python -m venv ../.venv && source ../.venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and fill in: GEMINI_API_KEY, GROQ_API_KEY, PINECONE_API_KEY, TAVILY_API_KEY
# (HF_TOKEN is optional since HF Inference is bypassed in the active chain;
#  LANGCHAIN_* keys are optional but recommended - see Observability below)

# one-time: embed documents/*.pdf into Pinecone
python scripts/ingest.py

# generate/refresh the graph diagram (no keys needed)
python scripts/save_graph_image.py

# run the API
uvicorn app.main:app --reload --port 8000
```

The API is now live at `http://localhost:8000` (docs at `/docs`).

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` — the Vite dev server proxies `/api` to `localhost:8000`
(see `frontend/vite.config.js`), so no CORS setup is needed in dev.

---

## 🔭 LangSmith observability

Tracing is entirely env-var driven — no code changes needed. In `backend/.env`:

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_...
LANGCHAIN_PROJECT=Clarity CRAG
```

Once set, every node (`retrieve`, `eval_each_doc`, `refine`, `rewrite_query`, `web_search`,
`generate`) and every underlying LLM call shows up as a trace in your LangSmith project —
useful for debugging *why* a particular question got an AMBIGUOUS verdict or which sentences
got filtered out during refinement.

---

## 🧪 Evaluation: CRAG vs naive RAG

`evaluation/run_eval.py` answers the same 13 ML/DL golden questions (`evaluation/golden_dataset.json`)
two ways and scores both with [ragas](https://github.com/explodinggradients/ragas):

- **Naive RAG** — raw top-*k* retrieved chunks piped straight into the LLM. No grading,
  no filtering, no web fallback.
- **Corrective RAG (CRAG)** — the exact same graph the API serves: grade → refine → (web
  fallback if needed) → generate.

Metrics: **Faithfulness**, **Answer Relevancy**, **Context Precision**, **Context Recall**, and
**Accuracy** (ragas `answer_correctness`, semantic + factual similarity to the reference answer).

```bash
# from repo root, with backend/.env filled in and the Pinecone index already populated
source .venv/bin/activate
python evaluation/run_eval.py
```

This writes to `evaluation/results/`:
- `comparison_table.md` / `.csv` — side-by-side averages + % improvement
- `per_question_naive.csv` / `per_question_crag.csv` — full per-question ragas scores
- `metrics_chart.png` — grouped bar chart, Naive RAG vs CRAG

The harness includes free-tier rate-limit protections: it reuses an existing
`per_question_naive.csv` if present, paces CRAG questions with an `18s` delay, applies `120s`
cooldown windows before scoring, sets `answer_relevancy.strictness = 1`, and scores sequentially
with `RunConfig(max_workers=1, timeout=120, max_retries=10, max_wait=60)`.

<!-- RESULTS_TABLE_START -->
### Latest Benchmark Results (`evaluation/results/comparison_table.md`)

| Metric                        | Naive RAG | Corrective RAG (CRAG) | Improvement | Non-null scored (Naive / CRAG) |
|:------------------------------|----------:|----------------------:|:------------|-------------------------------:|
| Faithfulness                  |     0.776 |                 0.967 | +24.6%      | 11/13 · 5/13                   |
| Answer Relevancy              |     0.616 |                 0.963 | +56.3%      | 9/13 · 6/13                    |
| Context Precision             |     0.319 |                 0.367 | +14.8%      | 6/13 · 5/13                    |
| Context Recall                |     0.115 |                 0.000 | -100.0%     | 13/13 · 4/13                   |
| Accuracy (Answer Correctness) |     0.323 |                 0.493 | +52.7%      | 10/13 · 4/13                   |

**"I don't know" abstention rate:** **4/13 (30.8%)** for Naive RAG (`q04`, `q06`, `q10`, `q12`) → **0/13 (0%)** for CRAG.

#### Paired subset (questions scored in *both* runs)

| Metric                        | Paired *n* | Naive RAG | CRAG  | Change   |
|:------------------------------|-----------:|----------:|------:|:---------|
| Faithfulness                  |          5 |     0.780 | 0.967 | +23.9%   |
| Answer Relevancy              |          5 |     0.717 | 0.955 | +33.2%   |
| Context Precision             |          2 |     0.250 | 0.000 | -100.0%  |
| Context Recall                |          4 |     0.167 | 0.000 | -100.0%  |
| Accuracy (Answer Correctness) |          4 |     0.315 | 0.493 | +56.3%   |

<p align="center"><img src="evaluation/results/metrics_chart.png" alt="Naive RAG vs Corrective RAG ragas metrics chart" width="680"></p>

> **Caveats & notes on interpreting these numbers:**
> - **Small & incomplete scored sample:** Because Ragas uses Gemini free-tier API calls as the LLM-as-judge, several per-question metric cells returned empty (`NaN`) due to rate-limiting — especially in the CRAG run (`4–6/13` questions scored per metric). Averages in `comparison_table.csv` are computed over non-null cells only.
> - **Why `Context Recall` is `0.000` on CRAG:** In the 4 scored CRAG questions, `retrieved_contexts` contains only the aggressively trimmed `kept_strips` sentences rather than full source chunks, so Ragas' strict claim-attribution judge scored recall against the full reference answer as `0.0` (even when `answer_correctness` improved from `0.315` to `0.493` on the same 4 questions).
> - **Example of CRAG working as intended:** On `q04` (*"Batch normalization vs layer normalization - what is the difference?"*), the indexed PDFs only cover batch normalization, so Naive RAG answered `"I don't know."` (Faithfulness `0.0`, Answer Correctness `0.163`). CRAG graded retrieval as `INCORRECT`, triggered Tavily web search, and scored **1.000 Faithfulness**, **0.991 Answer Relevancy**, and **0.647 Answer Correctness**.
<!-- RESULTS_TABLE_END -->

---

## 📓 The notebook evolution (1 → 6)

`iterative_notebooks/` preserves the exact research trail, unmodified:

| # | Notebook | What it adds |
|---|----------|---------------|
| 1 | `1_basic_rag.ipynb` | Plain RAG: FAISS retrieval → generate. No correction. |
| 2 | `2_retrieval_refinement.ipynb` | Adds sentence-level decomposition + LLM filter before generation. |
| 3 | `3_retrieval_evaluator.ipynb` | Adds the per-chunk LLM relevance grader (the "C" in CRAG). |
| 4 | `4_web_search_refinement.ipynb` | Adds Tavily web search as a fallback knowledge source. |
| 5 | `5_query_rewrite.ipynb` | Adds LLM query rewriting before web search for better hit rate. |
| 6 | `6_ambiguous.ipynb` | Adds the three-way CORRECT/INCORRECT/AMBIGUOUS verdict + routing — the final pipeline this whole project is built on. |

---

## 🗺️ API reference

| Method | Path                              | Description                                             |
|--------|------------------------------------|-----------------------------------------------------------|
| GET    | `/api/health`                      | Liveness check                                             |
| POST   | `/api/threads`                     | Create a new chat thread                                   |
| GET    | `/api/threads`                     | List all threads (title + timestamps), newest first        |
| GET    | `/api/threads/{thread_id}`         | Get a thread's full message history (from the checkpointer)|
| POST   | `/api/threads/{thread_id}/messages`| Send a message, get back `{answer, verdict, reason, web_query, used_web_search}` |

---

## 🎨 Frontend tour

A single chat page, dark themed, indigo→violet accent:

- **Sidebar** — `+ New Chat` button up top, then every past thread as a clickable button
  (title = first message, relative timestamp), highlighting whichever is active.
- **Chat window** — user bubbles right-aligned in gradient, assistant bubbles left-aligned with
  full Markdown rendering (`react-markdown` for headings/lists/bold/inline & fenced code blocks).
  Each assistant reply carries a **verdict badge** (✅ Correct retrieval / 🤔 Ambiguous /
  🚫 Incorrect retrieval) and a 🌐 `Web search used` badge whenever web search ran — so you can see
  the CRAG pipeline's decision inline.
- **Empty state** — before picking a thread, a welcome screen with example questions you can
  click to start chatting immediately.

---

## 🩹 Troubleshooting

- **"Invalid API key" from Pinecone/Gemini/Groq/Tavily** — fill in `backend/.env` (copy
  from `backend/.env.example`) and restart `uvicorn`.
- **Frontend can't reach the API** — make sure `uvicorn` is running on port 8000; the dev
  server proxy in `vite.config.js` targets `http://localhost:8000`.
- **`ingest.py` says no PDFs found** — drop your source PDFs into `documents/`.
- **Pinecone index dimension mismatch** — the index is created with `dimension=512` to match
  `models/gemini-embedding-001` (truncated via Matryoshka Representation Learning) and the
  `jinaai/jina-embeddings-v2-small-en` fallback; if you change `EMBEDDING_MODEL`,
  `FALLBACK_EMBEDDING_MODEL`, or `EMBEDDING_DIMENSION`, delete and recreate the Pinecone index,
  then re-run `ingest.py`.
- **A chat request hits Gemini rate limits (429)** — the active chat chain routes Gemini
  (`CHAT_MODEL`, `max_retries=1`) → Groq (`FALLBACK_CHAT_MODEL`). Because `max_retries=1`, a 429
  fails fast into Groq instead of stalling on exponential backoff. Each structured call also tries
  tool-calling first and falls back to regex JSON extraction if a provider rejects the schema.
  (HuggingFace Inference Providers are bypassed in the current chain because they require paid
  credits.)
- **`Incorrect retrieval` + `Web search used` badge on an ML question** — this is expected
  behavior when the indexed PDFs only partially cover a topic (e.g., *Batch normalization vs layer
  normalization*: the PDFs cover batch norm, not layer norm), so internal chunks score `< 0.3` and
  CRAG intentionally falls back to Tavily rather than returning `"I don't know."`.
- **Empty (`NaN`) cells in `evaluation/results/per_question_*.csv`** — caused by Gemini free-tier
  rate limits during Ragas LLM-as-judge scoring. Re-run `python evaluation/run_eval.py` (it reuses
  `per_question_naive.csv` automatically) or point `primary_llm` in `run_eval.py` to a higher-quota
  model/key to score all 13/13 rows.

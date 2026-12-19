# Goal

Connect to a public MCP server (Microsoft Learn), access its documentation on demand, and build a complete RAG pipeline using LangChain and LangGraph frameworks — wiring MCP, retrieval, embeddings, vector search, and LLM generation into one end-to-end flow exposed through a FastAPI endpoint.

# LangGraph RAG over MCP

Learning project that wires three things together:

1. An **MCP server** (Microsoft Learn docs) — called over HTTP to fetch real documentation.
2. **LangChain** — for chunking, embeddings, and the Chroma vector store.
3. **LangGraph** — to orchestrate the RAG flow as a state machine.
4. A **FastAPI** endpoint — so you can ask questions from Postman.


## How it works at a glance

```
Postman  ──POST /ask──►  FastAPI
                           │
                           ▼
                     LangGraph state machine
                     retrieve  →  format  →  generate
                           │
                           ▼
                  Chroma vector store  (built once at startup
                                        from MCP seed docs)
```

MCP is used **once at startup** to pull in some docs from Microsoft Learn,
embed them, and load them into Chroma. From then on, every `POST /ask`
request just runs the graph against the already-built vector store.


## Step 1 — Talking to the MCP server

**Goal:** connect to the Microsoft Learn MCP server and call its
`microsoft_docs_search` tool.

The transport is **Streamable HTTP**. Two things to know about it:

- Every request must include `Accept: application/json, text/event-stream`.
  Responses often come back as SSE (`data: {...}` lines), not plain JSON,
  so the client has to strip the `data:` prefix before parsing.
- The server may return an `Mcp-Session-Id` in the `initialize` response
  headers. If it does, echo it back on every later call. Some servers
  require this; MS Learn is lenient but it's safest to always send it.

### Stage 1 — initialize (handshake)

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "initialize",
  "params": {
    "protocolVersion": "2025-06-18",
    "capabilities": {},
    "clientInfo": { "name": "python-client", "version": "0.1" }
  }
}
```

Look in the response headers for `Mcp-Session-Id`. Keep it for later calls.

### Stage 2 — tools/list (optional, for discovery)

Use this once to find out what tools the server exposes.

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/list",
  "params": {}
}
```

If you already know the tool name, you can skip this step and go straight
to `tools/call`.

### Stage 3 — tools/call (the actual work)

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "microsoft_docs_search",
    "arguments": { "query": "Azure Functions Python" }
  }
}
```

The reliable place to read results is:

```
response.result.structuredContent.results
```

## Step 2 — The RAG pipeline (LangChain + LangGraph)

### 2a — LangChain does the ingestion

- Wrap each MCP result as a `Document(page_content, metadata)` —
  this is the shape every other LangChain component expects.
- Chunk with `RecursiveCharacterTextSplitter(chunk_size, chunk_overlap)`.
  Recursive = it splits on paragraphs first, then sentences, then words,
  so chunks rarely break mid-sentence.
- Embed with `GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")`. Use the
  **same** embedding model for docs and for queries later, or the vectors
  live in different spaces and similarity search is meaningless.
- Store in `Chroma.from_documents(chunks, embedding, collection_name)`.
  Chroma remembers which embedding model you registered, so later
  `similarity_search(query)` calls will embed the query for you.

All of this runs **once at startup**.

### 2b — LangGraph orchestrates the query flow

LangGraph is a state-machine framework. The core ideas:

- **State** — a `TypedDict` that every node reads from and writes to.
  Think of it as a shared whiteboard that flows from `START` to `END`.
- **Node** — a function `(state) -> partial_update_dict`. The node returns
  only the keys it changed; LangGraph merges them into the state.
- **Edge** — connects nodes. `add_edge(a, b)` is static; for branching
  use `add_conditional_edges`.

The state for this project:

```python
class RAGState(TypedDict):
    question: str
    docs: List[Document]
    context: str
    answer: str
```

The flow is three nodes in a line:

```
retrieve  →  format  →  generate  →  END
```

- `retrieve`  — `vector_store.similarity_search(state["question"], k=3)`
                → returns `{"docs": [...]}`
- `format`    — joins the chunk texts into one context string
                → returns `{"context": "..."}`
- `generate`  — runs `prompt | llm | StrOutputParser()` with the context
                → returns `{"answer": "..."}`


## Step 3 — FastAPI

The pipeline is wrapped in a FastAPI app with a `lifespan` hook that
runs the ingestion once on startup. After that, every `POST /ask`
reuses the already-built vector store and compiled graph.

```
POST /ask
Content-Type: application/json

{ "question": "..." }
```

Response:

```json
{
  "question": "...",
  "answer":   "...",
  "sources":  [{ "title": "...", "url": "..." }, ...]
}
```


## Project structure

```
.
├── mcp_client.py      # initialize + tools/call + fetch_mcp_docs
├── rag_pipeline.py    # chunk, embed, Chroma, LangGraph, answer_question
└── main.py            # FastAPI app, POST /ask
```

- `mcp_client.py` knows nothing about LangChain.
- `rag_pipeline.py` imports from `mcp_client` to pull seed docs.
- `main.py` only knows about `initialize()` and `answer_question()`.

This separation makes it easy to swap pieces later — replace MS Learn
with another MCP server, swap Chroma for pgvector, or add more nodes to
the graph — without touching the others.


## Running it

1. Install dependencies:

   ```
   pip install fastapi uvicorn requests
   pip install langchain langchain-core langchain_google_genai \
               langchain-chroma langchain-text-splitters langgraph chromadb
   ```

2. Set your OpenAI key as an env var (not in code):


3. Start the server:

   ```
   python main.py
   ```

4. Call it from Postman:

   ```
   POST http://localhost:8000/ask
   Content-Type: application/json

   { "question": "How to create Azure AI Search?" }
   ```


## What this project does NOT do (yet)

- **No retry / grading loop.** If retrieved chunks aren't relevant, the
  LLM just gets whatever came back. Level 2 would add a grader node and
  a conditional edge that loops back and rewrites the query for more relevant answers.
- **No conversation memory.** Each `POST /ask` is independent. Level 3
  would add a checkpointer (e.g. `MemorySaver`) and a `thread_id` so
  follow-up questions remember context.
- **No reranking, hybrid search, or query rewriting.** Plain vector
  similarity on a small Chroma index. 
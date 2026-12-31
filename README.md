# Stats PDF RAG

A Retrieval-Augmented Generation (RAG) chatbot for asking grounded, citation-backed questions about uploaded statistics PDF textbooks.

**Live Demo:** https://stats-pdf-rag-kxmdskzljfmyxp9fojfjwh.streamlit.app/

---

## 2. Project Overview

**Stats PDF RAG** allows students, researchers, and engineers to upload statistics PDF documents, index them locally into a semantic vector database, and ask natural-language questions through an interactive Streamlit chat interface. Every answer is generated strictly from retrieved textbook passages using Google Gemini (`gemini-3.5-flash-lite`) and includes inline citations (`[Source N, page X]`) along with expandable source snippets and similarity scores.

---

## 3. Problem Statement

Statistics textbooks are long, dense, and packed with definitions, theorems, and formulas spread across hundreds of pages. Searching with exact keywords (`Ctrl+F`) often misses conceptually related passages, while asking a general-purpose LLM directly risks hallucinated formulas, outdated phrasing, or answers with no verifiable page reference. This application solves both problems by pairing local semantic search with citation-enforced generation grounded in the user's own PDF.

---

## 4. Objectives

- Extract and clean text reliably from text-based statistics PDFs while preserving mathematical notation and page numbers.
- Split textbook content into overlapping chunks suited for dense semantic retrieval.
- Generate local `384`-dimensional embeddings and persist searchable FAISS vector indexes safely on disk.
- Enforce grounded, hallucination-resistant answers from Gemini with inline and expandable page citations.
- Provide a clean, configurable Streamlit web interface for PDF upload, indexing, model settings, and interactive Q&A.
- Maintain a modular, well-tested Python codebase with clear separation between ingestion, embeddings, storage, retrieval, generation, and UI.

---

## 5. Features

- **PDF Upload & Management:** Upload `.pdf` files via the sidebar with filename sanitization and automatic saving to `data/uploads/`.
- **Input Validation:** Verifies file existence, `.pdf` extension, readability, and rejects password-protected or blank PDFs with clear error messages.
- **Configurable Local Indexing:** Adjust `chunk_size`, `chunk_overlap`, and embedding model; persist each PDF's index under `data/vectorstores/<name>/` and switch between saved indexes anytime.
- **Semantic Retrieval:** Cosine-similarity search over FAISS with configurable `top_k` and optional minimum similarity threshold (`min_score`).
- **Grounded Q&A:** Answers powered by Google Gemini (`gemini-3.5-flash-lite`) with low default temperature (`0.2`) and strict grounding instructions.
- **Page Citations & Source Inspector:** Inline `[Source N, page X]` references paired with collapsible **Sources** expanders displaying filename, PDF page number, similarity score, and text snippet.
- **Chat History & Controls:** In-session multi-turn chat display using Streamlit session state, plus a one-click **Clear Chat History** button.
- **Resource Caching:** Caches the embedding model and FAISS index via `@st.cache_resource`, automatically reloading when an index is rebuilt.

---

## 6. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.12 | Core application and pipeline modules |
| **Frontend / UI** | Streamlit (`1.69.0`) | Interactive chat interface, file uploads, and settings sidebar |
| **PDF Parsing** | PyMuPDF (`pymupdf` `2.3`) | Fast page-by-page text extraction using the modern `import pymupdf` API |
| **Text Chunking** | `langchain-text-splitters` (`1.2.0`) | `RecursiveCharacterTextSplitter` with configurable size and overlap |
| **Embeddings** | `sentence-transformers` (`6.3.0`) | Local `all-MiniLM-L6-v2` model (`384`-dim, L2-normalized `float32` vectors) |
| **Vector Store** | `faiss-cpu` (`1.16.1`) | Local similarity search (`IndexFlatIP` cosine / `IndexFlatL2`) |
| **Metadata Storage** | UTF-8 JSON (`metadata.json`) | Safe persistence of chunk texts, metadata, metric, and model name alongside `index.faiss` *(no `pickle`)* |
| **LLM Generation** | Google GenAI SDK (`google-genai` `3.12.0`) | Grounded answer generation with `gemini-3.5-flash-lite` |
| **Configuration** | `python-dotenv` (`1.2.4`) | Loads `GEMINI_API_KEY` from `.env` |
| **Testing** | `pytest` (`9.2.0`) | Unit and integration tests (`86` tests across all modules) |

> **Note on storage:** This project currently persists vector indexes with **FAISS** (`index.faiss`) + **JSON** (`metadata.json`) and keeps chat history in Streamlit's in-session state rather than SQLite. Persistent chat and document metadata storage with **SQLite** is listed under [Future Enhancements](#15-future-enhancements).

---

## 7. System Architecture

The application follows a two-stage RAG architecture: an **offline indexing pipeline** and an **online query & generation pipeline**.

```mermaid
flowchart LR
    subgraph Offline["Stage 1: Offline Indexing Pipeline"]
        A["Uploaded PDF (.pdf)"] --> B["PDF Loader<br/>(PyMuPDF)"]
        B --> C["Text Cleaner<br/>(math-safe regex)"]
        C --> D["Recursive Chunker<br/>(size=1000, overlap=200)"]
        D --> E["Embedder<br/>(all-MiniLM-L6-v2, 384d)"]
        E --> F["FAISS Vector Store<br/>(index.faiss + metadata.json)"]
    end

    subgraph Online["Stage 2: Online Query & Generation"]
        Q["User Question"] --> QE["Query Embedding<br/>(same model)"]
        QE --> R["Retriever<br/>(Top-K Cosine Search)"]
        F --> R
        R --> CF["Context Formatter<br/>([Source N, page X])"]
        CF --> LLM["Gemini Generator<br/>(gemini-3.5-flash-lite)"]
        LLM --> ANS["Grounded Answer +<br/>Page Citations"]
    end
```

---

## 8. Project Structure

```text
stats-pdf-rag/
├── app/
│   ├── __init__.py
│   ├── pipeline.py              # Pure-Python indexing & file helpers (upload, slugify, build)
│   └── streamlit_app.py         # Streamlit UI (sidebar controls, chat panel, source expanders)
├── data/
│   ├── uploads/                 # Uploaded PDF files (gitignored)
│   └── vectorstores/            # Saved FAISS indexes + metadata.json per PDF (gitignored)
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py        # PyMuPDF extraction & 4-step PDF validation
│   │   ├── text_cleaner.py      # Conservative whitespace & hyphen-wrap normalization
│   │   └── chunker.py           # RecursiveCharacterTextSplitter with metadata propagation
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedder.py          # Lazy-loading SentenceTransformer wrapper
│   ├── database/
│   │   ├── __init__.py
│   │   └── vector_store.py      # FAISS index wrapper with safe JSON persistence
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── retriever.py         # Query embedding, top-K search, score filter & formatting
│   └── generation/
│       ├── __init__.py
│       ├── prompts.py           # Grounding system prompt & RAG prompt builder
│       └── llm_generator.py     # Lazy-loading Google Gemini client & end-to-end helper
├── test/
│   ├── test_pdf_ingestion.py    # Phase 2 tests (loader, cleaner, optional textbook check)
│   ├── test_chunker.py          # Phase 3 tests (splitting, overlap, metadata)
│   ├── test_embeddings.py       # Phase 4 tests (stubbed embedder validation & alignment)
│   ├── test_vector_store.py     # Phase 5 tests (FAISS search, metrics, save/load)
│   ├── test_retrieval.py        # Phase 6 tests (ranking, filtering, context formatting)
│   ├── test_generation.py       # Phase 7 tests (prompting, API key checks, mocked Gemini)
│   └── test_app_pipeline.py     # Phase 8 tests (upload sanitization, indexing, compile check)
├── .env.example                 # Template for environment variables
├── .gitignore                   # Ignores .env, .venv/, data/uploads/, data/vectorstores/, caches
├── LICENSE                      # MIT License
├── README.md                    # Project documentation
└── requirements.txt             # Python dependencies
```

---

## 9. Installation

### Prerequisites
- **Python 3.12+** (tested on Python `3.12.10`, 64-bit Windows)
- A **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/)

### Setup

```powershell
# 1. Clone the repository
git clone https://github.com/waghkirti2035-pixel/stats-pdf-rag.git
cd stats-pdf-rag

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate the virtual environment (PowerShell)
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
python -m pip install -r requirements.txt
```

*(On macOS/Linux, activate with `source .venv/bin/activate` and use `python3` if needed.)*

---

## 10. Configuration

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_api_key_here
```

- The app loads `.env` automatically via `python-dotenv` (and also accepts `GOOGLE_API_KEY` as a fallback environment variable).
- `.env` is listed in `.gitignore` so your API key is never committed to version control.
- Never place real API keys inside `.env.example`.

---

## 11. How to Run

### Launch the Streamlit Application

```powershell
# Without activating the venv first (Windows PowerShell)
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py

# Or, if .venv is already activated
streamlit run app/streamlit_app.py
```

Open **http://localhost:8501** in your browser:
1. Upload a PDF (or copy one into `data/uploads/`) and click **Save Uploaded PDF**.
2. Select the PDF in **Select PDF to index** and click **Build / Rebuild Index** (the first run downloads and caches `all-MiniLM-L6-v2`).
3. Choose the active index under **Active vector store** and ask questions in the chat box.

### Run the Test Suite

```powershell
# Run all tests
.\.venv\Scripts\python.exe -m pytest -v

# Run a specific phase's tests (example: Phase 2 ingestion)
.\.venv\Scripts\python.exe -m pytest test/test_pdf_ingestion.py -v
```

*(All `86` tests pass; the optional `walpole.pdf` integration tests auto-skip if `data/uploads/walpole.pdf` is absent.)*

---

## 12. How It Works

1. **PDF Ingestion (`src/ingestion/pdf_loader.py`):** Opens the file with `pymupdf`, validates existence, `.pdf` extension, readability, and encryption status (`doc.needs_pass`), extracts text page by page, and skips blank pages while preserving 1-based page numbers.
2. **Text Cleaning (`src/ingestion/text_cleaner.py`):** Normalizes line endings and whitespace, removes extra blank lines, and rejoins lowercase hyphenated line breaks (`impor-\ntant` → `important`) without altering minus signs or equations (`3x - 4`).
3. **Text Chunking (`src/ingestion/chunker.py`):** Splits cleaned pages with `RecursiveCharacterTextSplitter` (default `1000` chars, `200` overlap) along paragraph, line, sentence, word, and character boundaries. Each chunk inherits `source`, `page`, and `total_pages`, plus `chunk_index` and `page_chunk_index`. *(Verified on an 813-page statistics textbook: `811` non-empty pages → `2,601` chunks.)*
4. **Embedding Generation (`src/embeddings/embedder.py`):** Lazy-loads `sentence-transformers/all-MiniLM-L6-v2` to produce contiguous, L2-normalized `float32` vectors (`384` dims) aligned with chunk texts and metadata.
5. **Vector Indexing & Storage (`src/database/vector_store.py`):** Stores vectors in a FAISS flat index (`IndexFlatIP` for cosine similarity or `IndexFlatL2` for L2 distance) and saves `index.faiss` + UTF-8 `metadata.json` under `data/vectorstores/<slug>/`. Prevents mixing embeddings from different models or loading corrupted/mismatched stores.
6. **Retrieval (`src/retrieval/retriever.py`):** Embeds the user question with the same model recorded in the index, runs top-`K` similarity search, applies optional cosine `min_score` filtering, and formats passages as cited context blocks (`[Source N: file.pdf, page X, score=0.xxxx]`).
7. **Generation (`src/generation/prompts.py`, `src/generation/llm_generator.py`):** Sends the formatted context and question to `gemini-3.5-flash-lite` with a strict `SYSTEM_PROMPT` requiring grounded answers and inline citations. If no relevant context is retrieved, the generator short-circuits and skips the API call.

---

## 13. Screenshots

### Formula Q&A with Rendered LaTeX, Inline Citations & Sidebar Controls
![Stats PDF RAG interface answering sample mean definition and formula with rendered LaTeX and expanded Sources panel](docs/screenshots/sample_mean_formula.png)

### Conceptual Overview Q&A with Multi-Source Citations
![Stats PDF RAG answering an overview of statistical inference citing multiple textbook pages](docs/screenshots/statistical_inference_qa.png)

---

## 14. Limitations

- **Single active PDF per query:** Each FAISS index stores one PDF; querying across multiple PDFs simultaneously is not yet implemented.
- **No OCR for scanned PDFs:** Image-only or scanned pages yield no text because PyMuPDF extracts embedded text only.
- **Complex math layout flattening:** Multi-line fractions, piecewise braces, and tables extracted as plain text may lose visual alignment.
- **PDF vs. printed page numbers:** Citations report 1-based PDF page numbers, which can differ from printed textbook page numbers when front matter is present (e.g., PDF page `141` vs. printed page `119`).
- **Ephemeral chat history:** Conversations live in Streamlit `st.session_state` and reset when the browser session closes or the server restarts.
- **Flat exact index:** `IndexFlatIP` / `IndexFlatL2` performs exact search—ideal for textbooks (thousands of chunks), though very large multi-book corpora would benefit from approximate indexes.
- **API & model availability:** Generation requires an active Gemini API key and network access; model availability may change over time.

---

## 15. Future Enhancements

- **Multi-PDF Combined Indexing:** Merge chunks from multiple uploaded PDFs into a single searchable index for cross-book questions.
- **SQLite Persistence:** Store chat history, document metadata, and indexing records in SQLite across sessions.
- **OCR Support:** Integrate OCR (e.g., Tesseract) for scanned or image-based PDF pages.
- **Hybrid Search & Reranking:** Combine BM25 keyword matching (helpful for exact theorem numbers and notation) with dense FAISS vectors and a cross-encoder reranker.
- **Equation-Aware Parsing:** Use layout/math-aware PDF extraction (e.g., LaTeX recovery) to improve formula fidelity.
- **Printed Page Offset Mapping:** Detect and display both printed textbook page numbers and PDF page numbers in citations.
- **Evaluation Suite:** Add automated retrieval recall and answer faithfulness benchmarks.
- **Streaming Responses:** Stream Gemini tokens directly in the Streamlit chat UI for faster perceived latency.

---

## 16. Author and License

- **Author:** `waghkirti2035-pixel` (`kirti`)
- **Repository:** https://github.com/waghkirti2035-pixel/stats-pdf-rag
- **License:** This project is licensed under the [MIT License](LICENSE).

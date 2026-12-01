# PDF RAG Chat MVP

A beginner-friendly **Retrieval-Augmented Generation (RAG)** application in Python for chatting with PDF documents, with page-level citations, metadata filtering, a Streamlit web UI, a terminal CLI, and a golden evaluation script.

## Architecture

The pipeline is split into two distinct phases:

```text
[INGESTION - ingest.py]
PDF File ─► Extract Pages (PyMuPDF) ─► Chunk w/ Overlap & Metadata ─► Embed (Gemini) ─► ChromaDB

[QUERY - chat.py / app.py]
Question ─► Embed Query ─► Cosine Similarity + Source Filter ─► Top-K Chunks ─► Grounded Prompt + Gemini ─► Cited Answer
```

## Tech Stack

| Component | Tool / Model | Purpose |
| :--- | :--- | :--- |
| **PDF Parsing** | `pymupdf` | Extracts text page-by-page while preserving page numbers |
| **Chunking** | `langchain-text-splitters` | `RecursiveCharacterTextSplitter` (`chunk_size=600`, `chunk_overlap=80`) |
| **Vector Store** | `chromadb` | Local persistent cosine-similarity index (`chroma_db/`) with metadata filtering |
| **Embeddings** | `gemini-embedding-001` | Uses `RETRIEVAL_DOCUMENT` at ingestion and `RETRIEVAL_QUERY` at query time |
| **LLM** | `gemini-3.6-flash` *(with fallbacks)* | Generates grounded answers with inline `[Source, Page N]` citations |
| **Web UI** | `streamlit` | Upload PDFs, filter by document, tune `top_k`, and inspect retrieved chunks |

## Project Structure

```text
pdf-rag-mvp/
├── app.py              # Streamlit web UI
├── chat.py             # Terminal chat CLI + shared retrieve/generate helpers
├── config.py           # Central settings (models, chunking, TOP_K, API client)
├── eval_mvp.py         # 10-question golden test suite (recall + out-of-scope refusals)
├── ingest.py           # PDF parser, chunker, batch embedder, and ChromaDB upserter
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore
└── data/               # Drop your PDF files here
```

## Quickstart

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your Gemini API key

Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

## Usage

### 1. Add and ingest PDFs

Place one or more `.pdf` files in the `data/` folder, then run:

```bash
python ingest.py
```

Or ingest a specific file:

```bash
python ingest.py path/to/your_file.pdf
```

### 2. Launch the Streamlit Web UI

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser to upload additional PDFs from the sidebar, filter by document, adjust `top_k`, and inspect the retrieved chunks for every answer.

### 3. Or chat from the terminal

Interactive mode:

```bash
python chat.py
```

Filter to a single PDF or ask a one-off question:

```bash
python chat.py --source 12thFailJobs.pdf --question "How do jobseekers and employers register?"
```

### 4. Run the golden evaluation

Test retrieval recall and out-of-scope hallucination refusal against `data/12thFailJobs.pdf`:

```bash
python eval_mvp.py
```

## Customization

Edit [config.py](config.py) to experiment with RAG parameters:
- `CHUNK_SIZE` and `CHUNK_OVERLAP` — tune how text is split before embedding
- `TOP_K` — default number of chunks passed to the LLM
- `EMBED_MODEL` and `FALLBACK_CHAT_MODELS` — swap Gemini models or fallback order

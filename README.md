# RAG System — Python FastAPI

A Retrieval-Augmented Generation (RAG) system built with FastAPI, ChromaDB, HuggingFace Sentence Transformers, and Google Gemini Flash 2.5.

---

## Architecture

```
Upload file → Extract text → Semantic chunking → Embed (HuggingFace) → Store (ChromaDB)
Query       → Embed query  → Vector search (ChromaDB) → Build prompt → Generate answer (Gemini)
```

| Component | Technology |
|---|---|
| Web framework | FastAPI + Uvicorn |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace |
| Vector store | ChromaDB (HTTP client) |
| LLM | Google Gemini Flash 2.5 (`gemini-2.5-flash`) |
| Chunking | Sentence-boundary semantic chunking (configurable length) |

---

## Setup

### 1. Prerequisites

- Python 3.11 or 3.12
- A running ChromaDB server (see below)

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Copy the following into `.env` and fill in your keys:

```env
HF_API_KEY=your_huggingface_api_key
EMBED_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
GEMINI_API_KEY=your_gemini_api_key
LLM_MODEL_NAME=gemini-2.5-flash
CHROMA_DB_HOST=localhost
CHROMA_DB_PORT=8000
RAG_DATA_DIR=./data
CHUNK_LENGTH=500
SERVER_PORT=8080
```

- **HF_API_KEY** — HuggingFace token (from huggingface.co → Settings → Access Tokens)
- **GEMINI_API_KEY** — Google AI Studio key (from aistudio.google.com)
- All other variables have working defaults.

### 4. Start ChromaDB

```bash
# Via pip
pip install chromadb
chroma run --host localhost --port 8000 --path ./chroma_data
```

### 5. Start the server

```bash
uvicorn main:app --port 8080
```

The server starts at `http://localhost:8080`.

---

## Endpoints

### `GET /health`
Returns 200 to confirm the server is live.

```json
{"message": "Status is OK"}
```

---

### `POST /upload`
Upload one or more context documents for RAG ingestion.

- **Content-Type:** `multipart/form-data`
- **Field name:** `files` (one or more files)
- **Supported formats:** `.txt`, `.md`, `.pdf`, `.docx`

**Example response:**
```json
{"message": "Files uploaded successfully", "chunks": 12}
```

---

### `POST /prompt`
Query the LLM using uploaded documents as context.

- **Content-Type:** `application/json`
- **Body:**
```json
{"query": "Your question here"}
```

**Example response:**
```json
{
  "answer": "Based on the documents...",
  "context": ["chunk 1 text", "chunk 2 text"]
}
```

---

## How chunking works

Text is split on sentence boundaries (`。`, `.`, `!`, `?`) and sentences are grouped into chunks up to `CHUNK_LENGTH` characters. This preserves semantic coherence rather than splitting mid-sentence. Each chunk is embedded independently and stored in ChromaDB with cosine similarity indexing.

---

## Project structure

```
rag_system/
├── main.py            # All application logic and endpoints
├── requirements.txt   # Python dependencies
├── .env               # Environment secrets (not committed)
├── .env.example       # Template for environment variables
└── data/              # Uploaded files are saved here
```

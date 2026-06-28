from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os
import re
import uuid
from io import BytesIO

import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
import uvicorn

load_dotenv()

# -------------------- Configuration --------------------
HF_API_KEY = os.environ.get("HF_API_KEY", "")
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "gemini-2.5-flash")
CHROMA_DB_HOST = os.environ.get("CHROMA_DB_HOST", "localhost")
CHROMA_DB_PORT = int(os.environ.get("CHROMA_DB_PORT", "8000"))
RAG_DATA_DIR = os.environ.get("RAG_DATA_DIR", "./data")
CHUNK_LENGTH = int(os.environ.get("CHUNK_LENGTH", "500"))
SERVER_PORT = int(os.environ.get("SERVER_PORT", "8080"))

os.makedirs(RAG_DATA_DIR, exist_ok=True)

# Use HF_API_KEY to authenticate with HuggingFace Hub for model downloads
if HF_API_KEY:
    os.environ["HUGGINGFACE_HUB_TOKEN"] = HF_API_KEY

# -------------------- Clients --------------------

app = FastAPI(title="RAG System")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

embed_model = SentenceTransformer(EMBED_MODEL_NAME)

chroma_client = chromadb.HttpClient(host=CHROMA_DB_HOST, port=CHROMA_DB_PORT)
collection = chroma_client.get_or_create_collection(
    "rag_documents",
    metadata={"hnsw:space": "cosine"},
)

llm = genai.Client(api_key=GEMINI_API_KEY)


# -------------------- Helpers --------------------

def chunk_text(text: str) -> List[str]:
    """Semantic chunking: group sentences up to CHUNK_LENGTH characters."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and current_len + len(sentence) + 1 > CHUNK_LENGTH:
            chunks.append(" ".join(current))
            current = [sentence]
            current_len = len(sentence)
        else:
            current.append(sentence)
            current_len += len(sentence) + 1

    if current:
        chunks.append(" ".join(current))

    return chunks if chunks else [text]


def extract_text(filename: str, content: bytes) -> str:
    lower = filename.lower()

    if lower.endswith((".txt", ".md")):
        try:
            return content.decode("utf-8")
        except Exception:
            return content.decode("latin-1", errors="ignore")

    if lower.endswith(".pdf"):
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(BytesIO(content))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise HTTPException(status_code=500, detail="PyPDF2 not installed")

    if lower.endswith(".docx"):
        try:
            import docx as docx_lib
            doc = docx_lib.Document(BytesIO(content))
            return "\n".join(p.text for p in doc.paragraphs)
        except ImportError:
            raise HTTPException(status_code=500, detail="python-docx not installed")

    try:
        return content.decode("utf-8")
    except Exception:
        return content.decode("latin-1", errors="ignore")


# -------------------- Endpoints --------------------

@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    total_chunks = 0

    for file in files:
        content = await file.read()
        filename = file.filename or "uploaded_file"
        text = extract_text(filename, content)
        chunks = chunk_text(text)

        if not chunks:
            continue

        embeddings = embed_model.encode(chunks).tolist()
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {"filename": filename, "chunk_index": i}
            for i in range(len(chunks))
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )

        dest = os.path.join(RAG_DATA_DIR, filename)
        with open(dest, "wb") as f:
            f.write(content)

        total_chunks += len(chunks)

    return {"message": "Files uploaded successfully", "chunks": total_chunks}


class PromptRequest(BaseModel):
    query: str


@app.post("/prompt")
async def prompt(payload: PromptRequest):
    doc_count = collection.count()
    if doc_count == 0:
        return {"answer": "No documents uploaded yet. Please upload context files first.", "context": []}

    query_embedding = embed_model.encode([payload.query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(5, doc_count),
    )

    docs: List[str] = results.get("documents", [[]])[0]

    if not docs:
        return {"answer": "No relevant context found.", "context": []}

    context_block = "\n\n".join(docs)
    llm_prompt = (
        f"Context:\n{context_block}\n\n"
        f"Question: {payload.query}\n\n"
        "Based on the context provided above, generate a succinct answer to the question."
    )

    response = llm.models.generate_content(model=LLM_MODEL_NAME, contents=llm_prompt)

    return {"answer": response.text, "context": docs}


@app.get("/health")
async def health():
    return {"message": "Status is OK"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=SERVER_PORT)

"""
FastAPI REST API for the Document Intelligence RAG System.
Endpoints: ingest, ask, search, health, clear-memory
Author: Adekola Olagunju
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from typing import Optional
from pathlib import Path
import shutil
import logging

from src.rag_pipeline import DocumentIntelligenceSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document Intelligence API",
    description="RAG-powered document Q&A — LangChain + Azure OpenAI + FAISS + sentence-transformers",
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

rag: Optional[DocumentIntelligenceSystem] = None

@app.on_event("startup")
async def startup():
    global rag
    rag = DocumentIntelligenceSystem()
    try:
        rag.load_index()
        logger.info("Existing FAISS index loaded on startup.")
    except Exception:
        logger.info("No existing index found — ready to ingest documents.")


class AskRequest(BaseModel):
    question: str

    @validator("question")
    def question_not_empty(cls, v):
        if not v.strip():
            raise ValueError("Question cannot be empty")
        return v.strip()

class SearchRequest(BaseModel):
    query: str
    k: int = 5

class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]
    num_sources: int

class IngestResponse(BaseModel):
    message: str
    chunks_indexed: int

class SearchResponse(BaseModel):
    query: str
    results: list[dict]


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(docs_path: str = "data/documents"):
    """Ingest documents from a directory, build FAISS index."""
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG system not initialised")
    try:
        n_chunks = rag.ingest_documents(docs_path)
        return IngestResponse(
            message=f"Successfully indexed documents from {docs_path}",
            chunks_indexed=n_chunks,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or text file for ingestion."""
    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported")

    upload_path = Path("data/documents") / file.filename
    upload_path.parent.mkdir(parents=True, exist_ok=True)

    with open(upload_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    return {"message": f"File {file.filename} uploaded. Call /ingest to index it."}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """Ask a question — returns grounded answer with source citations."""
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG system not initialised")
    try:
        result = rag.ask(request.question)
        return AskResponse(**result)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Error answering question: {e}")
        raise HTTPException(status_code=500, detail="Error generating answer")


@app.post("/search", response_model=SearchResponse)
async def semantic_search(request: SearchRequest):
    """Semantic similarity search without LLM generation — fast retrieval."""
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG system not initialised")
    try:
        results = rag.similarity_search(request.query, k=request.k)
        return SearchResponse(query=request.query, results=results)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/clear-memory")
async def clear_memory():
    """Clear conversation history."""
    if rag:
        rag.clear_memory()
    return {"message": "Conversation memory cleared"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "index_loaded": rag is not None and rag.vectorstore is not None,
        "version": "1.0.0",
    }

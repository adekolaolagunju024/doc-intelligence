# Document Intelligence — RAG Q&A System

**Production RAG pipeline — LangChain + Azure OpenAI GPT-4 + FAISS vector search + sentence-transformers.**

[![CI](https://github.com/adekolaolagunju024/doc-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/adekolaolagunju024/doc-intelligence/actions)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)

## Architecture

```
Documents (PDF / TXT)
        │
        ▼
Document Loader (PyPDF / TextLoader)
        │
        ▼
Recursive Text Splitter
(chunk_size=1000, overlap=200)
        │
        ▼
Sentence-Transformers Embeddings
(all-MiniLM-L6-v2, cosine normalised)
        │
        ▼
FAISS Vector Store ──────────────────────────────┐
(similarity search, kNN retrieval)               │
        │                                        │
        ▼                                        │
 Query Embedding                         Top-K chunks retrieved
        │                                        │
        └────────────────┬────────────────────────┘
                         │
                         ▼
              Azure OpenAI GPT-4
        (Conversational Retrieval Chain)
        (LangChain memory: last 5 turns)
                         │
                         ▼
          Grounded Answer + Source Citations
                         │
                         ▼
            FastAPI REST endpoint (/ask)
                         │
                         ▼
            Docker container deployment
```

## Performance

| Metric | Result |
|--------|--------|
| Recall@10 vs BM25 keyword | **+34% improvement** |
| Embedding model | all-MiniLM-L6-v2 (384-dim) |
| Chunk strategy | Recursive, 1000 tokens, 200 overlap |
| LLM | Azure OpenAI GPT-4 (temp=0, grounded) |
| Response latency | ~2–4s (depending on retrieved chunks) |

## Quick Start

```bash
git clone https://github.com/adekolaolagunju024/doc-intelligence
cd doc-intelligence

# Install dependencies
pip install -r requirements.txt

# Configure Azure OpenAI (copy and edit)
cp .env.example .env

# Add your documents
mkdir -p data/documents
cp your_docs/*.pdf data/documents/

# Start the API
uvicorn api:app --reload --port 8002
# Docs at http://localhost:8002/docs
```

## Environment Variables

```bash
# .env
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT=gpt-4
```

## API Usage

```bash
# 1. Ingest documents
curl -X POST http://localhost:8002/ingest

# 2. Ask a question
curl -X POST http://localhost:8002/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings in section 3?"}'

# Response
{
  "question": "What are the key findings in section 3?",
  "answer": "Based on the documents, section 3 outlines three key findings: [grounded answer]",
  "sources": [
    {"source": "report.pdf", "page": 12, "snippet": "...relevant text excerpt..."}
  ],
  "num_sources": 2
}

# 3. Semantic search (no LLM — pure retrieval)
curl -X POST http://localhost:8002/search \
  -H "Content-Type: application/json" \
  -d '{"query": "financial risk methodology", "k": 5}'

# 4. Upload a document
curl -X POST http://localhost:8002/upload -F "file=@report.pdf"
```

## Docker

```bash
docker build -t doc-intelligence .
docker run -p 8002:8002 \
  -e AZURE_OPENAI_ENDPOINT=$AZURE_OPENAI_ENDPOINT \
  -e AZURE_OPENAI_API_KEY=$AZURE_OPENAI_API_KEY \
  doc-intelligence
```

## Project Structure

```
doc-intelligence/
├── src/
│   └── rag_pipeline.py        # DocumentIntelligenceSystem class
├── data/
│   └── documents/             # Place PDFs/TXT here
├── tests/
│   └── test_rag.py            # pytest tests
├── api.py                     # FastAPI endpoints
├── Dockerfile                 # Multi-stage production build
├── requirements.txt
├── .env.example
└── .github/workflows/ci.yml
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Store | FAISS (CPU, cosine similarity) |
| LLM | Azure OpenAI GPT-4 |
| Framework | LangChain (ConversationalRetrievalChain) |
| Memory | LangChain ConversationBufferWindowMemory (k=5) |
| API | FastAPI + Uvicorn |
| Containerisation | Docker (multi-stage) |
| CI/CD | GitHub Actions + Trivy |

---

*Built by Adekola Olagunju — MSc Computer Science (Distinction), Ulster University 2025*
*MSc project: this architecture achieved 34% recall@10 improvement over BM25 on a multi-thousand document corpus.*

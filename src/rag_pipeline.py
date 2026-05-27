"""
RAG Document Intelligence System
Stack: LangChain + Azure OpenAI GPT-4 + FAISS + sentence-transformers
Author: Adekola Olagunju
"""

import os
import hashlib
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
import logging

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import AzureChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a precise document intelligence assistant.
Answer questions based ONLY on the provided context documents.
If the answer is not in the documents, say "I cannot find this in the provided documents."
Always cite the source document and page number when available.

Context: {context}
Chat history: {chat_history}
Question: {question}

Provide a clear, factual answer with citations."""


class DocumentIntelligenceSystem:
    """
    RAG (Retrieval-Augmented Generation) pipeline for document Q&A.
    Uses sentence-transformers for embeddings, FAISS for vector search,
    and Azure OpenAI GPT-4 for answer generation.
    """

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        retriever_k: int = 4,
        index_path: str = "data/faiss_index",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retriever_k = retriever_k
        self.index_path = index_path

        logger.info(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.llm = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
            api_version="2024-02-01",
            temperature=0.0,
            max_tokens=1000,
        )

        self.vectorstore: Optional[FAISS] = None
        self.chain: Optional[ConversationalRetrievalChain] = None
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            output_key="answer",
            return_messages=True,
            k=5,
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def ingest_documents(self, docs_path: str = "data/documents") -> int:
        """Load, chunk, embed, and index documents from a directory."""
        path = Path(docs_path)
        if not path.exists():
            raise FileNotFoundError(f"Documents path not found: {docs_path}")

        logger.info(f"Loading documents from {docs_path}...")
        documents = []

        # Load PDFs
        pdf_files = list(path.glob("**/*.pdf"))
        for pdf_file in pdf_files:
            loader = PyPDFLoader(str(pdf_file))
            documents.extend(loader.load())
            logger.info(f"  Loaded PDF: {pdf_file.name}")

        # Load text files
        txt_files = list(path.glob("**/*.txt"))
        for txt_file in txt_files:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            documents.extend(loader.load())
            logger.info(f"  Loaded TXT: {txt_file.name}")

        if not documents:
            raise ValueError(f"No documents found in {docs_path}")

        logger.info(f"Loaded {len(documents)} document pages/sections")

        # Chunk documents
        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks (size={self.chunk_size}, overlap={self.chunk_overlap})")

        # Build FAISS vector store
        logger.info("Building FAISS index...")
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)

        # Save index
        Path(self.index_path).parent.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(self.index_path)
        logger.info(f"FAISS index saved to {self.index_path}")

        self._build_chain()
        return len(chunks)

    def load_index(self, index_path: Optional[str] = None) -> None:
        """Load a previously saved FAISS index."""
        path = index_path or self.index_path
        logger.info(f"Loading FAISS index from {path}...")
        self.vectorstore = FAISS.load_local(
            path, self.embeddings, allow_dangerous_deserialization=True
        )
        self._build_chain()
        logger.info("Index loaded successfully.")

    def _build_chain(self) -> None:
        """Build the LangChain conversational retrieval chain."""
        if self.vectorstore is None:
            raise RuntimeError("No vectorstore loaded. Call ingest_documents() first.")

        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.retriever_k},
        )

        prompt = PromptTemplate(
            input_variables=["context", "chat_history", "question"],
            template=SYSTEM_PROMPT,
        )

        self.chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": prompt},
        )
        logger.info("Conversational retrieval chain built.")

    def ask(self, question: str) -> dict:
        """Ask a question and get a grounded answer with citations."""
        if self.chain is None:
            raise RuntimeError("System not initialised. Ingest documents or load an index first.")

        logger.info(f"Question: {question}")
        result = self.chain.invoke({"question": question})

        sources = []
        for doc in result.get("source_documents", []):
            source = {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "snippet": doc.page_content[:200] + "...",
            }
            if source not in sources:
                sources.append(source)

        return {
            "question": question,
            "answer": result["answer"],
            "sources": sources,
            "num_sources": len(sources),
        }

    def similarity_search(self, query: str, k: int = 5) -> list[dict]:
        """Direct semantic similarity search without LLM generation."""
        if self.vectorstore is None:
            raise RuntimeError("No vectorstore loaded.")

        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=k)
        return [
            {
                "content": doc.page_content[:300],
                "score": float(score),
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "N/A"),
            }
            for doc, score in docs_with_scores
        ]

    def clear_memory(self) -> None:
        """Reset conversation memory."""
        self.memory.clear()
        logger.info("Conversation memory cleared.")

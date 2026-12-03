# Multi-Document Hybrid RAG Assistant

A local-first Retrieval-Augmented Generation (RAG) app built to query RBI regulatory documents (KYC and Digital Payment Master Directions) with accurate, point-by-point answers.

Standard semantic vector search often misses exact form names, section numbers, and regulatory terms in dense legal PDFs. To solve this, the pipeline combines dense embeddings with BM25 keyword search in Qdrant, reranks candidates with a Cross-Encoder, and uses Gemini to generate clean responses.

## Tech Stack
- **Language:** Python 3.12
- **PDF Parsing:** PyMuPDF (`fitz`)
- **Vector Database:** Qdrant (local disk storage)
- **Embeddings:** FastEmbed (`BAAI/bge-small-en-v1.5` for dense vectors + `Qdrant/bm25` for sparse keyword vectors)
- **Reranker:** Sentence-Transformers Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **LLM:** Google GenAI SDK (`gemini-3.5-flash-lite`)
- **Backend & UI:** FastAPI, Uvicorn, Streamlit

## Project Structure

```text
hybrid-rag-project/
├── data/               # RBI Master Direction PDFs (KYC & Digital Payments)
├── ingest.py           # Extracts text page-by-page, chunks text, and indexes vectors in Qdrant
├── rag_engine.py       # Runs hybrid search (RRF), cross-encoder reranking, and LLM generation
├── api.py              # FastAPI REST API exposing GET / and POST /ask
├── ui.py               # Minimal conversational Streamlit chat interface
├── evaluate.py         # Retrieval hit-rate benchmark comparing dense vs. hybrid + reranker
├── requirements.txt    # Core project dependencies
└── .gitignore          # Excludes .env, .venv/, and local qdrant_db
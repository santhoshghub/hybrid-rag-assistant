# Hybrid RAG Assistant

A local RAG app I built to search and ask questions across RBI PDF documents (KYC and Digital Payments master directions).

Standard vector search wasn't picking up exact form numbers and clauses properly, so I used Qdrant hybrid search (dense embeddings + BM25) along with a cross-encoder reranker before passing the top chunks to Gemini.

## Stack
- Python, FastAPI, Streamlit
- Qdrant (local storage) + FastEmbed (`bge-small-en-v1.5` & `bm25`)
- Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)
- Gemini API (`gemini-3.5-flash-lite`)

## Setup

Create a virtual environment and install dependencies:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
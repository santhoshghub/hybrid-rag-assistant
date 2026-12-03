import time
from fastapi import FastAPI
from pydantic import BaseModel
from rag_engine import ask_question

app = FastAPI(
    title="RBI Compliance Hybrid RAG API",
    description="Multi-document hybrid search (Dense + BM25) with Cross-Encoder reranking and strict page citations."
)

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def health_check():
    return {"status": "running", "message": "Hybrid RAG API is active"}

@app.post("/ask")
def ask_endpoint(request: QuestionRequest):
    start_time = time.time()
    result = ask_question(request.question)
    latency_ms = round((time.time() - start_time) * 1000, 2)
    
    return {
        "question": request.question,
        "answer": result["answer"],
        "sources": result["sources"],
        "latency_ms": latency_ms
    }
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding
from sentence_transformers import CrossEncoder
from google import genai

load_dotenv()

# Initialize models and database
client = QdrantClient(path="./qdrant_db")
COLLECTION_NAME = "my_documents"

dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def ask_question(question: str):
    # Step A: Convert the user's question into Dense & Sparse vectors
    q_dense = list(dense_model.embed([question]))[0].tolist()
    q_sparse = list(sparse_model.embed([question]))[0].as_object()

    # Step B: Hybrid Search (fetch top 15 candidates combining meaning + keywords)
    search_results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=q_dense, using="dense", limit=15),
            models.Prefetch(query=q_sparse, using="sparse", limit=15),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=15
    ).points

    candidates = [hit.payload for hit in search_results]
    if not candidates:
        return {"answer": "No documents found.", "sources": []}

    # Step C: Rerank the 15 candidates using Cross-Encoder and keep top 4
    pairs = [[question, item["text"]] for item in candidates]
    scores = reranker.predict(pairs)
    
    # Sort candidates from highest score to lowest
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    top_4 = [item for _, item in ranked[:4]]

    # Step D: Format context with clear source tags for the LLM
    context_blocks = []
    for item in top_4:
        context_blocks.append(f"Source: {item['source']} | Page: {item['page']}\nContent: {item['text']}")
    context_text = "\n\n---\n\n".join(context_blocks)

    # Step E: Ask Gemini with strict grounding rules
    prompt = f"""You are a precise document assistant. Answer the question using ONLY the context provided below.
Rules:
1. Cite the source file and page number after every fact like this: [filename.pdf, Page X].
2. If the answer is not present in the context, reply ONLY with: "I cannot find this information in the provided documents."
3. Do not guess or use outside knowledge.
4. Do not include file names, page numbers, or citation tags in your response—just give a clean, well-formatted answer.

Context:
{context_text}

Question: {question}
Answer:"""

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return {
        "answer": response.text,
        "sources": [{"source": c["source"], "page": c["page"], "snippet": c["text"][:150] + "..."} for c in top_4]
    }

# Quick terminal test
if __name__ == "__main__":
    result = ask_question("Summarize the main rules or topics in these documents.")
    print("\nANSWER:\n", result["answer"])
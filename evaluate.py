from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding
from sentence_transformers import CrossEncoder

client = QdrantClient(path="./qdrant_db")
COLLECTION_NAME = "my_documents"

dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 10 Domain-Specific Test Questions (KYC + Digital Payments)
test_cases = [
    {"question": "What documents are required for a partnership firm account?", "expected_keyword": "partnership deed"},
    {"question": "What documents are required for opening a trust account?", "expected_keyword": "trust deed"},
    {"question": "How are Foreign Portfolio Investors (FPI) accounts opened?", "expected_keyword": "Annex IV"},
    {"question": "What is Form No. 60 used for in KYC?", "expected_keyword": "Form No.60"},
    {"question": "What are the rules for Video-based Customer Identification Process V-CIP?", "expected_keyword": "V-CIP"},
    {"question": "What documents establish the legal existence of a juridical person?", "expected_keyword": "paragraph 16"},
    {"question": "What are the requirements for Central KYC Records Registry CKYCR?", "expected_keyword": "CKYCR"},
    {"question": "What are the rules for periodic updation of KYC?", "expected_keyword": "periodic updation"},
    {"question": "What are the directions for card-based digital payment transactions?", "expected_keyword": "card"},
    {"question": "What are the rules regarding Beneficial Owner identification?", "expected_keyword": "Beneficial Owner"},
]

def get_dense_top3(question):
    q_dense = list(dense_model.embed([question]))[0].tolist()
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_dense,
        using="dense",
        limit=3
    ).points
    return [h.payload["text"].lower() for h in hits]

def get_hybrid_reranked_top3(question):
    q_dense = list(dense_model.embed([question]))[0].tolist()
    q_sparse = list(sparse_model.embed([question]))[0].as_object()
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=q_dense, using="dense", limit=15),
            models.Prefetch(query=q_sparse, using="sparse", limit=15),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=15
    ).points
    candidates = [h.payload["text"] for h in hits]
    scores = reranker.predict([[question, c] for c in candidates])
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [text.lower() for _, text in ranked[:3]]

dense_hits = 0
hybrid_hits = 0

for tc in test_cases:
    kw = tc["expected_keyword"].lower()
    if any(kw in chunk for chunk in get_dense_top3(tc["question"])):
        dense_hits += 1
    if any(kw in chunk for chunk in get_hybrid_reranked_top3(tc["question"])):
        hybrid_hits += 1

total = len(test_cases)
print("\n--- RETRIEVAL BENCHMARK RESULTS ---")
print(f"Baseline (Dense Vector Only) Top-3 Hit Rate : {dense_hits}/{total} ({(dense_hits/total)*100:.1f}%)")
print(f"Upgraded (Hybrid + Reranker) Top-3 Hit Rate : {hybrid_hits}/{total} ({(hybrid_hits/total)*100:.1f}%)")
client.close()
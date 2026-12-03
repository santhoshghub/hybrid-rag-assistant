import os
import fitz  # PyMuPDF
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding

# 1. Connect to local Qdrant database (saves directly to a folder on your PC)
client = QdrantClient(path="./qdrant_db")
COLLECTION_NAME = "my_documents"

# 2. Load the two embedding models (downloads once, then runs offline on your CPU)
dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

# 3. Create a collection configured for Hybrid Search (Dense + Sparse)
if client.collection_exists(COLLECTION_NAME):
    client.delete_collection(COLLECTION_NAME)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config={
        "dense": models.VectorParams(size=384, distance=models.Distance.COSINE)
    },
    sparse_vectors_config={
        "sparse": models.SparseVectorParams()
    }
)

def chunk_text(text, chunk_size=600, overlap=100):
    """Chops long text into smaller overlapping pieces so context isn't cut in half."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# 4. Read every PDF in the 'data' folder
documents = []
metadata_list = []

for filename in os.listdir("data"):
    if filename.endswith(".pdf"):
        filepath = os.path.join("data", filename)
        pdf = fitz.open(filepath)
        for page_num in range(len(pdf)):
            text = pdf[page_num].get_text().strip()
            if not text:
                continue
            for chunk in chunk_text(text):
                documents.append(chunk)
                metadata_list.append({
                    "source": filename,
                    "page": page_num + 1,
                    "text": chunk
                })

print(f"Total chunks created: {len(documents)}. Generating embeddings...")

# 5. Convert all chunks into Dense and Sparse vectors
dense_embeddings = list(dense_model.embed(documents))
sparse_embeddings = list(sparse_model.embed(documents))

# 6. Upload everything into Qdrant
points = []
for idx, (dense_vec, sparse_vec, meta) in enumerate(zip(dense_embeddings, sparse_embeddings, metadata_list)):
    points.append(
        models.PointStruct(
            id=idx,
            vector={
                "dense": dense_vec.tolist(),
                "sparse": sparse_vec.as_object()
            },
            payload=meta
        )
    )

client.upsert(collection_name=COLLECTION_NAME, points=points)
print("Done! All PDFs are indexed and ready for search.")
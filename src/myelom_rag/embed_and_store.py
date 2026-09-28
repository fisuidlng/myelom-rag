import json
import shutil
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"
QDRANT_PATH = PROJECT_ROOT / "data" / "qdrant"  # lokální embedded úložiště, žádný server netřeba
COLLECTION_NAME = "myelom_rag"
MODEL_NAME = "intfloat/multilingual-e5-small"  # menší model, vhodné pro 4GB RAM

CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

# Skript indexuje vždy celé data/chunks, takže je to plná přestavba indexu.
# Úložiště se maže na úrovni adresáře: samotné delete_collection() v embedded
# módu přetrvávající body na disku nezahodilo a po zmenšení korpusu (dedup)
# v indexu zůstaly body s chunk_id, které už v data/chunks nejsou — retrieval
# je vracel a dohledání textu podle chunk_id pak padalo na KeyError.
if QDRANT_PATH.exists():
    print(f"Mažu předchozí index v {QDRANT_PATH} (plná přestavba)...")
    shutil.rmtree(QDRANT_PATH)
QDRANT_PATH.mkdir(parents=True, exist_ok=True)

print("Načítám embedding model (může trvat pár minut při prvním spuštění)...")
model = SentenceTransformer(MODEL_NAME)
vector_size = model.get_embedding_dimension()
if vector_size is None:
    raise RuntimeError("Nepodařilo se zjistit dimenzi embedding modelu")
print(f"Model načten, dimenze vektoru: {vector_size}")

client = QdrantClient(path=str(QDRANT_PATH))

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
)

point_id = 0
for chunks_file in CHUNKS_DIR.glob("*_chunks.json"):
    print(f"Zpracovávám: {chunks_file.name}")
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))

    texts = [f"passage: {c['text']}" for c in chunks]
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True,
        batch_size=1,
    )

    points = []
    for chunk, embedding in zip(chunks, embeddings):
        points.append(
            PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload={
                    "text": chunk["text"],
                    "source_document": chunk["source_document"],
                    "headings": chunk.get("headings", []),
                    "chunk_id": chunk["id"],
                },
            )
        )
        point_id += 1

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"  → {len(points)} bodů uloženo")

print(f"Hotovo. Celkem uloženo {point_id} bodů do kolekce '{COLLECTION_NAME}'.")
client.close()

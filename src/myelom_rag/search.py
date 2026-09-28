import json
import re
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()

CHUNKS_DIR = Path("data/chunks")
QDRANT_PATH = Path("data/qdrant")
COLLECTION_NAME = "myelom_rag"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

TOP_K_DENSE = 20
TOP_K_BM25 = 20
TOP_K_RRF = 20
TOP_K_FINAL = 5
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def load_all_chunks() -> list[dict]:
    all_chunks = []
    for chunks_file in CHUNKS_DIR.glob("*_chunks.json"):
        chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
        all_chunks.extend(chunks)
    return all_chunks


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Sloučí libovolný počet žebříčků do jednoho RRF skóre."""
    scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, chunk_id in enumerate(ranked_ids):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
    return scores


def normalize(scores) -> np.ndarray:
    """Min-max normalizace na rozsah 0-1, aby šla skóre z různých volání porovnávat."""
    arr = np.array(scores, dtype=float)
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)


def translate_query(gemini_client: genai.Client, query: str) -> str:
    """Přeloží dotaz do angličtiny (nebo vrátí beze změny, pokud už anglický je)."""
    prompt = (
        "Translate the following medical question into English. "
        "If it is already in English, return it unchanged. "
        "Return ONLY the translated question, nothing else.\n\n"
        f"Question: {query}"
    )
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    if response.text is None:
        finish_reason = response.candidates[0].finish_reason if response.candidates else "unknown"
        raise RuntimeError(
            f"Gemini nevrátil žádný text pro dotaz (finish_reason={finish_reason}). "
            f"Dotaz: {query!r}"
        )
    return response.text.strip()


def dense_search(client, embed_model, query: str, top_k: int) -> list[str]:
    query_vector = embed_model.encode(f"query: {query}", normalize_embeddings=True)
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=top_k,
    ).points
    return [point.payload["chunk_id"] for point in results if point.payload is not None]


def bm25_search(bm25, all_chunks, query: str, top_k: int) -> list[str]:
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [all_chunks[i]["id"] for i in ranked_indices]


def main():
    print("Načítám chunky pro BM25 index...")
    all_chunks = load_all_chunks()
    chunk_by_id = {c["id"]: c for c in all_chunks}
    print(f"Celkem chunků: {len(all_chunks)}")

    print("Sestavuji BM25 index...")
    tokenized_corpus = [tokenize(c["text"]) for c in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    print("Načítám embedding model...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    print("Načítám reranker model...")
    reranker = CrossEncoder(RERANKER_MODEL)

    print("Připojuji se ke Qdrant (embedded)...")
    client = QdrantClient(path=str(QDRANT_PATH))

    print("Připojuji se ke Gemini API...")
    gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    query_cs = "jaká je délka léčby u pacientů s MRD negativitou"
    print(f"\nPůvodní dotaz (CS): {query_cs}")

    query_en = translate_query(gemini_client, query_cs)
    print(f"Rozšířený dotaz (EN): {query_en}\n")

    dense_ids_cs = dense_search(client, embed_model, query_cs, TOP_K_DENSE)
    dense_ids_en = dense_search(client, embed_model, query_en, TOP_K_DENSE)
    bm25_ids_cs = bm25_search(bm25, all_chunks, query_cs, TOP_K_BM25)
    bm25_ids_en = bm25_search(bm25, all_chunks, query_en, TOP_K_BM25)

    fused_scores = reciprocal_rank_fusion([dense_ids_cs, dense_ids_en, bm25_ids_cs, bm25_ids_en])
    rrf_candidate_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)[:TOP_K_RRF]

    print(f"=== Top {TOP_K_RRF} kandidátů po RRF (oba jazyky, před rerankingem) ===")
    for rank, chunk_id in enumerate(rrf_candidate_ids[:5], start=1):
        preview = chunk_by_id[chunk_id]["text"][:100].replace("\n", " ")
        print(f"{rank}. [{chunk_id}] {preview}...")
    candidate_texts = [chunk_by_id[cid]["text"] for cid in rrf_candidate_ids]
    rerank_scores_cs = reranker.predict([(query_cs, text) for text in candidate_texts])
    rerank_scores_en = reranker.predict([(query_en, text) for text in candidate_texts])

    rerank_scores_cs_norm = normalize(rerank_scores_cs)
    rerank_scores_en_norm = normalize(rerank_scores_en)

    combined_scores = [
        max(score_cs, score_en)
        for score_cs, score_en in zip(rerank_scores_cs_norm, rerank_scores_en_norm)
    ]

    reranked = sorted(
        zip(rrf_candidate_ids, combined_scores),
        key=lambda pair: pair[1],
        reverse=True,
    )[:TOP_K_FINAL]

    print(f"\n=== Top {TOP_K_FINAL} výsledků PO KOMBINOVANÉM rerankingu (CS+EN, normalizováno) ===\n")
    for rank, (chunk_id, score) in enumerate(reranked, start=1):
        chunk = chunk_by_id[chunk_id]
        preview = chunk["text"][:200].replace("\n", " ")
        print(f"{rank}. [{chunk_id}] (normalizované skóre: {score:.4f})")
        print(f"   {preview}...\n")

    client.close()


if __name__ == "__main__":
    main()
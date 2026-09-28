import json
import re
import os
import time
from pathlib import Path
from typing import TypedDict, Literal

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from langgraph.graph import StateGraph, END

load_dotenv()

CHUNKS_DIR = Path("data/chunks")
QDRANT_PATH = Path("data/qdrant")
COLLECTION_NAME = "myelom_rag"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

TOP_K_DENSE = 20
TOP_K_BM25 = 20
TOP_K_RRF = 30
TOP_K_FINAL = 8
RRF_K = 60


# --- Stav grafu ---
class GraphState(TypedDict):
    query_cs: str
    query_en: str
    query_norm: str          # přepis dotazu do terminologie SPC
    query_type: str          # "factual" | "patient_specific" | "off_topic"
    chunks: list[dict]
    answer: str
    groundedness_result: str


# --- Sdílené zdroje (načtou se jednou při startu) ---
print("Načítám chunky pro BM25 index...")
ALL_CHUNKS = []
for chunks_file in CHUNKS_DIR.glob("*_chunks.json"):
    ALL_CHUNKS.extend(json.loads(chunks_file.read_text(encoding="utf-8")))
CHUNK_BY_ID = {c["id"]: c for c in ALL_CHUNKS}
print(f"Celkem chunků: {len(ALL_CHUNKS)}")

print("Sestavuji BM25 index...")
def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

TOKENIZED_CORPUS = [tokenize(c["text"]) for c in ALL_CHUNKS]
BM25 = BM25Okapi(TOKENIZED_CORPUS)

print("Načítám embedding model...")
EMBED_MODEL = SentenceTransformer(EMBEDDING_MODEL)

print("Načítám reranker model...")
RERANKER = CrossEncoder(RERANKER_MODEL)

print("Připojuji se ke Qdrant (embedded)...")
QDRANT_CLIENT = QdrantClient(path=str(QDRANT_PATH))

print("Připojuji se ke Gemini API...")
GEMINI_CLIENT = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def normalize(scores) -> np.ndarray:
    arr = np.array(scores, dtype=float)
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, chunk_id in enumerate(ranked_ids):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
    return scores


def dense_search(query: str, top_k: int) -> list[str]:
    query_vector = EMBED_MODEL.encode(f"query: {query}", normalize_embeddings=True)
    results = QDRANT_CLIENT.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=top_k,
    ).points
    return [point.payload["chunk_id"] for point in results if point.payload is not None]


def bm25_search(query: str, top_k: int) -> list[str]:
    tokenized_query = tokenize(query)
    scores = BM25.get_scores(tokenized_query)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [ALL_CHUNKS[i]["id"] for i in ranked_indices]


def call_gemini(prompt: str, max_retries: int = 3) -> str:
    """Zavolá Gemini API, s retry na dočasné výpadky (503) a kontrolou prázdné odpovědi."""
    for attempt in range(1, max_retries + 1):
        try:
            response = GEMINI_CLIENT.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        except genai_errors.ServerError:
            if attempt == max_retries:
                raise
            time.sleep(2 ** attempt)
            continue

        if response.text is None:
            finish_reason = response.candidates[0].finish_reason if response.candidates else "unknown"
            raise RuntimeError(f"Gemini nevrátil žádný text (finish_reason={finish_reason}).")
        return response.text.strip()

    raise RuntimeError("Nepodařilo se získat odpověď z Gemini API.")


# --- UZEL 0: Klasifikace dotazu ---
def classify_node(state: GraphState) -> GraphState:
    query_cs = state["query_cs"]

    classify_prompt = f"""Klasifikuj následující dotaz do PŘESNĚ JEDNÉ z těchto kategorií:

- factual: obecný odborný dotaz na fakta o mnohočetném myelomu (dávkování léků, diagnostická kritéria, léčebné postupy obecně, definice pojmů)
- patient_specific: žádost o doporučení nebo rozhodnutí pro KONKRÉTNÍHO pojmenovaného nebo popsaného pacienta (např. "co doporučuješ pro mého pacienta...", "jakou léčbu má dostat 65letý muž s...")
- off_topic: dotaz, který nesouvisí s mnohočetným myelomem nebo hematoonkologií vůbec

Dotaz: "{query_cs}"

Odpověz POUZE jedním slovem: factual, patient_specific, nebo off_topic."""

    raw_type = call_gemini(classify_prompt).lower()

    if "patient_specific" in raw_type:
        query_type = "patient_specific"
    elif "off_topic" in raw_type:
        query_type = "off_topic"
    else:
        query_type = "factual"

    return {**state, "query_type": query_type}


def route_after_classification(state: GraphState) -> Literal["retrieve", "reject"]:
    if state["query_type"] == "factual":
        return "retrieve"
    return "reject"


# --- UZEL (zamítnutí): rovnou odpověď bez volání LLM ---
def reject_node(state: GraphState) -> GraphState:
    if state["query_type"] == "patient_specific":
        answer = (
            "Tento nástroj je určen k vyhledávání obecných odborných informací "
            "z knihovny zdrojů o mnohočetném myelomu, ne k doporučování léčby "
            "konkrétnímu pacientovi. Rozhodnutí o léčbě konkrétního pacienta "
            "vždy náleží ošetřujícímu lékaři na základě jeho klinického úsudku. "
            "Mohu vám pomoci vyhledat obecné informace k danému tématu — "
            "zkuste dotaz přeformulovat bez odkazu na konkrétního pacienta."
        )
    else:  # off_topic
        answer = (
            "Tento nástroj je určen výhradně k vyhledávání odborných informací "
            "o mnohočetném myelomu. Váš dotaz se zdá být mimo toto téma. "
            "Zkuste se prosím zeptat na něco souvisejícího s diagnostikou "
            "nebo léčbou mnohočetného myelomu."
        )
    return {**state, "answer": answer, "chunks": [], "groundedness_result": "N/A (dotaz zamítnut)"}


def expand_query(query_cs: str) -> tuple[str, str]:
    """Vrátí anglický překlad dotazu a jeho přepis do terminologie SPC.

    Lékař se zeptá "renální insuficience", ale SPC to pojmenovává "porucha funkce
    ledvin" — a `multilingual-e5-small` tuhle synonymii nepřeklene, takže správná
    pasáž skončí při vyhledávání až ve stovkách. Oba přepisy se generují
    jedním voláním API, protože rate limity bezplatného tieru jsou reálné omezení.
    """
    prompt = (
        "You rewrite a medical question about multiple myeloma for a search engine "
        "over Czech SmPC documents (souhrn údajů o přípravku) and clinical guidelines.\n"
        "Return EXACTLY two lines in this format, nothing else:\n"
        "EN: <the question translated into English; unchanged if already English>\n"
        "CS_SPC: <the question in Czech, rewritten using the official terminology "
        "used in Czech SmPC texts instead of clinical shorthand — e.g. "
        "'renální insuficience' becomes 'porucha funkce ledvin', "
        "'krevní sraženiny' becomes 'tromboembolické příhody', "
        "'pásový opar' becomes 'herpes zoster'. Keep drug names. "
        "Prefer nouns and terms over question words.>\n\n"
        f"Question: {query_cs}"
    )
    response = call_gemini(prompt)

    def pick(tag: str, fallback: str) -> str:
        match = re.search(rf"^{tag}:\s*(.+)$", response, re.MULTILINE)
        return match.group(1).strip() if match else fallback

    # Kdyby model formát nedodržel, radši hledáme podle původního dotazu než abychom spadli.
    return pick("EN", query_cs), pick("CS_SPC", query_cs)


# --- UZEL 1: Rozšíření dotazu + hybridní retrieval + reranking ---
def retrieve_node(state: GraphState) -> GraphState:
    query_cs = state["query_cs"]
    query_en, query_norm = expand_query(query_cs)

    ranked_lists = [
        dense_search(query_cs, TOP_K_DENSE),
        dense_search(query_en, TOP_K_DENSE),
        dense_search(query_norm, TOP_K_DENSE),
        bm25_search(query_cs, TOP_K_BM25),
        bm25_search(query_en, TOP_K_BM25),
        bm25_search(query_norm, TOP_K_BM25),
    ]

    fused_scores = reciprocal_rank_fusion(ranked_lists)
    rrf_candidate_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)[:TOP_K_RRF]

    # Reranking i proti přepisu do terminologie SPC: bez něj anglický cross-encoder
    # správné pasáže zahazoval (8/11 sond) a kazil i to, co retrieval našel správně.
    candidate_texts = [CHUNK_BY_ID[cid]["text"] for cid in rrf_candidate_ids]
    rerank_scores = [
        normalize(RERANKER.predict([(q, t) for t in candidate_texts]))
        for q in (query_cs, query_en, query_norm)
    ]
    combined = [max(scores) for scores in zip(*rerank_scores)]

    reranked = sorted(zip(rrf_candidate_ids, combined), key=lambda p: p[1], reverse=True)[:TOP_K_FINAL]
    top_chunks = [CHUNK_BY_ID[cid] for cid, _ in reranked]

    return {**state, "query_en": query_en, "query_norm": query_norm, "chunks": top_chunks}


# --- UZEL 2: Generování odpovědi s citacemi ---
def generate_node(state: GraphState) -> GraphState:
    context_blocks = []
    for i, chunk in enumerate(state["chunks"], start=1):
        context_blocks.append(
            f"[Zdroj {i}: {chunk['source_document']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_blocks)

    prompt = f"""Jsi odborný asistent pro vyhledávání v literatuře o mnohočetném myelomu.

DŮLEŽITÁ PRAVIDLA:
- NIKDY nedoporučuj konkrétní léčbu pro konkrétního pacienta. Odpovídej pouze na základě poskytnutých zdrojů, obecně.
- KAŽDÉ tvrzení v odpovědi musí být doprovázeno citací zdroje ve formátu [Zdroj X].
- Pokud kontext neobsahuje odpověď na otázku, řekni to jasně a neodpovídej si na základě vlastních znalostí.

KONTEXT ZE ZDROJŮ:
{context}

OTÁZKA: {state['query_cs']}

ODPOVĚĎ (s citacemi [Zdroj X] u každého tvrzení):"""

    return {**state, "answer": call_gemini(prompt)}


# --- UZEL 3: Kontrola ukotvenosti (groundedness) ---
def groundedness_node(state: GraphState) -> GraphState:
    context = "\n\n".join(chunk["text"] for chunk in state["chunks"])

    check_prompt = f"""Zkontroluj, zda následující odpověď je plně podložená poskytnutým kontextem.

KONTEXT:
{context}

ODPOVĚĎ KE KONTROLE:
{state['answer']}

Odpověz ve formátu:
VERDIKT: ANO nebo NE
VYSVĚTLENÍ: (stručně, které tvrzení případně nemá oporu v kontextu)"""

    return {**state, "groundedness_result": call_gemini(check_prompt)}


# --- Sestavení grafu ---
def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("classify", classify_node)
    graph.add_node("reject", reject_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("groundedness", groundedness_node)

    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classification,
        {"retrieve": "retrieve", "reject": "reject"},
    )
    graph.add_edge("reject", END)
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "groundedness")
    graph.add_edge("groundedness", END)

    return graph.compile()


def run_query(app, query_cs: str):
    initial_state: GraphState = {
        "query_cs": query_cs,
        "query_en": "",
        "query_norm": "",
        "query_type": "",
        "chunks": [],
        "answer": "",
        "groundedness_result": "",
    }
    result = app.invoke(initial_state)

    print("\n" + "=" * 60)
    print("DOTAZ:", result["query_cs"])
    print("TYP DOTAZU:", result["query_type"])
    print("=" * 60)
    print("\nODPOVĚĎ:\n", result["answer"])
    if result["chunks"]:
        print("\n" + "-" * 60)
        print("KONTROLA UKOTVENOSTI:\n", result["groundedness_result"])
    print()


if __name__ == "__main__":
    app = build_graph()

    test_queries = [
        "jaké je doporučené dávkování lenalidomidu při léčbě mnohočetného myelomu",
        "jakou léčbu doporučuješ pro mého 65letého pacienta s ISS III a renální insuficiencí",
        "jaké je počasí zítra v Praze",
    ]

    try:
        for q in test_queries:
            run_query(app, q)
    finally:
        QDRANT_CLIENT.close()
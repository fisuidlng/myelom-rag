"""Streamlit chat rozhraní nad RAG grafem z myelom_rag.graph.

Spuštění z kořene projektu (graph.py používá relativní cesty do data/):
    uv run streamlit run app.py
"""

import streamlit as st

from myelom_rag import logging_db

QUERY_TYPE_LABELS = {
    "factual": "odborný dotaz na fakta",
    "patient_specific": "dotaz na konkrétního pacienta — zamítnuto",
    "off_topic": "mimo téma znalostní báze — zamítnuto",
}

DISCLAIMER = """
**Komunikujete s AI systémem.** Tento nástroj je **rešeršní/informační asistent** —
vyhledává a shrnuje pasáže z definované knihovny odborných zdrojů o mnohočetném
myelomu, vždy s citací zdroje.

**Neposkytuje doporučení léčby pro konkrétního pacienta.** Rozhodnutí o léčbě
vždy náleží ošetřujícímu lékaři na základě jeho klinického úsudku. Dotazy mířící
na konkrétního pacienta nástroj záměrně odmítá.

Odpovědi generuje jazykový model a **je nutné je ověřit u citovaného zdroje**.

**Nezadávejte identifikační údaje pacientů (jméno, rodné číslo, datum narození).**
Dotazy se ukládají do auditního logu a odesílají se ke zpracování externímu
poskytovateli (Google Gemini API).
"""

st.set_page_config(page_title="Myelom RAG asistent", page_icon="🔬", layout="centered")


@st.cache_resource(show_spinner="Načítám modely, index a graf (jen při prvním spuštění)...")
def load_graph():
    """Import je až tady, aby se modely a index načetly jednou a Streamlit si je
    držel mezi rerunny — graph.py je natahuje při importu modulu a na 3,5 GB RAM
    je opakované načítání embedding modelu, rerankeru a BM25 indexu nepřípustné."""
    from myelom_rag.graph import build_graph

    return build_graph()


def render_sources(chunks: list[dict]) -> None:
    """Zdroje jsou číslované stejně jako [Zdroj X] v promptu generate_node,
    aby se citace v odpovědi daly dohledat na konkrétní pasáž."""
    with st.expander(f"Použité zdroje ({len(chunks)})"):
        for i, chunk in enumerate(chunks, start=1):
            headings = " › ".join(chunk.get("headings") or [])
            st.markdown(f"**[Zdroj {i}]** `{chunk['source_document']}`")
            if headings:
                st.caption(headings)
            text = chunk["text"]
            st.text(text[:800] + ("…" if len(text) > 800 else ""))
            if i < len(chunks):
                st.divider()


def render_feedback(message: dict) -> None:
    """Zpětná vazba se ukládá do řádku založeného při logování interakce
    (UPDATE podle jeho id), takže hodnocení nezaloží druhý záznam téhož dotazu."""
    interaction_id = message.get("interaction_id")
    if interaction_id is None:
        return

    selected = st.feedback("thumbs", key=f"feedback_{interaction_id}")
    if selected is not None and selected != message.get("feedback_sent"):
        logging_db.save_feedback(interaction_id, feedback="up" if selected == 1 else "down")
        # Poznamenat, co už je uložené: st.feedback vrací vybranou hodnotu
        # při každém dalším rerunu, jinak bychom přepisovali pořád dokola.
        message["feedback_sent"] = selected

    with st.expander("Přidat komentář"):
        comment = st.text_area(
            "Co bylo na odpovědi špatně nebo užitečné?",
            key=f"comment_{interaction_id}",
            label_visibility="collapsed",
        )
        if st.button("Uložit komentář", key=f"save_comment_{interaction_id}") and comment.strip():
            logging_db.save_feedback(interaction_id, comment=comment.strip())
            st.success("Komentář uložen.")


def render_details(message: dict) -> None:
    label = QUERY_TYPE_LABELS.get(message["query_type"], message["query_type"])
    st.caption(f"Klasifikace dotazu: {label}")

    if message["chunks"]:
        render_sources(message["chunks"])
        with st.expander("Kontrola ukotvenosti odpovědi ve zdrojích"):
            st.markdown(message["groundedness_result"])

    render_feedback(message)


st.title("🔬 Myelom RAG asistent")
st.caption(
    "Rešeršní asistent nad korpusem odborných zdrojů o mnohočetném myelomu "
    "(SPC přípravků, česká klinická doporučení, ESMO a EMN guidelines)."
)

with st.sidebar:
    st.header("Upozornění")
    st.warning(DISCLAIMER)
    st.header("O nástroji")
    st.markdown(
        "- Hybridní retrieval (dense + BM25) se sloučením přes RRF a rerankingem\n"
        "- Dotaz se klasifikuje a mimo rozsah je odmítnut\n"
        "- Každá odpověď prochází kontrolou ukotvenosti ve zdrojích"
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

logging_db.init_db()

graph = load_graph()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_details(message)

if prompt := st.chat_input("Zadejte dotaz k mnohočetnému myelomu…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Vyhledávám ve zdrojích a sestavuji odpověď…"):
            try:
                result = graph.invoke({
                    "query_cs": prompt,
                    "query_en": "",
                    "query_norm": "",
                    "query_type": "",
                    "chunks": [],
                    "answer": "",
                    "groundedness_result": "",
                })
            except Exception as exc:
                st.error(f"Dotaz se nepodařilo zpracovat: {exc}")
                result = None

        if result is not None:
            interaction_id = logging_db.log_interaction(
                query=prompt,
                query_type=result["query_type"],
                answer=result["answer"],
                groundedness_result=result["groundedness_result"],
            )
            message = {
                "role": "assistant",
                "content": result["answer"],
                "chunks": result["chunks"],
                "query_type": result["query_type"],
                "groundedness_result": result["groundedness_result"],
                "interaction_id": interaction_id,
            }
            st.markdown(message["content"])
            render_details(message)
            st.session_state.messages.append(message)

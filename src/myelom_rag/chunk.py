import json
import re
from pathlib import Path
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.types.doc.document import DoclingDocument

PROCESSED_DIR = Path("data/processed")
CHUNKS_DIR = Path("data/chunks")
CHUNKS_DIR.mkdir(exist_ok=True)

DOC_TITLES = {
    "lenalidomide-accord-epar-product-information_cs":
        "Lenalidomide Accord (lenalidomid) – souhrn údajů o přípravku (SPC), mnohočetný myelom",
    "velcade-epar-product-information_cs":
        "VELCADE (bortezomib) – souhrn údajů o přípravku (SPC), mnohočetný myelom",
    "darzalex-epar-product-information_cs":
        "DARZALEX (daratumumab) – souhrn údajů o přípravku (SPC), mnohočetný myelom",
    "14-Mnohocetny_myelom-verze-01-2023":
        "Mnohočetný myelom – česká klinická doporučení (ČHS/CMG), verze 2023",
    "esmo_mm_guideline":
        "ESMO Clinical Practice Guideline – multiple myeloma",
    "EMN_recommendations":
        "European Myeloma Network recommendations – multiple myeloma",
}

chunker = HybridChunker(
    merge_peers=True,
)


def _page_no(table) -> int | None:
    prov = getattr(table, "prov", None) or []
    return prov[0].page_no if prov else None


def continuation_table_context(doc: DoclingDocument) -> dict[str, str]:
    """Popisky sloupců pro tabulky, které Docling rozdělil zlomem stránky.

    Pokračování takové tabulky nemá ani hlavičku sloupců, ani popisek, takže
    v chunku zůstanou jen generické indexy ("Poruchy krve…, 1 = Velmi časté…")
    a není poznat, že ten sloupec je četnost. Dohledáme je z nadřazené tabulky.
    """
    context: dict[str, str] = {}
    parent = None
    for table in doc.tables:
        headers = list(dict.fromkeys(
            c.text.strip() for c in table.data.table_cells if c.column_header and c.text.strip()
        ))
        if headers:
            parent = (table.data.num_cols, headers, (table.caption_text(doc) or "").strip(), _page_no(table))
            continue
        if parent is None:
            continue

        num_cols, headers, caption, parent_page = parent
        page = _page_no(table)
        if table.data.num_cols != num_cols or page is None or parent_page is None:
            continue
        if not (parent_page < page <= parent_page + 1):
            continue

        label = f"Pokračování tabulky „{caption}“" if caption else "Pokračování předchozí tabulky"
        context[table.self_ref] = f"{label}; sloupce: {' | '.join(headers)}"
    return context

doc_paths = sorted(
    p for p in PROCESSED_DIR.glob("*.json")
    if not p.name.endswith(".tables.json")
)

for json_path in doc_paths:
    print(f"Chunkuji: {json_path.name}")

    doc = DoclingDocument.load_from_json(json_path)

    chunk_iter = chunker.chunk(dl_doc=doc)

    doc_title = DOC_TITLES.get(json_path.stem, json_path.stem.replace("-", " ").replace("_", " "))
    table_context = continuation_table_context(doc)

    chunks_output = []
    seen = set()
    duplicates = 0
    continued_tables = 0
    for i, chunk in enumerate(chunk_iter):
        header_parts = [doc_title]
        refs = [
            getattr(item, "self_ref", None)
            for item in (getattr(getattr(chunk, "meta", None), "doc_items", None) or [])
        ]
        table_note = next((table_context[r] for r in refs if r in table_context), None)
        if table_note:
            header_parts.append(table_note)
            continued_tables += 1

        enriched_text = "\n".join([*header_parts, chunker.contextualize(chunk=chunk)])
        headings = getattr(getattr(chunk, "meta", None), "headings", None) or []

        fingerprint = re.sub(r"\W+", " ", enriched_text.lower()).strip()
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)

        chunk_record = {
            "id": f"{json_path.stem}_{i:04d}",
            "text": enriched_text,
            "source_document": json_path.stem,
            "headings": headings,
        }
        chunks_output.append(chunk_record)

    output_path = CHUNKS_DIR / f"{json_path.stem}_chunks.json"
    output_path.write_text(
        json.dumps(chunks_output, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"  → {len(chunks_output)} chunků uloženo do {output_path.name}"
          f" (vypuštěno {duplicates} duplikátů,"
          f" {continued_tables} chunků doplněno o hlavičku rozdělené tabulky)")

print("Hotovo, vše zchunkováno.")
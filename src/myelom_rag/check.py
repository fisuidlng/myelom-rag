"""Rychlá kontrola kvality konverze PDF -> JSON.

Použití:
    python -m myelom_rag.check              # zkontroluje vše v data/processed
    python -m myelom_rag.check <soubor.json>
"""

import sys
from pathlib import Path

from docling_core.types.doc.document import DoclingDocument

PROCESSED_DIR = Path("data/processed")
PREVIEW_DIR = Path("data/preview")


def check_one(json_path: Path) -> list[str]:
    doc = DoclingDocument.load_from_json(json_path)
    problems: list[str] = []

    n_pages = len(doc.pages)
    n_texts = len(doc.texts)
    n_tables = len(doc.tables)

    empty = [t for t in doc.texts if not (t.text or "").strip()]
    if empty:
        problems.append(f"{len(empty)} prázdných textových bloků")

    if n_pages and n_texts / n_pages < 3:
        problems.append(
            f"jen {n_texts / n_pages:.1f} textových bloků na stránku "
            f"– možná chybí OCR"
        )

    for i, tbl in enumerate(doc.tables):
        data = tbl.data
        n_cells = len(getattr(data, "table_cells", []) or [])
        if n_cells == 0:
            problems.append(f"tabulka #{i} je prázdná")

    text_all = doc.export_to_text()
    if "�" in text_all:
        problems.append(f"{text_all.count(chr(0xFFFD))}x znak � (rozbité kódování)")

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    md_path = PREVIEW_DIR / f"{json_path.stem}.md"
    doc.save_as_markdown(md_path)

    print(f"\n=== {json_path.name} ===")
    print(f"stran: {n_pages}, textů: {n_texts}, tabulek: {n_tables}, "
          f"obrázků: {len(doc.pictures)}")
    print(f"náhled: {md_path}")
    if problems:
        for p in problems:
            print(f"  ! {p}")
    else:
        print("  ok – žádné automaticky zjistitelné problémy")

    return problems


def main() -> None:
    args = sys.argv[1:]
    if args:
        paths = [Path(a) for a in args]
    else:
        paths = sorted(
            p for p in PROCESSED_DIR.glob("*.json")
            if not p.name.endswith(".tables.json")
        )

    if not paths:
        print(f"Žádné JSON v {PROCESSED_DIR}")
        return

    total = 0
    for p in paths:
        total += len(check_one(p))

    print(f"\nCelkem upozornění: {total}")
    print(f"Zkontroluj náhledy v {PREVIEW_DIR}/ proti původním PDF.")


if __name__ == "__main__":
    main()

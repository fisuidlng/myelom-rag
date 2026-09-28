"""Konverze PDF -> strukturovaný JSON pomocí docling.

Použití:
    python -m myelom_rag.convert            # zpracuje vše v data/raw
    python -m myelom_rag.convert <pdf>      # jeden soubor

Pozn.: OCR je vypnuté – zdrojová PDF jsou "born-digital" (mají textovou
vrstvu). Na stroji s málo RAM (~4 GB) navíc plná pipeline s OCR modely
spolehlivě spadne kvůli nedostatku paměti.
"""

import json
import sys
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PREVIEW_DIR = Path("data/preview")


def build_converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.table_structure_options = TableStructureOptions(mode=TableFormerMode.FAST)
    opts.accelerator_options.num_threads = 4
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def convert_pdf(converter: DocumentConverter, pdf_path: Path) -> None:
    result = converter.convert(str(pdf_path))
    doc = result.document

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    out_json = PROCESSED_DIR / f"{pdf_path.stem}.json"
    out_json.write_text(
        json.dumps(doc.export_to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tables = [
        {
            "index": i,
            "self_ref": tbl.self_ref,
            "caption": tbl.caption_text(doc),
            "num_rows": tbl.data.num_rows,
            "num_cols": tbl.data.num_cols,
            "html": tbl.export_to_html(doc, add_caption=False),
        }
        for i, tbl in enumerate(doc.tables)
    ]
    (PROCESSED_DIR / f"{pdf_path.stem}.tables.json").write_text(
        json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    doc.save_as_markdown(PREVIEW_DIR / f"{pdf_path.stem}.md")
    tables_html = "\n<hr>\n".join(
        f"<h3>Tabulka #{t['index']} – {t['caption'] or '(bez popisku)'}</h3>{t['html']}"
        for t in tables
    )
    (PREVIEW_DIR / f"{pdf_path.stem}_tables.html").write_text(
        f"<!doctype html><meta charset='utf-8'>"
        f"<style>table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:4px}}</style>"
        f"{tables_html}",
        encoding="utf-8",
    )

    print(
        f"{pdf_path.name}: {len(doc.texts)} textových bloků, "
        f"{len(doc.tables)} tabulek -> {out_json}",
        flush=True,
    )


def main() -> None:
    args = sys.argv[1:]
    pdfs = [Path(a) for a in args] if args else sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"Žádné PDF v {RAW_DIR}")
        return

    converter = build_converter()
    for pdf_path in pdfs:
        out_json = PROCESSED_DIR / f"{pdf_path.stem}.json"
        if not args and out_json.exists():
            print(f"{pdf_path.name}: přeskočeno (už existuje)")
            continue
        convert_pdf(converter, pdf_path)

    print("Hotovo.")


if __name__ == "__main__":
    main()

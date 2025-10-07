from __future__ import annotations

from pathlib import Path
from typing import List

import re


from .models import DocumentBlock, ExtractedDocument, TableData


class UnsupportedDocumentError(Exception):
    """Raised when a file extension is not supported."""


def _attach_source_metadata(blocks: List[DocumentBlock], path: Path) -> None:
    for block in blocks:
        block.metadata.setdefault("source_file", path.name)


def load_document(path: Path) -> ExtractedDocument:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    if ext in {".docx"}:
        return _load_docx(path)
    if ext in {".xlsx", ".xlsm"}:
        return _load_excel(path)
    if ext in {".pptx"}:
        return _load_pptx(path)
    if ext in {".one", ".onepkg"}:
        return _load_onenote(path)

    raise UnsupportedDocumentError(f"Unsupported file type: {path.suffix}")


def _load_pdf(path: Path) -> ExtractedDocument:
    import pdfplumber

    blocks: List[DocumentBlock] = []
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            for paragraph in _split_paragraphs(text):
                blocks.append(
                    DocumentBlock(
                        kind="paragraph",
                        content=paragraph,
                        metadata={"page": page_number},
                    )
                )

            tables = page.extract_tables() or []
            for table_index, table in enumerate(tables, start=1):
                rows = [[cell.strip() if isinstance(cell, str) else "" for cell in row] for row in table]
                if not rows:
                    continue
                headers = rows[0]
                data_rows = rows[1:] if len(rows) > 1 else []
                blocks.append(
                    DocumentBlock(
                        kind="table",
                        table=TableData(
                            title=f"PDF Page {page_number} Table {table_index}",
                            description="Extracted table from PDF page",
                            headers=headers,
                            rows=data_rows,
                        ),
                        metadata={"page": page_number, "index": table_index},
                    )
                )
    _attach_source_metadata(blocks, path)
    return ExtractedDocument(path, blocks)


def _load_docx(path: Path) -> ExtractedDocument:
    from docx import Document

    doc = Document(path)
    blocks: List[DocumentBlock] = []

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style_name = paragraph.style.name if paragraph.style else ""
        if style_name and style_name.startswith("Heading"):
            try:
                level = int(style_name.split()[-1])
            except ValueError:
                level = None
            kind = "title" if level == 1 else "heading"
            blocks.append(DocumentBlock(kind=kind, content=text, level=level))
        elif style_name == "Title":
            blocks.append(DocumentBlock(kind="title", content=text, level=0))
        else:
            blocks.append(DocumentBlock(kind="paragraph", content=text))

    for index, table in enumerate(doc.tables, start=1):
        rows = []
        for row in table.rows:
            row_values = [cell.text.strip() for cell in row.cells]
            rows.append(row_values)
        if not rows:
            continue
        headers = rows[0]
        data_rows = rows[1:] if len(rows) > 1 else []
        blocks.append(
            DocumentBlock(
                kind="table",
                table=TableData(
                    title=f"Table {index}",
                    description="Extracted table from Word document",
                    headers=headers,
                    rows=data_rows,
                ),
                metadata={"index": index},
            )
        )

    _attach_source_metadata(blocks, path)
    return ExtractedDocument(path, blocks)


def _load_excel(path: Path) -> ExtractedDocument:
    from openpyxl import load_workbook

    workbook = load_workbook(path, data_only=True)
    blocks: List[DocumentBlock] = []

    for sheet in workbook.worksheets:
        sheet_rows: List[List[str]] = []
        for row in sheet.iter_rows(values_only=True):
            sheet_rows.append([_safe_to_text(cell) for cell in row])

        if not sheet_rows:
            continue

        headers = sheet_rows[0]
        data_rows = sheet_rows[1:] if len(sheet_rows) > 1 else []

        blocks.append(
            DocumentBlock(
                kind="heading",
                content=f"Worksheet: {sheet.title}",
                level=2,
            )
        )
        blocks.append(
            DocumentBlock(
                kind="table",
                table=TableData(
                    title=f"{sheet.title} Table",
                    description=f"Data exported from worksheet {sheet.title}",
                    headers=headers,
                    rows=data_rows,
                ),
                metadata={"sheet": sheet.title},
            )
        )

    _attach_source_metadata(blocks, path)
    return ExtractedDocument(path, blocks)


def _load_pptx(path: Path) -> ExtractedDocument:
    from pptx import Presentation

    presentation = Presentation(path)
    blocks: List[DocumentBlock] = []

    for slide_index, slide in enumerate(presentation.slides, start=1):
        if slide.shapes.title and slide.shapes.title.text:
            blocks.append(
                DocumentBlock(
                    kind="heading",
                    content=slide.shapes.title.text.strip(),
                    level=1,
                    metadata={"slide": slide_index},
                )
            )

        for shape in slide.shapes:
            if shape.has_text_frame and shape != slide.shapes.title:
                text = "\n".join([paragraph.text.strip() for paragraph in shape.text_frame.paragraphs if paragraph.text.strip()])
                if text:
                    blocks.append(
                        DocumentBlock(
                            kind="paragraph",
                            content=text,
                            metadata={"slide": slide_index},
                        )
                    )
            if shape.has_table:
                table = shape.table
                rows = []
                for row in table.rows:
                    row_values = [cell.text.strip() for cell in row.cells]
                    rows.append(row_values)
                if not rows:
                    continue
                headers = rows[0]
                data_rows = rows[1:] if len(rows) > 1 else []
                blocks.append(
                    DocumentBlock(
                        kind="table",
                        table=TableData(
                            title=f"Slide {slide_index} Table",
                            description="Extracted table from PowerPoint slide",
                            headers=headers,
                            rows=data_rows,
                        ),
                        metadata={"slide": slide_index},
                    )
                )

    _attach_source_metadata(blocks, path)
    return ExtractedDocument(path, blocks)


def _load_onenote(path: Path) -> ExtractedDocument:
    data = path.read_bytes()
    ascii_segments = _extract_ascii_segments(data)
    unicode_segments = _extract_unicode_segments(data)

    combined: List[str] = []
    seen: set[str] = set()
    for segment in ascii_segments + unicode_segments:
        if segment in seen:
            continue
        seen.add(segment)
        combined.append(segment)

    blocks: List[DocumentBlock] = []
    for segment in combined:
        if "	" in segment:
            rows = [
                [_normalize_text(cell) for cell in row.split("	") if cell]
                for row in segment.splitlines()
                if row.strip()
            ]
            if rows:
                blocks.append(
                    DocumentBlock(
                        kind="table",
                        table=_table_from_rows(rows, source=str(path.name)),
                    )
                )
            continue

        paragraphs = [line for line in segment.splitlines() if line.strip()]
        for paragraph in paragraphs:
            normalized = _normalize_text(paragraph)
            if normalized:
                blocks.append(DocumentBlock(kind="paragraph", content=normalized))
    if not blocks:
        blocks.append(
            DocumentBlock(
                kind="paragraph",
                content="Unable to extract readable content from OneNote file.",
            )
        )

    _attach_source_metadata(blocks, path)
    return ExtractedDocument(path, blocks)





def _normalize_text(value: str) -> str:
    replacements = {"\u2022": "-", "\u2013": "-", "\u2014": "-"}
    adjusted = ''.join(replacements.get(ch, ch) for ch in value)
    cleaned = ''.join(ch if 32 <= ord(ch) < 127 else ' ' for ch in adjusted)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned





def _extract_ascii_segments(data: bytes) -> List[str]:
    segments: List[str] = []
    pattern = re.compile(rb"[ -~]{6,}")
    for match in pattern.finditer(data):
        candidate = _normalize_text(match.group().decode("ascii", errors="ignore"))
        if _looks_meaningful(candidate):
            segments.append(candidate)
    return segments


def _extract_unicode_segments(data: bytes) -> List[str]:
    text = data.decode("utf-16-le", errors="ignore")
    segments: List[str] = []
    for raw_line in text.splitlines():
        normalized = _normalize_text(raw_line)
        if normalized and _looks_meaningful(normalized):
            segments.append(normalized)
    return segments


def _looks_meaningful(text: str) -> bool:
    if not text or len(text) < 4:
        return False
    alnum = sum(1 for ch in text if ch.isalnum())
    if alnum == 0:
        return False
    ratio = alnum / len(text)
    if ratio < 0.3:
        return False
    if text.count(text[0]) == len(text):
        return False
    stripped = text.strip()
    if " " not in stripped:
        if not stripped.isalnum():
            if "@" in stripped:
                pass
            elif stripped.count(".") == 1:
                left, right = stripped.split(".")
                if not left or not right or not left.replace("-", "").isalnum() or not right.isalnum():
                    return False
            elif stripped.replace("-", "").isalnum():
                pass
            else:
                return False
        if stripped.isupper() and len(stripped) > 6:
            return False
        vowels = sum(1 for ch in stripped.lower() if ch in "aeiou")
        if vowels < 2 and not stripped.isupper() and not stripped.isdigit():
            return False
    return True



def _table_from_rows(rows: List[List[str]], source: str) -> TableData:
    headers = rows[0] if rows else []
    data_rows = rows[1:] if len(rows) > 1 else []
    return TableData(
        title=f"Table extracted from {source}",
        description="Table extracted from OneNote content",
        headers=headers,
        rows=data_rows,
    )


def _split_paragraphs(text: str) -> List[str]:
    paragraphs = []
    for candidate in text.split("\n\n"):
        cleaned = " ".join(segment.strip() for segment in candidate.splitlines())
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs


def _safe_to_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, int)):
        return str(value)
    return str(value)



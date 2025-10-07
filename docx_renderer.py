from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT

from .models import StructuredDocument


CONTROL_CHAR_PATTERN = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')


class DocxRenderer:
    """Render a structured document model into an editable Word document."""

    def _sanitize_text(self, value: str | None) -> str:
        if value is None:
            return ""
        sanitized = CONTROL_CHAR_PATTERN.sub(" ", value)
        return sanitized

    def _sanitize_iterable(self, values: Iterable[str]) -> list[str]:
        return [self._sanitize_text(str(item)) for item in values]

    def render(self, structured: StructuredDocument, output_path: Path) -> None:
        document = Document()
        safe_title = self._sanitize_text(structured.document_title)
        document.core_properties.title = safe_title

        self._add_title(document, safe_title)

        overall_summary = self._sanitize_text(structured.overall_summary)
        if overall_summary:
            document.add_heading("Overall Summary", level=1)
            self._add_description(document, overall_summary)

        for section in structured.sections:
            self._add_section(document, section)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        document.save(output_path)

    def _add_title(self, document: Document, title: str) -> None:
        document.add_heading(self._sanitize_text(title), level=0)

    def _add_section(self, document: Document, section) -> None:
        document.add_heading(self._sanitize_text(section.title), level=1)
        summary = self._sanitize_text(section.summary)
        if summary:
            self._add_description(document, summary)

        if section.steps:
            for step in section.steps:
                document.add_paragraph(self._sanitize_text(step), style="List Number")

        if section.source_file:
            document.add_paragraph(f"Source: {self._sanitize_text(section.source_file)}")

        if section.metadata:
            meta_parts = [f"{self._sanitize_text(key)}: {self._sanitize_text(value)}" for key, value in section.metadata.items()]
            document.add_paragraph("Metadata: " + "; ".join(meta_parts))

        for table in section.tables:
            document.add_heading(self._sanitize_text(table.title), level=2)
            table_desc = self._sanitize_text(table.description)
            if table_desc:
                document.add_paragraph(table_desc)
            self._add_table(document, table.headers, table.rows)


    def _add_description(self, document: Document, description: str) -> None:
        lines = description.splitlines()
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                document.add_paragraph("")
                continue
            bullet_match = re.match(r'^[-\u2022]\s+(.*)', stripped)
            if bullet_match:
                document.add_paragraph(bullet_match.group(1), style='List Bullet')
                continue
            number_match = re.match(r'^[0-9]+[\.)]\s+(.*)', stripped)
            if number_match:
                document.add_paragraph(number_match.group(1), style='List Number')
                continue
            document.add_paragraph(stripped)

    def _add_table(self, document: Document, headers, rows) -> None:
        column_count = max(len(headers), max((len(row) for row in rows), default=0)) or 1
        sanitized_headers = self._sanitize_iterable(headers)
        formatted_headers = sanitized_headers + [""] * (column_count - len(headers))

        table = document.add_table(rows=1, cols=column_count)
        table.alignment = WD_TABLE_ALIGNMENT.LEFT
        table.style = "Table Grid"

        header_row = table.rows[0].cells
        for idx, header_text in enumerate(formatted_headers):
            header_row[idx].text = header_text
            for paragraph in header_row[idx].paragraphs:
                for run in paragraph.runs:
                    run.font.bold = True

        for row in rows:
            sanitized_row = self._sanitize_iterable(row)
            formatted_row = sanitized_row + [""] * (column_count - len(row))
            data_row = table.add_row().cells
            for idx, value in enumerate(formatted_row):
                data_row[idx].text = value




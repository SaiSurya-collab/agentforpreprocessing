from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

from .config import AppConfig
from .document_loader import UnsupportedDocumentError, load_document
from .docx_renderer import DocxRenderer
from .llm_client import GenAIHubClient, GenAIHubError
from .models import (
    ExtractedDocument,
    PromptChunk,
    StructuredDocument,
    StructuredSection,
    StructuredTable,
)
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xlsm", ".pptx", ".one", ".onepkg"}


class DocumentAgent:
    def __init__(
        self,
        *,
        config: AppConfig,
        llm_client: GenAIHubClient,
        prompt_builder: PromptBuilder | None = None,
        renderer: DocxRenderer | None = None,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.renderer = renderer or DocxRenderer()

    def run(self) -> None:
        logger.info("Starting document transformation run")
        for document_path in self._discover_documents():
            try:
                logger.info("Processing %s", document_path.name)
                extracted = load_document(document_path)
                chunks = self.prompt_builder.build_prompt_chunks(
                    extracted, max_chars=self.config.prompt_chunk_chars
                )
                aggregated = {
                    "document_title": None,
                    "overall_summary_parts": [],
                    "sections": [],
                }
                for chunk in chunks:
                    logger.info("Submitting chunk %s/%s for %s",
                                chunk.chunk_index, chunk.chunk_count, document_path.name)
                    self._log_chunk_context(chunk)
                    response = self.llm_client.generate(chunk.prompt)
                    if aggregated["document_title"] is None and response.get("document_title"):
                        aggregated["document_title"] = response.get("document_title")
                    if response.get("overall_summary"):
                        aggregated.setdefault("overall_summary_parts", []).append(response["overall_summary"])
                    aggregated["sections"].extend(response.get("sections", []))
                if aggregated["document_title"] is None:
                    aggregated["document_title"] = extracted.file_path.stem
                overall_summary = "\n\n".join(part.strip() for part in aggregated.get("overall_summary_parts", []) if part.strip()).strip()
                aggregated_payload = {
                    "document_title": aggregated["document_title"],
                    "overall_summary": overall_summary,
                    "sections": aggregated["sections"],
                }
                structured = self._to_structured_document(aggregated_payload, extracted)
                output_path = self._output_path_for(document_path)
                self.renderer.render(structured, output_path)
                logger.info("Finished %s -> %s", document_path.name, output_path.name)
            except UnsupportedDocumentError as exc:
                logger.warning("Skipping %s: %s", document_path.name, exc)
            except GenAIHubError as exc:
                logger.error("LLM processing failed for %s: %s", document_path.name, exc)
            except Exception as exc:  # pragma: no cover - safeguard
                logger.exception("Unexpected error for %s: %s", document_path.name, exc)

    def _log_chunk_context(self, chunk: PromptChunk) -> None:
        preview_limit = 3000
        prompt_text = chunk.prompt
        truncated = False
        if len(prompt_text) > preview_limit:
            truncated = True
            prompt_text = prompt_text[:preview_limit]
        border = "=" * 20
        lines = [
            f"{border} LLM Context (chunk {chunk.chunk_index}/{chunk.chunk_count}) {border}",
            prompt_text,
        ]
        if truncated:
            lines.append("... [truncated]")
        logger.info("\n".join(lines))

    def _discover_documents(self) -> Iterable[Path]:
        for extension in SUPPORTED_EXTENSIONS:
            for path in self.config.input_dir.rglob(f"*{extension}"):
                if path.is_file():
                    yield path

    def _output_path_for(self, path: Path) -> Path:
        return self.config.output_dir / f"{path.stem}.docx"

    def _to_structured_document(
        self, payload: dict, extracted: ExtractedDocument
    ) -> StructuredDocument:
        document_title = payload.get("document_title") or extracted.file_path.stem
        sections_payload = payload.get("sections", [])
        sections: List[StructuredSection] = []

        overall_summary = payload.get("overall_summary") or ""
        for section_data in sections_payload:
            title = section_data.get("title") or "Untitled Section"
            summary = (section_data.get("summary") or section_data.get("description") or "").strip()
            steps = [str(item) for item in section_data.get("steps", [])]
            source_file = section_data.get("source_file") or extracted.file_path.name

            raw_metadata = section_data.get("metadata")
            metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
            metadata.setdefault("source_file", source_file)
            tables_payload = section_data.get("tables", [])
            tables: List[StructuredTable] = []
            for table_data in tables_payload:
                table_title = table_data.get("title") or "Untitled Table"
                table_description = table_data.get("description") or ""
                table_headers = [str(item) for item in table_data.get("headers", [])]
                table_rows = [
                    [str(cell) for cell in row]
                    for row in table_data.get("rows", [])
                ]
                tables.append(
                    StructuredTable(
                        title=table_title,
                        description=table_description,
                        headers=table_headers,
                        rows=table_rows,
                    )
                )

            cleaned_steps = [step.strip() for step in steps if step.strip()]
            sections.append(
                StructuredSection(
                    title=title,
                    summary=summary,
                    steps=cleaned_steps,
                    source_file=source_file,
                    tables=tables,
                    metadata=metadata if metadata else None,
                )
            )

        return StructuredDocument(document_title=document_title, overall_summary=overall_summary, sections=sections)


def build_agent(config: AppConfig) -> DocumentAgent:
    client = GenAIHubClient(
        endpoint=config.genai_endpoint,
        api_key=config.genai_api_key,
        model=config.genai_model,
        api_version=config.genai_api_version,
        temperature=config.temperature,
        timeout=config.request_timeout,
        max_retries=config.max_retries,
        verify_tls=config.verify_tls,
        api_key_header=config.api_key_header,
        api_key_prefix=config.api_key_prefix,
    )
    return DocumentAgent(config=config, llm_client=client)




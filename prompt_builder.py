from __future__ import annotations

import json
from typing import List

from .models import DocumentBlock, ExtractedDocument, PromptChunk


class PromptBuilder:
    """Utility for creating structured prompts for the GenAI Hub LLM."""

    def build_prompt(self, document: ExtractedDocument) -> str:
        chunks = self.build_prompt_chunks(document, max_chars=0)
        return chunks[0].prompt if chunks else ""

    def build_prompt_chunks(self, document: ExtractedDocument, *, max_chars: int) -> List[PromptChunk]:
        instructions = self._instructions()
        block_strings = self._serialize_block_strings(document.blocks, document.file_path.name)
        if not block_strings:
            block_strings = ["[EMPTY] No textual content available"]
        chunk_contents = self._split_into_chunks(
            block_strings=block_strings,
            instructions=instructions,
            document_name=document.file_path.name,
            max_chars=max_chars,
        )
        chunk_count = max(len(chunk_contents), 1)
        prompts: List[PromptChunk] = []
        for index, chunk_lines in enumerate(chunk_contents, start=1):
            content = "\n".join(chunk_lines)
            prompt = self._compose_chunk_prompt(
                instructions=instructions,
                document_name=document.file_path.name,
                chunk_index=index,
                chunk_count=chunk_count,
                content=content,
            )
            prompts.append(
                PromptChunk(prompt=prompt, chunk_index=index, chunk_count=chunk_count)
            )
        if not prompts:
            prompt = self._compose_chunk_prompt(
                instructions=instructions,
                document_name=document.file_path.name,
                chunk_index=1,
                chunk_count=1,
                content="",
            )
            prompts.append(PromptChunk(prompt=prompt, chunk_index=1, chunk_count=1))
        return prompts

    def _instructions(self) -> str:
        return (
            "You are a documentation analyst tasked with transforming source material into a concise, instructional knowledge article optimised for Retrieval Augmented Generation (RAG). Produce polished prose, clear hierarchies, and step-by-step breakdowns while preserving factual accuracy.\n\n"
            "Output JSON schema:\n"
            "{\n"
            "  \"document_title\": string,\n"
            "  \"overall_summary\": string,\n"
            "  \"sections\": [\n"
            "    {\n"
            "      \"title\": string,\n"
            "      \"summary\": string,\n"
            "      \"steps\": [string, ...],\n"
            "      \"source_file\": string,\n"
            "      \"tables\": [\n"
            "        {\n"
            "          \"title\": string,\n"
            "          \"description\": string,\n"
            "          \"headers\": [string, ...],\n"
            "          \"rows\": [[string, ...], ...]\n"
            "        }\n"
            "      ],\n"
            "      \"metadata\": {string: string}\n"
            "    }\n"
            "  ]\n"
            "}\n\n"
            "Authoring rules:\n"
            "- Create an \"overall_summary\" that captures the essence of the entire document in well-written paragraphs.\n"
            "- For each chunk, craft a clear \"title\" and \"summary\" that explain what the reader will learn from that chunk.\n"
            "- Provide \"steps\" as an ordered list of detailed, action-oriented instructions; include procedural nuance and decision points stated in the source.\n"
            "- Populate \"source_file\" with the originating file name or path (default to the provided document name when unspecified).\n"
            "- When the source contains tables, reproduce them under \"tables\" exactly as provided; otherwise, return an empty list.\n"
            "- Use \"metadata\" to surface helpful cues such as page numbers, timestamps, headings, or chunk identifiers.\n"
            "- Preserve important terminology, acronyms, and named entities exactly as they appear in the source.\n"
            "- Explicitly note uncertainties or missing information rather than guessing.\n"
            "- Each chunk is independent; never assume access to other context beyond what is provided."
        )

    def _serialize_block_strings(self, blocks: List[DocumentBlock], document_name: str) -> List[str]:
        block_strings: List[str] = []
        for index, block in enumerate(blocks, start=1):
            block_strings.append(self._serialize_block(block, index, document_name))
        return block_strings

    def _serialize_block(self, block: DocumentBlock, index: int, document_name: str) -> str:
        metadata = dict(block.metadata) if block.metadata else {}
        metadata.setdefault("position", index)
        metadata.setdefault("source_file", document_name)
        metadata_suffix = f" metadata={json.dumps(metadata, ensure_ascii=False)}" if metadata else ""
        if block.kind == "table" and block.table is not None:
            title = block.table.title or "Untitled Table"
            description = block.table.description or "No description provided"
            parts = [
                f"[TABLE index={index} title={json.dumps(title, ensure_ascii=False)}{metadata_suffix}]",
                f"description: {json.dumps(description, ensure_ascii=False)}",
                f"headers: {json.dumps(block.table.headers, ensure_ascii=False)}",
                f"rows: {json.dumps(block.table.rows, ensure_ascii=False)}",
                "[/TABLE]",
            ]
            return "\n".join(parts)
        level = f" level={block.level}" if block.level is not None else ""
        raw_content = block.content or ""
        content = raw_content.strip() or raw_content
        return f"[{block.kind.upper()}{level}{metadata_suffix}] {content}"

    def _split_into_chunks(
        self,
        *,
        block_strings: List[str],
        instructions: str,
        document_name: str,
        max_chars: int,
    ) -> List[List[str]]:
        if max_chars <= 0:
            return [block_strings]
        chunks: List[List[str]] = []
        current: List[str] = []
        for block in block_strings:
            candidate = current + [block]
            candidate_content = "\n".join(candidate)
            estimated_length = self._estimate_prompt_length(
                instructions=instructions,
                document_name=document_name,
                chunk_index=len(chunks) + 1,
                content=candidate_content,
            )
            if current and estimated_length > max_chars:
                chunks.append(current)
                current = [block]
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    def _compose_chunk_prompt(
        self,
        *,
        instructions: str,
        document_name: str,
        chunk_index: int,
        chunk_count: int,
        content: str,
    ) -> str:
        chunk_note = (
            f"<chunk_context index=\"{chunk_index}\" total=\"{chunk_count}\">\n"
            "Process only the information inside this chunk. Reproduce the text exactly as provided; "
            "do not summarise, paraphrase, or infer information from other chunks."
            "\n</chunk_context>"
        )
        return (
            f"{instructions}\n\n<document_name>{document_name}</document_name>\n"
            f"{chunk_note}\n<extracted_content>\n{content}\n</extracted_content>"
        )

    def _estimate_prompt_length(
        self,
        *,
        instructions: str,
        document_name: str,
        chunk_index: int,
        content: str,
    ) -> int:
        prompt = self._compose_chunk_prompt(
            instructions=instructions,
            document_name=document_name,
            chunk_index=chunk_index,
            chunk_count=max(chunk_index, 1),
            content=content,
        )
        return len(prompt)



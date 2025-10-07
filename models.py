from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TableData:
    title: Optional[str]
    description: Optional[str]
    headers: List[str]
    rows: List[List[str]]


@dataclass
class DocumentBlock:
    kind: str  # e.g., title, heading, paragraph, table, bullet_list
    content: Optional[str] = None
    level: Optional[int] = None
    table: Optional[TableData] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedDocument:
    file_path: Path
    blocks: List[DocumentBlock]


@dataclass
class StructuredTable:
    title: str
    description: str
    headers: List[str]
    rows: List[List[str]]


@dataclass
class StructuredSection:
    title: str
    summary: str
    steps: List[str] = field(default_factory=list)
    source_file: str = ""
    tables: List[StructuredTable] = field(default_factory=list)
    metadata: Dict[str, str] | None = None


@dataclass
class StructuredDocument:
    document_title: str
    overall_summary: str = ""
    sections: List[StructuredSection] = field(default_factory=list)


@dataclass
class PromptChunk:
    prompt: str
    chunk_index: int
    chunk_count: int

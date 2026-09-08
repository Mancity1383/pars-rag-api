"""Shared contracts for syntax-aware code chunking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CodeSegment:
    """A bounded, retrievable code fragment with structural provenance."""

    symbol: str
    node_type: str
    code: str
    start_line: int
    end_line: int
    language: str = "unknown"
    parent_class: str | None = None
    docstring: str | None = None
    imports: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)
    base_classes: list[str] = field(default_factory=list)
    nested_class_path: list[str] = field(default_factory=list)
    code_context: str | None = None
    structural_path: list[str] = field(default_factory=list)
    definitions: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    parse_status: str = "parsed"
    is_fallback: bool = False
    fragment_index: int = 0
    fragment_count: int = 1
    source_exact: bool = True
    sql_dialect: str | None = None
    sql_targets: list[str] = field(default_factory=list)
    sql_tables: list[str] = field(default_factory=list)
    sql_columns: list[str] = field(default_factory=list)
    sql_outputs: list[str] = field(default_factory=list)
    sql_ctes: list[str] = field(default_factory=list)
    sql_functions: list[str] = field(default_factory=list)

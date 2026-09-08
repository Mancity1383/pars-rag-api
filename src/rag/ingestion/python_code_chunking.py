"""Recursive cAST-style chunking for Python source."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from src.config.logging import get_logger
from src.rag.ingestion.code_chunk_models import CodeSegment
from src.rag.ingestion.code_chunk_utils import (
    CountTokens,
    finalize_fragments,
    make_fallback_segments,
    split_text_bounded,
    unique,
    unwrap_code_fence,
)

logger = get_logger(__name__)

_PYTHON_START = re.compile(
    r"^\s*(?:@|async\s+def\s+|def\s+|class\s+|from\s+\S+\s+import\s+|"
    r"import\s+|if\s+__name__\s*==|[A-Za-z_]\w*\s*(?::[^=]+)?=)"
)
_PYTHON_SIGNAL = re.compile(
    r"(?m)^\s*(?:@\w|async\s+def\s+|def\s+|class\s+|from\s+\S+\s+import\s+|"
    r"import\s+|if\s+__name__\s*==)|\b(?:yield|lambda|self\.)\b"
)


@dataclass(frozen=True)
class _ParsedSource:
    tree: ast.Module
    source: str
    leading_context: str
    line_offset: int


def looks_like_python(text: str) -> bool:
    """Return whether source has strong Python syntax signals."""

    body, fence_language, _ = unwrap_code_fence(text)
    if fence_language and fence_language.casefold() in {"py", "python", "python3"}:
        return True
    return bool(_PYTHON_SIGNAL.search(body))


def _parse_with_prefix_recovery(text: str) -> _ParsedSource | None:
    body, _fence_language, fence_offset = unwrap_code_fence(text)
    try:
        return _ParsedSource(ast.parse(body), body, "", fence_offset)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        pass

    lines = body.splitlines(keepends=True)
    for index, line in enumerate(lines[:16]):
        if not _PYTHON_START.match(line):
            continue
        candidate = "".join(lines[index:])
        try:
            return _ParsedSource(
                ast.parse(candidate),
                candidate,
                "".join(lines[:index]).strip(),
                fence_offset + index,
            )
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            continue
    return None


def _node_bounds(node: ast.AST) -> tuple[int, int]:
    start = int(getattr(node, "lineno", 1) or 1)
    decorators = getattr(node, "decorator_list", None) or []
    if decorators:
        start = min(
            start, *(int(getattr(item, "lineno", start)) for item in decorators)
        )
    end = int(getattr(node, "end_lineno", start) or start)
    return start, end


def _source_lines(source: str, start: int, end: int) -> str:
    lines = source.splitlines(keepends=True)
    return "".join(lines[max(0, start - 1) : max(start, end)]).rstrip()


def _source_for_node(source: str, node: ast.AST) -> str:
    start, end = _node_bounds(node)
    return _source_lines(source, start, end)


def _decorators(node: ast.AST, source: str) -> list[str]:
    return unique(
        f"@{value}" if not value.startswith("@") else value
        for decorator in (getattr(node, "decorator_list", None) or [])
        if (value := ast.get_source_segment(source, decorator))
    )


def _base_classes(node: ast.AST, source: str) -> list[str]:
    return unique(
        value
        for base in (getattr(node, "bases", None) or [])
        if (value := ast.get_source_segment(source, base))
    )


def _attribute_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _attribute_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _python_signals(node: ast.AST) -> tuple[list[str], list[str], list[str]]:
    definitions: list[str] = []
    references: list[str] = []
    calls: list[str] = []
    for item in ast.walk(node):
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definitions.append(item.name)
        elif isinstance(item, ast.Name):
            target = definitions if isinstance(item.ctx, ast.Store) else references
            target.append(item.id)
        elif isinstance(item, ast.Call):
            name = _attribute_name(item.func)
            if name:
                calls.append(name)
        elif isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Load):
            name = _attribute_name(item)
            if name:
                references.append(name)
    return unique(definitions), unique(references), unique(calls)


def _signature(node: ast.AST, source: str) -> str | None:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return None
    start, end = _node_bounds(node)
    body = getattr(node, "body", None) or []
    body_start = min(
        (getattr(child, "lineno", end + 1) for child in body), default=end + 1
    )
    signature = _source_lines(source, start, max(start, body_start - 1)).strip()
    return signature or None


def _scope_header(node: ast.AST, source: str) -> str | None:
    """Return the declaration/control header needed to understand child code."""

    body = getattr(node, "body", None) or []
    if not body:
        return None
    start, end = _node_bounds(node)
    body_start = min(
        (getattr(child, "lineno", end + 1) for child in body), default=end + 1
    )
    if body_start <= start:
        return None
    header = _source_lines(source, start, body_start - 1).strip()
    return header[:1200] or None


def _symbol_for(node: ast.AST, ancestors: list[str], fallback: str) -> str:
    name = getattr(node, "name", None)
    if name:
        return ".".join([*ancestors, str(name)])
    return fallback


def _build_context(
    *,
    language: str,
    symbol: str,
    node_type: str,
    structural_path: list[str],
    imports: list[str],
    decorators: list[str],
    signature: str | None,
    definitions: list[str],
    references: list[str],
    calls: list[str],
    source_name: str | None,
    leading_context: str = "",
    enclosing_headers: list[str] | None = None,
) -> str:
    parts = ["[FILE CONTEXT]", "[CODE CONTEXT]", f"Language: {language}"]
    if source_name:
        parts.append(f"Source: {source_name}")
    parts.extend((f"Symbol:\n{symbol}", f"Kind: {node_type}"))
    if structural_path:
        parts.append("Scope: " + " > ".join(structural_path))
    if leading_context:
        parts.append("Listing: " + leading_context.replace("\n", " ")[:300])
    if enclosing_headers:
        parts.append("Enclosing structure:\n" + "\n".join(enclosing_headers[-4:]))
    if signature:
        parts.append("Declaration:\n" + signature[:1200])
    if decorators:
        parts.append("Decorators: " + ", ".join(decorators))
    if imports:
        parts.append("Imports:\n" + "\n".join(imports[:24]))
    if definitions:
        parts.append("Defines: " + ", ".join(definitions[:32]))
    if calls:
        parts.append("Calls: " + ", ".join(calls[:32]))
    if references:
        parts.append("References: " + ", ".join(references[:40]))
    return "\n".join(parts)


def _direct_statement_children(node: ast.AST) -> list[ast.stmt]:
    if isinstance(
        node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        return list(node.body)
    children: list[ast.stmt] = []
    for field in ("body", "orelse", "finalbody"):
        children.extend(
            child
            for child in (getattr(node, field, None) or [])
            if isinstance(child, ast.stmt)
        )
    for handler in getattr(node, "handlers", None) or []:
        children.extend(child for child in handler.body if isinstance(child, ast.stmt))
    for case in getattr(node, "cases", None) or []:
        children.extend(child for child in case.body if isinstance(child, ast.stmt))
    return sorted(children, key=lambda child: _node_bounds(child)[0])


def _merge_statement_segments(
    segments: list[CodeSegment],
    *,
    parsed: _ParsedSource,
    parent_symbol: str,
    parent_type: str,
    parent_context: str,
    parent_path: list[str],
    max_tokens: int,
    count_tokens: CountTokens,
) -> list[CodeSegment]:
    """Merge adjacent statement siblings without crossing declarations."""

    if parent_type == "ClassDef":
        return segments
    merged: list[CodeSegment] = []
    group: list[CodeSegment] = []

    def render(values: list[CodeSegment]) -> str:
        local_start = values[0].start_line - parsed.line_offset
        local_end = values[-1].end_line - parsed.line_offset
        return _source_lines(parsed.source, local_start, local_end)

    def flush() -> None:
        nonlocal group
        if not group:
            return
        if len(group) == 1:
            merged.append(group[0])
        else:
            code = render(group)
            merged.append(
                CodeSegment(
                    symbol=f"{parent_symbol}#body-{len(merged) + 1}",
                    node_type="StatementGroup",
                    code=code,
                    start_line=group[0].start_line,
                    end_line=group[-1].end_line,
                    language="python",
                    parent_class=group[0].parent_class,
                    imports=list(group[0].imports),
                    code_context=parent_context,
                    structural_path=list(parent_path),
                    definitions=unique(
                        item for segment in group for item in segment.definitions
                    ),
                    references=unique(
                        item for segment in group for item in segment.references
                    ),
                    calls=unique(item for segment in group for item in segment.calls),
                    parse_status="parsed_sibling_group",
                )
            )
        group = []

    declaration_types = {
        "FunctionDef",
        "AsyncFunctionDef",
        "ClassDef",
        # A group created inside a nested control scope must not later be
        # re-merged with siblings from an outer scope.
        "StatementGroup",
    }
    for segment in segments:
        if segment.node_type in declaration_types or not segment.source_exact:
            flush()
            merged.append(segment)
            continue
        candidate = [*group, segment]
        if group and count_tokens(render(candidate)) > max_tokens:
            flush()
        group.append(segment)
    flush()
    return merged


def _segment_from_node(
    node: ast.AST,
    *,
    parsed: _ParsedSource,
    imports: list[str],
    ancestors: list[str],
    path: list[str],
    max_tokens: int,
    count_tokens: CountTokens,
    source_name: str | None,
    enclosing_headers: list[str] | None = None,
) -> list[CodeSegment]:
    source = parsed.source
    code = _source_for_node(source, node)
    start, end = _node_bounds(node)
    absolute_start = start + parsed.line_offset
    absolute_end = end + parsed.line_offset
    node_type = type(node).__name__
    symbol = _symbol_for(node, ancestors, ".".join(path) or "<module>")
    own_name = getattr(node, "name", None)
    next_ancestors = [*ancestors, str(own_name)] if own_name else ancestors
    structural_path = [*path, symbol if own_name else node_type]
    definitions, references, calls = _python_signals(node)
    decorators = _decorators(node, source)
    bases = _base_classes(node, source)
    signature = _signature(node, source)
    context = _build_context(
        language="python",
        symbol=symbol,
        node_type=node_type,
        structural_path=structural_path,
        imports=imports,
        decorators=decorators,
        signature=signature,
        definitions=definitions,
        references=references,
        calls=calls,
        source_name=source_name,
        leading_context=parsed.leading_context,
        enclosing_headers=enclosing_headers,
    )

    if code and count_tokens(code) <= max_tokens:
        return [
            CodeSegment(
                symbol=symbol,
                node_type=node_type,
                code=code,
                start_line=absolute_start,
                end_line=absolute_end,
                language="python",
                parent_class=".".join(ancestors) or None,
                docstring=ast.get_docstring(node, clean=True)
                if isinstance(
                    node,
                    (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                )
                else None,
                imports=imports,
                decorators=decorators,
                base_classes=bases,
                nested_class_path=next_ancestors
                if isinstance(node, ast.ClassDef)
                else ancestors,
                code_context=context,
                structural_path=structural_path,
                definitions=definitions,
                references=references,
                calls=calls,
            )
        ]

    children = _direct_statement_children(node)
    if children and not (len(children) == 1 and children[0] is node):
        nested: list[CodeSegment] = []
        child_headers = list(enclosing_headers or [])
        if header := _scope_header(node, source):
            child_headers.append(header)
        for index, child in enumerate(children):
            child_path = [*structural_path, f"{type(child).__name__}[{index}]"]
            nested.extend(
                _segment_from_node(
                    child,
                    parsed=parsed,
                    imports=imports,
                    ancestors=next_ancestors,
                    path=child_path,
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                    source_name=source_name,
                    enclosing_headers=child_headers,
                )
            )
        if nested:
            return _merge_statement_segments(
                nested,
                parsed=parsed,
                parent_symbol=symbol,
                parent_type=node_type,
                parent_context=nested[0].code_context or context,
                parent_path=structural_path,
                max_tokens=max_tokens,
                count_tokens=count_tokens,
            )

    pieces = split_text_bounded(
        code,
        start_line=absolute_start,
        max_tokens=max_tokens,
        count_tokens=count_tokens,
    )
    return [
        CodeSegment(
            symbol=f"{symbol}#fragment-{index + 1}",
            node_type=f"{node_type}Fragment",
            code=value,
            start_line=piece_start,
            end_line=piece_end,
            language="python",
            parent_class=".".join(ancestors) or None,
            imports=imports,
            decorators=decorators,
            base_classes=bases,
            nested_class_path=ancestors,
            code_context=context,
            structural_path=structural_path,
            definitions=definitions,
            references=references,
            calls=calls,
            parse_status="parsed_fragment",
            fragment_index=index,
            fragment_count=len(pieces),
        )
        for index, (value, piece_start, piece_end) in enumerate(pieces)
    ]


def _top_level_imports(tree: ast.Module, source: str) -> list[str]:
    return unique(
        _source_for_node(source, node)
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    )


def chunk_python_source(
    code_text: str,
    max_tokens: int,
    count_tokens: CountTokens,
    *,
    source_name: str | None = None,
    require_signal: bool = True,
) -> list[CodeSegment]:
    """Recursively split Python AST nodes and guarantee the code-token ceiling."""

    max_tokens = max(1, int(max_tokens))
    if require_signal and not looks_like_python(code_text):
        return make_fallback_segments(
            code_text,
            language="unknown",
            symbol="<unknown>",
            max_tokens=max_tokens,
            count_tokens=count_tokens,
            parse_status="not_python",
        )

    parsed = _parse_with_prefix_recovery(code_text)
    if parsed is None:
        logger.debug("python_ast_parse_failed_falling_back_to_bounded_text")
        return make_fallback_segments(
            code_text,
            language="python",
            symbol="<unparseable>",
            max_tokens=max_tokens,
            count_tokens=count_tokens,
            parse_status="syntax_error",
            context="[CODE CONTEXT]\nLanguage: python\nParse status: syntax_error",
        )

    imports = _top_level_imports(parsed.tree, parsed.source)
    segments: list[CodeSegment] = []
    non_declarations: list[ast.stmt] = []

    def flush_non_declarations() -> None:
        nonlocal non_declarations
        if not non_declarations:
            return
        first_start, _ = _node_bounds(non_declarations[0])
        _, last_end = _node_bounds(non_declarations[-1])
        synthetic = ast.Module(body=list(non_declarations), type_ignores=[])
        synthetic.lineno = first_start
        synthetic.end_lineno = last_end
        segments.extend(
            _segment_from_node(
                synthetic,
                parsed=parsed,
                imports=imports,
                ancestors=[],
                path=["<module-preamble>"],
                max_tokens=max_tokens,
                count_tokens=count_tokens,
                source_name=source_name,
                enclosing_headers=[],
            )
        )
        non_declarations = []

    for node in parsed.tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # Imports are retrieval context for every declaration; emitting a
            # standalone import-only chunk adds a high-frequency noisy hit.
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            flush_non_declarations()
            segments.extend(
                _segment_from_node(
                    node,
                    parsed=parsed,
                    imports=imports,
                    ancestors=[],
                    path=[],
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                    source_name=source_name,
                    enclosing_headers=[],
                )
            )
        else:
            non_declarations.append(node)
    flush_non_declarations()

    if not segments:
        context = _build_context(
            language="python",
            symbol="<module>",
            node_type="Module",
            structural_path=["<module>"],
            imports=imports,
            decorators=[],
            signature=None,
            definitions=[],
            references=[],
            calls=[],
            source_name=source_name,
            leading_context=parsed.leading_context,
            enclosing_headers=[],
        )
        segments = make_fallback_segments(
            parsed.source,
            language="python",
            symbol="<module>",
            max_tokens=max_tokens,
            count_tokens=count_tokens,
            start_line=1 + parsed.line_offset,
            parse_status="parsed_module",
            context=context,
        )
        for segment in segments:
            segment.is_fallback = False

    if parsed.leading_context and segments:
        combined = f"{parsed.leading_context}\n\n{segments[0].code}".strip()
        if count_tokens(combined) <= max_tokens:
            segments[0].code = combined
            segments[0].start_line = max(
                1, segments[0].start_line - parsed.leading_context.count("\n") - 1
            )

    return finalize_fragments(segments)

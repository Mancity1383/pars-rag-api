"""Dialect-aware structural chunking for SQL using SQLGlot."""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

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

_SQL_SIGNAL = re.compile(
    r"(?is)(?:^|[;\n])\s*(?:WITH|SELECT|INSERT|UPDATE|DELETE|MERGE|CREATE|ALTER|"
    r"DROP|TRUNCATE|BEGIN|DECLARE|GRANT|REVOKE|EXPLAIN)\b|"
    r"\b(?:FROM|JOIN|GROUP\s+BY|ORDER\s+BY|UNION\s+ALL|HAVING)\b"
)
_SQL_HINTS = {
    "sql": "oracle",
    "oracle": "oracle",
    "plsql": "oracle",
    "postgres": "postgres",
    "postgresql": "postgres",
    "mysql": "mysql",
    "tsql": "tsql",
    "mssql": "tsql",
    "bigquery": "bigquery",
    "snowflake": "snowflake",
    "spark": "spark",
    "sqlite": "sqlite",
}
_PROCEDURAL_BLOCK = re.compile(
    r"(?is)^\s*(?:(?:CREATE(?:\s+OR\s+REPLACE)?\s+)?"
    r"(?:PROCEDURE|FUNCTION|TRIGGER|PACKAGE(?:\s+BODY)?)\b|DECLARE\b|BEGIN\b)"
)
_PROCEDURAL_NAME = re.compile(
    r"(?is)^\s*CREATE(?:\s+OR\s+REPLACE)?\s+"
    r"(?:PROCEDURE|FUNCTION|TRIGGER|PACKAGE(?:\s+BODY)?)\s+([\w.$#\"`\[\]]+)"
)
_SQL_WRITE_TARGET = re.compile(
    r"(?is)\b(?:UPDATE|INSERT\s+INTO|MERGE\s+INTO|DELETE\s+FROM)\s+"
    r"([\w.$#\"`\[\]]+)"
)


@dataclass(frozen=True)
class _Statement:
    text: str
    start_line: int
    end_line: int
    procedural: bool = False


def normalize_sql_dialect(value: str | None, default: str = "oracle") -> str:
    """Map common fence/file hints to a SQLGlot dialect name."""

    normalized = str(value or "").strip().casefold().replace("-", "")
    return _SQL_HINTS.get(normalized, default)


def looks_like_sql(text: str) -> bool:
    """Return whether source contains strong statement/clause signals."""

    body, fence_language, _ = unwrap_code_fence(text)
    if fence_language and fence_language.casefold() in _SQL_HINTS:
        return True
    return bool(_SQL_SIGNAL.search(body))


def _split_statements(source: str, dialect: str) -> list[_Statement]:
    """Split on tokenizer semicolons, never on semicolons inside literals/comments."""

    if _PROCEDURAL_BLOCK.match(source):
        stripped = source.strip()
        leading = source.find(stripped) if stripped else 0
        return [
            _Statement(
                stripped,
                source.count("\n", 0, leading) + 1,
                source.count("\n", 0, leading + len(stripped)) + 1,
                procedural=True,
            )
        ]

    try:
        tokens = sqlglot.tokenize(source, read=dialect)
    except (SqlglotError, TypeError, ValueError, IndexError):
        tokens = sqlglot.tokenize(source)
    semicolons = [
        token.end + 1 for token in tokens if token.token_type == TokenType.SEMICOLON
    ]
    boundaries = [*semicolons, len(source)]
    statements: list[_Statement] = []
    start = 0
    for end in boundaries:
        raw = source[start:end]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw.rstrip())
        if trailing > leading:
            value = raw[leading:trailing]
            absolute_start = start + leading
            statements.append(
                _Statement(
                    value,
                    source.count("\n", 0, absolute_start) + 1,
                    source.count("\n", 0, start + trailing) + 1,
                )
            )
        start = end
    return statements


def _parse_statement(
    statement: str, preferred: str
) -> tuple[exp.Expression | None, str]:
    dialects = unique(
        [preferred, "", "postgres", "mysql", "tsql", "bigquery", "snowflake"]
    )
    for dialect in dialects:
        try:
            return sqlglot.parse_one(statement, read=dialect or None), (
                dialect or "generic"
            )
        except (SqlglotError, TypeError, ValueError, IndexError, RecursionError):
            continue
    return None, preferred


def _table_name(table: exp.Table) -> str:
    """Return a stable qualified table name without aliases or quoting noise."""

    return ".".join(part.name for part in table.parts if part.name)


def _target_name(tree: exp.Expression) -> str | None:
    if isinstance(tree, (exp.Create, exp.Insert, exp.Update, exp.Delete, exp.Merge)):
        target = tree.this
        if isinstance(target, exp.Schema):
            target = target.this
        if isinstance(target, exp.Table):
            return _table_name(target)
    return None


def _sql_metadata(tree: exp.Expression, dialect: str) -> dict[str, list[str]]:
    ctes = unique(cte.alias_or_name for cte in tree.find_all(exp.CTE))
    target = _target_name(tree)
    tables = unique(_table_name(table) for table in tree.find_all(exp.Table))
    tables = [table for table in tables if table not in set(ctes) and table != target]
    columns = unique(
        column.sql(dialect=dialect, comments=False)
        for column in tree.find_all(exp.Column)
    )
    selects = list(tree.find_all(exp.Select))
    outputs = unique(
        projection.alias_or_name or projection.sql(dialect=dialect, comments=False)
        for select in selects
        for projection in select.expressions
    )
    functions = unique(function.sql_name() for function in tree.find_all(exp.Func))
    return {
        "targets": [target] if target else [],
        "ctes": ctes,
        "tables": tables,
        "columns": columns,
        "outputs": outputs,
        "functions": functions,
    }


def _statement_symbol(tree: exp.Expression, statement_index: int) -> str:
    target = _target_name(tree)
    if target:
        return target
    ctes = [cte.alias_or_name for cte in tree.find_all(exp.CTE)]
    if ctes:
        return f"<query:{ctes[-1]}>"
    return f"<{type(tree).__name__.casefold()}:{statement_index + 1}>"


def _sql_context(
    *,
    symbol: str,
    node_type: str,
    dialect: str,
    metadata: dict[str, list[str]],
    path: list[str],
    source_name: str | None,
) -> str:
    parts = [
        "[CODE CONTEXT]",
        "Language: sql",
        f"Dialect: {dialect}",
        f"Symbol: {symbol}",
        f"Kind: {node_type}",
    ]
    if source_name:
        parts.insert(2, f"Source: {source_name}")
    if path:
        parts.append("Scope: " + " > ".join(path))
    for label, key in (
        ("Writes/defines", "targets"),
        ("CTEs", "ctes"),
        ("Reads tables", "tables"),
        ("Columns", "columns"),
        ("Outputs", "outputs"),
        ("Functions", "functions"),
    ):
        if metadata[key]:
            parts.append(f"{label}: " + ", ".join(metadata[key]))
    return "\n".join(parts)


def _make_sql_segment(
    code: str,
    *,
    tree: exp.Expression,
    dialect: str,
    symbol: str,
    path: list[str],
    start_line: int,
    end_line: int,
    source_name: str | None,
    parse_status: str = "parsed",
    source_exact: bool = True,
) -> CodeSegment:
    metadata = _sql_metadata(tree, dialect)
    node_type = type(tree).__name__
    return CodeSegment(
        symbol=symbol,
        node_type=node_type,
        code=code,
        start_line=start_line,
        end_line=end_line,
        language="sql",
        code_context=_sql_context(
            symbol=symbol,
            node_type=node_type,
            dialect=dialect,
            metadata=metadata,
            path=path,
            source_name=source_name,
        ),
        structural_path=path,
        definitions=metadata["ctes"] + ([symbol] if not symbol.startswith("<") else []),
        references=metadata["tables"] + metadata["columns"],
        calls=metadata["functions"],
        parse_status=parse_status,
        source_exact=source_exact,
        sql_dialect=dialect,
        sql_targets=metadata["targets"],
        sql_tables=metadata["tables"],
        sql_columns=metadata["columns"],
        sql_outputs=metadata["outputs"],
        sql_ctes=metadata["ctes"],
        sql_functions=metadata["functions"],
    )


def _projection_fragments(
    query: exp.Select,
    *,
    render,
    max_tokens: int,
    count_tokens: CountTokens,
) -> list[str]:
    projections = list(query.expressions)
    if not projections:
        return [render(query)]
    groups: list[list[exp.Expression]] = []
    current: list[exp.Expression] = []
    for projection in projections:
        candidate = [*current, projection]
        trial = query.copy()
        trial.set("expressions", [item.copy() for item in candidate])
        rendered = render(trial)
        if current and count_tokens(rendered) > max_tokens:
            groups.append(current)
            current = [projection]
        else:
            current = candidate
    if current:
        groups.append(current)
    fragments = []
    for group in groups:
        partial = query.copy()
        partial.set("expressions", [item.copy() for item in group])
        fragments.append(render(partial))
    return fragments


def _bounded_normalized_segments(
    code: str,
    *,
    tree: exp.Expression,
    dialect: str,
    symbol: str,
    path: list[str],
    start_line: int,
    end_line: int,
    max_tokens: int,
    count_tokens: CountTokens,
    source_name: str | None,
) -> list[CodeSegment]:
    if count_tokens(code) <= max_tokens:
        return [
            _make_sql_segment(
                code,
                tree=tree,
                dialect=dialect,
                symbol=symbol,
                path=path,
                start_line=start_line,
                end_line=end_line,
                source_name=source_name,
                parse_status="normalized_fragment",
                source_exact=False,
            )
        ]
    fallback = make_fallback_segments(
        code,
        language="sql",
        symbol=symbol,
        max_tokens=max_tokens,
        count_tokens=count_tokens,
        start_line=start_line,
        parse_status="normalized_text_fragment",
    )
    prototype = _make_sql_segment(
        "",
        tree=tree,
        dialect=dialect,
        symbol=symbol,
        path=path,
        start_line=start_line,
        end_line=end_line,
        source_name=source_name,
        parse_status="normalized_text_fragment",
        source_exact=False,
    )
    for segment in fallback:
        segment.node_type = prototype.node_type + "Fragment"
        segment.code_context = prototype.code_context
        segment.structural_path = list(path)
        segment.definitions = list(prototype.definitions)
        segment.references = list(prototype.references)
        segment.calls = list(prototype.calls)
        segment.is_fallback = False
        segment.source_exact = False
        segment.sql_dialect = dialect
        segment.sql_targets = list(prototype.sql_targets)
        segment.sql_tables = list(prototype.sql_tables)
        segment.sql_columns = list(prototype.sql_columns)
        segment.sql_outputs = list(prototype.sql_outputs)
        segment.sql_ctes = list(prototype.sql_ctes)
        segment.sql_functions = list(prototype.sql_functions)
    return fallback


def _procedural_segments(
    statement: _Statement,
    *,
    dialect: str,
    max_tokens: int,
    count_tokens: CountTokens,
    source_name: str | None,
) -> list[CodeSegment]:
    """Keep BEGIN/END blocks intact while harvesting metadata from inner SQL."""

    match = _PROCEDURAL_NAME.match(statement.text)
    symbol = match.group(1).strip('"`[]') if match else "<procedural-block>"
    metadata: dict[str, list[str]] = {
        "targets": [],
        "ctes": [],
        "tables": [],
        "columns": [],
        "outputs": [],
        "functions": [],
    }
    try:
        tokens = sqlglot.tokenize(statement.text, read=dialect)
    except (SqlglotError, TypeError, ValueError, IndexError):
        tokens = sqlglot.tokenize(statement.text)
    boundaries = [
        token.end + 1 for token in tokens if token.token_type == TokenType.SEMICOLON
    ]
    start = 0
    for end in [*boundaries, len(statement.text)]:
        candidate = statement.text[start:end].strip()
        start = end
        if not candidate:
            continue
        tree, parsed_dialect = _parse_statement(candidate, dialect)
        if tree is None:
            continue
        parsed = _sql_metadata(tree, parsed_dialect)
        for key in metadata:
            metadata[key] = unique([*metadata[key], *parsed[key]])

    metadata["targets"] = unique(
        [
            *metadata["targets"],
            *(match.group(1).strip('"`[]') for match in _SQL_WRITE_TARGET.finditer(statement.text)),
        ]
    )
    target_set = set(metadata["targets"])
    metadata["tables"] = [
        table for table in metadata["tables"] if table not in target_set
    ]

    context = _sql_context(
        symbol=symbol,
        node_type="ProceduralBlock",
        dialect=dialect,
        metadata=metadata,
        path=[symbol],
        source_name=source_name,
    )
    pieces = split_text_bounded(
        statement.text,
        start_line=statement.start_line,
        max_tokens=max_tokens,
        count_tokens=count_tokens,
    )
    total = len(pieces)
    return [
        CodeSegment(
            symbol=symbol if total == 1 else f"{symbol}#fragment-{index + 1}",
            node_type="ProceduralBlock" if total == 1 else "ProceduralBlockFragment",
            code=code,
            start_line=start_line,
            end_line=end_line,
            language="sql",
            code_context=context,
            structural_path=[symbol],
            definitions=unique([symbol, *metadata["targets"]]),
            references=unique([*metadata["tables"], *metadata["columns"]]),
            calls=list(metadata["functions"]),
            parse_status="procedural_partial_ast",
            fragment_index=index,
            fragment_count=total,
            sql_dialect=dialect,
            sql_targets=list(metadata["targets"]),
            sql_tables=list(metadata["tables"]),
            sql_columns=list(metadata["columns"]),
            sql_outputs=list(metadata["outputs"]),
            sql_ctes=list(metadata["ctes"]),
            sql_functions=list(metadata["functions"]),
        )
        for index, (code, start_line, end_line) in enumerate(pieces)
    ]


def _split_parsed_statement(
    statement: _Statement,
    tree: exp.Expression,
    dialect: str,
    statement_index: int,
    max_tokens: int,
    count_tokens: CountTokens,
    source_name: str | None,
) -> list[CodeSegment]:
    symbol = _statement_symbol(tree, statement_index)
    if count_tokens(statement.text) <= max_tokens:
        return [
            _make_sql_segment(
                statement.text,
                tree=tree,
                dialect=dialect,
                symbol=symbol,
                path=[symbol],
                start_line=statement.start_line,
                end_line=statement.end_line,
                source_name=source_name,
            )
        ]

    segments: list[CodeSegment] = []
    ctes = list(tree.find_all(exp.CTE))
    for cte in ctes:
        alias = cte.alias_or_name or "anonymous_cte"
        cte_query = cte.this

        def render_cte(query, *, cte_alias: str = alias):
            body = query.sql(dialect=dialect, pretty=True)
            return (
                f"WITH {cte_alias} AS (\n{body}\n)\n"
                f"SELECT * FROM {cte_alias};"
            )

        fragments = (
            _projection_fragments(
                cte_query,
                render=render_cte,
                max_tokens=max_tokens,
                count_tokens=count_tokens,
            )
            if isinstance(cte_query, exp.Select)
            else [render_cte(cte_query)]
        )
        for index, code in enumerate(fragments):
            segments.extend(
                _bounded_normalized_segments(
                    code,
                    tree=cte,
                    dialect=dialect,
                    symbol=alias
                    if len(fragments) == 1
                    else f"{alias}#projection-{index + 1}",
                    path=[symbol, f"CTE:{alias}"],
                    start_line=statement.start_line,
                    end_line=statement.end_line,
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                    source_name=source_name,
                )
            )

    root = tree.copy()
    if root.args.get("with_") is not None:
        root.set("with_", None)
    root_query = root if isinstance(root, exp.Select) else root.args.get("expression")
    if isinstance(root_query, exp.Select):
        fragments = _projection_fragments(
            root_query,
            render=lambda query: query.sql(dialect=dialect, pretty=True) + ";",
            max_tokens=max_tokens,
            count_tokens=count_tokens,
        )
        for index, code in enumerate(fragments):
            segments.extend(
                _bounded_normalized_segments(
                    code,
                    tree=root_query,
                    dialect=dialect,
                    symbol=symbol
                    if len(fragments) == 1
                    else f"{symbol}#projection-{index + 1}",
                    path=[symbol, "ROOT"],
                    start_line=statement.start_line,
                    end_line=statement.end_line,
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                    source_name=source_name,
                )
            )
    elif not segments:
        normalized = root.sql(dialect=dialect, pretty=True) + ";"
        segments.extend(
            _bounded_normalized_segments(
                normalized,
                tree=root,
                dialect=dialect,
                symbol=symbol,
                path=[symbol],
                start_line=statement.start_line,
                end_line=statement.end_line,
                max_tokens=max_tokens,
                count_tokens=count_tokens,
                source_name=source_name,
            )
        )
    return segments


def chunk_sql_source(
    code_text: str,
    max_tokens: int,
    count_tokens: CountTokens,
    *,
    dialect: str = "oracle",
    source_name: str | None = None,
) -> list[CodeSegment]:
    """Split SQL statements/CTEs/projections while retaining AST metadata."""

    max_tokens = max(1, int(max_tokens))
    body, fence_language, fence_offset = unwrap_code_fence(code_text)
    preferred = normalize_sql_dialect(fence_language, normalize_sql_dialect(dialect))
    if not looks_like_sql(code_text):
        return make_fallback_segments(
            body,
            language="unknown",
            symbol="<unknown>",
            max_tokens=max_tokens,
            count_tokens=count_tokens,
            start_line=1 + fence_offset,
            parse_status="not_sql",
        )

    try:
        statements = _split_statements(body, preferred)
    except (SqlglotError, TypeError, ValueError, IndexError) as exc:
        logger.debug("sql_tokenization_failed", error=str(exc))
        statements = [_Statement(body, 1, body.count("\n") + 1)]

    segments: list[CodeSegment] = []
    for index, statement in enumerate(statements):
        if statement.procedural:
            adjusted = _Statement(
                statement.text,
                statement.start_line + fence_offset,
                statement.end_line + fence_offset,
                procedural=True,
            )
            segments.extend(
                _procedural_segments(
                    adjusted,
                    dialect=preferred,
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                    source_name=source_name,
                )
            )
            continue
        tree, parsed_dialect = _parse_statement(statement.text, preferred)
        if tree is None:
            segments.extend(
                make_fallback_segments(
                    statement.text,
                    language="sql",
                    symbol=f"<unparseable-sql:{index + 1}>",
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                    start_line=statement.start_line + fence_offset,
                    parse_status="syntax_error",
                    context=(
                        "[CODE CONTEXT]\nLanguage: sql\n"
                        f"Dialect: {preferred}\nParse status: syntax_error"
                    ),
                )
            )
            continue
        adjusted = _Statement(
            statement.text,
            statement.start_line + fence_offset,
            statement.end_line + fence_offset,
        )
        segments.extend(
            _split_parsed_statement(
                adjusted,
                tree,
                parsed_dialect,
                index,
                max_tokens,
                count_tokens,
                source_name,
            )
        )
    return finalize_fragments(segments)

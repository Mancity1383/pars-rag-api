# Structural code chunking

The ingestion pipeline routes code blocks by language and applies a hard token
ceiling to every emitted fragment.

## Architecture

- **Python:** built-in `ast` with exact `lineno`/`end_lineno` spans. Complete
  declarations are retained when they fit. Oversized classes, functions, and
  control-flow nodes are recursively split on direct statement children, then
  adjacent small siblings are merged. Enclosing declarations and control
  headers stay in `code_context` for retrieval.
- **SQL:** SQLGlot tokenizer and dialect-aware AST. Tokenizer offsets split
  statements without breaking semicolons inside literals. Oversized queries are
  split by CTE and projection group. Qualified table names are canonicalized
  without aliases. Oracle-style procedure/function/trigger/package blocks are
  kept intact across internal semicolons and expose partial-AST dependencies.
- **Damaged or unsupported code:** a deterministic line/character fallback
  still guarantees the token ceiling and marks `parse_status`/`is_fallback`.
- **Embedding safety:** part of the code policy is reserved for structural
  context so the encoder does not routinely truncate the code payload.

The original chunk text remains clean for generation. Retrieval-only context is
stored in metadata and prepended only when producing embedding content.

## Metadata

All code chunks expose language, symbol, node kind, line span, structural path,
definitions, references, calls, fragment ordinal, parse status, and exact-source
status. Python additionally exposes imports, decorators, base classes, nested
class path, and docstrings. SQL additionally exposes dialect, source tables,
write/definition targets, columns, output aliases, CTEs, and functions.

## Configuration

```dotenv
AST_CODE_CHUNKING_ENABLED=true
CHUNK_CODE_MAX_TOKENS=480
SQL_CODE_DIALECT=oracle
CODE_CONTEXT_RESERVE_TOKENS=96
```

`SQL_CODE_DIALECT` accepts SQLGlot names/common aliases such as `oracle`,
`postgres`, `mysql`, `tsql`, `bigquery`, `snowflake`, `spark`, and `sqlite`.

## Verification

Run the deterministic engineering benchmark:

```powershell
.\.venv\Scripts\python.exe -m evaluation.code_chunking_benchmark --budget 96
.\.venv\Scripts\python.exe -m evaluation.code_chunking_benchmark source.py report.sql --budget 128
```

It compares structural chunking with a fixed-window fallback and reports hard
budget violations, parser fallbacks, Python declaration recall, SQL table
metadata recall, chunk count, and elapsed time. It is a regression guardrail;
the paper's final claim still requires corpus-level retrieval and QA evaluation.

Run focused tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --noconftest tests/test_code_chunking_structural.py `
  tests/test_code_chunking_benchmark.py tests/test_chunking_upgrades.py `
  tests/test_advanced_chunking.py
```

## Design evidence

- cAST recursively splits oversized AST nodes and merges compatible siblings:
  <https://aclanthology.org/2025.findings-emnlp.430/>
- A 2026 controlled study finds function-only chunking weaker than broader
  structural/window strategies and identifies sliding windows and cAST as
  Pareto-efficient choices: <https://arxiv.org/abs/2605.04763>
- Python AST source spans: <https://docs.python.org/3.12/library/ast.html>
- SQLGlot AST and dialect support: <https://sqlglot.com/sqlglot.html>
- AST-based schema retrieval for Text-to-SQL:
  <https://aclanthology.org/2024.emnlp-main.449/>

Tree-sitter remains the planned generic-language fallback. Python's standard AST
and SQLGlot are preferred here because they provide richer native metadata for
the two explicitly supported languages without another parser runtime.

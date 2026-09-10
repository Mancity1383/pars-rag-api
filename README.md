# Pars RAG API

A local, single-user FastAPI backend for structure-aware Persian-English RAG over
PDFs, images, office files, spreadsheets, text, HTML, JSON, and source code.

The pipeline combines page-level PDF routing, OCR quality gates, hierarchical and
structure-preserving chunking, hybrid Oracle vector/text retrieval, bounded
context construction, citation verification, and constrained text-to-SQL for
spreadsheet analytics.

> **مستندات فارسی پروژه:** [کتابچهٔ معماری و راهنمای همهٔ بخش‌های RAG](docs/fa/README.md)
> — [راهنمای جامع انتخاب و نصب](docs/INSTALLATION_GUIDE_FA.md)
> — [نصب Native Windows قدم‌به‌قدم](docs/SETUP_FA.md)
> — [فهرست کامل کتابخانه‌ها و profileهای نصب](docs/DEPENDENCIES_FA.md)

## What runs where

| Component | Required | Purpose |
|---|---:|---|
| Python 3.12 API | Yes | FastAPI, ingestion, retrieval, generation |
| Oracle Database with VECTOR support | Yes | Metadata, chunks, vectors, Oracle Text, spreadsheet rows |
| Tooka embedding model | Yes | 1024-dimensional Persian-English embeddings |
| BGE reranker | Yes | Mandatory cross-encoder reranking of retrieved candidates |
| Multilingual NLI model | Yes | Claim-to-evidence citation verification and contradiction detection |
| OpenAI-compatible chat provider | For QA | Answer generation and optional enrichment |
| Redis + Celery worker | Optional | Native setup uses explicit inline ingestion |
| Tesseract/Poppler | Recommended for PDFs | OCR and document conversion fallbacks |
| Docling/PaddleOCR/DeepDoc | Optional | Heavier layout and OCR fallbacks |

Oracle is intentionally external to this Compose stack. Provide a reachable
Oracle AI Database Free 26ai or Oracle 23ai RU 23.6+ before initializing the
schema.

## Fastest Windows setup

```powershell
git clone https://github.com/Mancity1383/pars-rag-api.git
cd pars-rag-api
py -3.12 scripts/bootstrap.py --profile standard --models required
notepad .env
```

Set at least `ORACLE_*`, `BLUEMINDS_API_KEY`, and
`INGESTION_EXECUTION_MODE=inline` in `.env`, then run:

```powershell
.\scripts\run.ps1 -Mode oracle
.\scripts\run.ps1 -Mode api -Reload
```

Open:

- API health: <http://127.0.0.1:8000/health>
- Interactive API docs: <http://127.0.0.1:8000/docs>

Run the readiness check at any time:

```powershell
.\scripts\run.ps1 -Mode check -StrictCheck
```

The quick path starts the core API. For the complete toolchain, frontend and
CPU/RTX 4060 PDF routing, use the preflight-first installer in
[the full Windows setup](docs/SETUP_FA.md#5-نصب-کامل-خودکار).
For an on-site 8 GB GPU installation, follow the concise
[RTX 4060 checklist](docs/RTX4060_INSTALL_CHECKLIST_FA.md).

The recommended local path is native Windows and does not install Docker,
Redis, WSL, or a separate Celery worker. The Compose files remain only for
advanced maintainers who intentionally choose a distributed deployment.

## Common commands

```powershell
# API (native)
.\scripts\run.ps1 -Mode api -Reload

# Targeted offline tests
.\.venv\Scripts\python.exe -m pytest -m "unit or contract" -q

# Real local PDF -> parser -> retrieval -> context -> citation smoke test
.\.venv\Scripts\python.exe scripts/smoke_real_pdf_rag.py path\to\document.pdf --query "your query"

# Disposable API-level PDF -> Oracle ingestion -> 3 grounded QA checks -> cleanup
.\.venv\Scripts\python.exe scripts/smoke_api_pdf_qa.py path\to\document.pdf --report tmp\pdf-rag-smoke-report.json

# Two real Excel files -> API ingestion -> 20 exact Text-to-SQL checks -> cleanup
.\.venv\Scripts\python.exe scripts/smoke_api_spreadsheet_sql.py --timeout 600 --report tmp\spreadsheet_sql_20q_report.json

# Lint/type-check (requires the dev profile)
.\.venv\Scripts\python.exe -m ruff check src scripts tests
.\.venv\Scripts\python.exe -m mypy
```

## Repository layout

```text
src/routes/                 HTTP API
src/rag/ingestion/          parsing, OCR, chunking, enrichment
src/rag/retrieval/          search, reranking, context, citations, text-to-SQL
src/services/               Oracle, LLM, Celery, local identity/storage
evaluation/                 research datasets, annotation and benchmarks
tests/                      unit, contract and opt-in integration tests
scripts/                    setup, model download, checks and simulations
docs/                       subsystem and setup documentation
```

See [docs/SETUP_FA.md](docs/SETUP_FA.md) for hardware guidance, Oracle setup,
OCR profiles, troubleshooting, and the complete first-run checklist.

برای مقایسهٔ قابلیت‌های فارسی با پروژه‌های موجود،
[مزیت‌های Pars RAG برای زبان فارسی](docs/PERSIAN_RAG_ADVANTAGES_FA.md) و برای
موضوع، شواهد و قدم‌های باقی‌ماندهٔ مقاله،
[برنامهٔ پژوهشی ParsIngest-RAG](evaluation/PARSING_ROUTER_RESEARCH_2026.md) را
ببینید.

The latest reviewed real-workbook Text-to-SQL results are documented in
[evaluation/results/spreadsheet_text_to_sql_real_smoke.md](evaluation/results/spreadsheet_text_to_sql_real_smoke.md).

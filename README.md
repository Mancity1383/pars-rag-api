# Pars RAG API

A local, single-user FastAPI backend for structure-aware Persian-English RAG over
PDFs, images, office files, spreadsheets, text, HTML, JSON, and source code.

The pipeline combines page-level PDF routing, OCR quality gates, hierarchical and
structure-preserving chunking, hybrid Oracle vector/text retrieval, bounded
context construction, citation verification, and constrained text-to-SQL for
spreadsheet analytics.

> **مستندات فارسی پروژه:** [کتابچهٔ معماری و راهنمای همهٔ بخش‌های RAG](docs/fa/README.md)
> — [نصب و اجرای قدم‌به‌قدم](docs/SETUP_FA.md)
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
| Redis + Celery worker | Recommended | Durable background ingestion; API has an inline fallback |
| Tesseract/Poppler | Recommended for PDFs | OCR and document conversion fallbacks |
| Docling/PaddleOCR/DeepDoc | Optional | Heavier layout and OCR fallbacks |

Oracle is intentionally external to this Compose stack. Provide a reachable
Oracle 23ai/compatible database before initializing the schema.

## Fastest Windows setup

```powershell
git clone https://github.com/Mancity1383/pars-rag-api.git
cd six-figure-rag-api
py -3.12 scripts/bootstrap.py --profile standard --models required
notepad .env
```

Set at least `ORACLE_*` and `BLUEMINDS_API_KEY` in `.env`, then run:

```powershell
docker compose up -d redis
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

The quick path starts the core API. The configured `predictive` PDF strategy
also needs the separate Paddle layout environment and PP-DocLayout-S model in
[setup section 9](docs/SETUP_FA.md#9-paddleocr-و-layout-پیشرفته). Until those
are installed, the PDF dispatcher can use later fallback strategies, but the
strict check correctly reports `pdf-preflight` as not ready. If page routing is
intentionally omitted, remove `predictive` from `PDF_PARTITION_STRATEGIES`.

## Docker setup

First create and edit `.env`. The model is mounted from the host so it is not
baked into the image:

```powershell
Copy-Item .env.sample .env
# Edit .env before continuing.
docker compose build
docker compose run --rm api python scripts/download_models.py embedding reranker nli
docker compose up -d
docker compose exec api python init_oracle_db.py
```

Docker maps `ORACLE_HOST` to `host.docker.internal`; Oracle must be reachable on
the host at the configured port.

The default image is Linux, while the vendored GlyphRush executable and the
separate Paddle environment are Windows-local. For PDF ingestion in the stock
Compose stack, set `PDF_PARTITION_STRATEGIES` to
`ensemble,adaptive,hi_res,pypdf,tesseract,auto,ocr_only,fast`. To run the
page-adaptive cascade in Docker, supply a Linux GlyphRush binary plus an
in-container PP-DocLayout-S runtime and update the `PDF_PREFLIGHT_*` paths. See
[the complete setup guide](docs/SETUP_FA.md#محدودیت-pdf-router-در-image-پیشفرض-docker).

## Common commands

```powershell
# API (native)
.\scripts\run.ps1 -Mode api -Reload

# Celery worker (native, separate terminal)
.\scripts\run.ps1 -Mode worker

# Redis only
.\scripts\run.ps1 -Mode redis

# Full Docker stack (Oracle remains external)
.\scripts\run.ps1 -Mode docker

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

# Pre-push repository audit
.\.venv\Scripts\python.exe scripts/github_readiness.py --history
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

## Important publication notes

- `.env`, uploads, downloaded models, raw research PDFs, generated annotation
  page images, and benchmark caches are ignored by Git.
- Do not commit customer documents or API/database credentials.
- Keep the generated `poetry.lock` committed; update it only when dependencies change.
- This checkout still has a historical Tooka Git LFS reference. If publishing
  as a new repository and you do not want to upload that LFS object, create a
  clean source-only history or remove it from history before the first push.
- No open-source license is declared yet. Choose a license before accepting
  external reuse or contributions.

See [docs/SETUP_FA.md](docs/SETUP_FA.md) for hardware guidance, Oracle setup,
OCR profiles, troubleshooting, and the complete first-run checklist.

The latest reviewed real-workbook Text-to-SQL results are documented in
[evaluation/results/spreadsheet_text_to_sql_real_smoke.md](evaluation/results/spreadsheet_text_to_sql_real_smoke.md).

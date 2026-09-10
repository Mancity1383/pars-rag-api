# Budget-aware PDF preflight cascade

Production routing is a fail-safe page-level cascade:

```text
PDF
  -> GlyphRush inspection
  -> cheap PyMuPDF text/geometry profile
       -> broken text, scan, rotation: fallback
       -> confident table/form/columns: layout
       -> clean simple page: native_fast
       -> ambiguous page: PP-DocLayout-S
            -> structural regions: layout
            -> simple visual layout: native_fast
  -> parse selected page groups
  -> post-parse quality verification and page-only repair
```

The visual model is not run on every page. The default hard ceiling is the
smaller of 12 pages or 8% of a document. Hard OCR failures never enter the
visual stage and can never be downgraded. Pages deferred by the visual budget
keep a conservative parser route.

## Parser routes

| Route | Parser | Intended pages |
|---|---|---|
| `native_fast` | PyMuPDF native blocks | healthy, structurally simple text-layer pages |
| `layout` | PyMuPDF4LLM + Layout | tables, forms, columns, figures and mixed reading order |
| `fallback` | adaptive parser/OCR | scans, broken encodings, rotations and unsupported hard failures |

The normal post-parse quality gate still checks every non-fallback result.
Weak output and missing predicted tables are reparsed only for the affected
pages with the adaptive fallback parser.

## Local runtime

Paddle runs in a separate environment so it cannot change the API's Torch,
Unstructured or NumPy dependency graph. The tested Windows environment is:

```text
Python 3.12.5
paddlepaddle-gpu 3.3.0
paddleocr 3.7.0
paddlex 3.7.2
pymupdf 1.28.2
```

The recommended CPU setup installs the isolated environment:

```powershell
.\scripts\setup_paddleocr_cpu.ps1
```

For GPU, use `setup_paddleocr_gpu.ps1` with the CUDA profile supported by that
script. The Windows CUDA 12.6 profile pins
`paddlepaddle-gpu==3.3.0`, `paddleocr==3.7.0`, and `paddlex==3.7.2` in the
separate Paddle environment. On an 8 GB GPU, keep Docling and citation NLI on
CPU; if concurrent workloads exhaust VRAM, move the reranker to CPU before
changing the layout/OCR route.

Download the official PP-DocLayout-S snapshot into the configured project path:

```powershell
.\.venv\Scripts\python.exe scripts\download_models.py paddle-layout
```

The resulting directory is:

```text
models/paddlex/official_models/PP-DocLayout-S
```

That directory is ignored by Git. The model snapshot and its Apache-2.0 model
card are published at <https://huggingface.co/PaddlePaddle/PP-DocLayout-S>.
Production should use the local model path instead of relying on request-time
downloads. `pdftoppm` from Poppler must be on
`PATH`; it renders only the uncertain pages into a temporary directory.

## Configuration

```dotenv
PDF_PARTITION_STRATEGIES=predictive,ensemble,docling,adaptive,hi_res,pypdf,tesseract,auto,ocr_only,fast
PDF_PREFLIGHT_BACKEND=cascade
PDF_PREFLIGHT_GLYPHRUSH_BIN=tools/glyphrush/windows-x64/glyphrush.exe
PDF_PREFLIGHT_TIMEOUT_SECONDS=180

PDF_PREFLIGHT_VISUAL_BACKEND=pp-doclayout-s
PDF_PREFLIGHT_VISUAL_PYTHON=../.venv-paddleocr/Scripts/python.exe
PDF_PREFLIGHT_VISUAL_WORKER_SCRIPT=src/rag/ingestion/paddle_layout_worker.py
PDF_PREFLIGHT_VISUAL_MODEL_DIR=models/paddlex/official_models/PP-DocLayout-S
PDF_PREFLIGHT_VISUAL_MODEL_NAME=PP-DocLayout-S
PDF_PREFLIGHT_VISUAL_DEVICE=cpu
PDF_PREFLIGHT_VISUAL_THRESHOLD=0.35
PDF_PREFLIGHT_VISUAL_RENDER_SCALE=1280
PDF_PREFLIGHT_VISUAL_MAX_PAGES=12
PDF_PREFLIGHT_VISUAL_MAX_FRACTION=0.08
```

The worker is persistent inside each API/Celery process, so the roughly
10-second model load occurs once rather than once per document. On the current
machine one warm CPU request took about 0.99 seconds for a rendered page, while
the tested GPU request was about 1.1 seconds and competed with embedding and
reranking. Re-benchmark before changing this setting to `gpu:0`.

`PDF_PREFLIGHT_VISUAL_BACKEND=doclayout-yolo` is also implemented by the same
worker contract. It requires the `doclayout-yolo` package and a local `.pt`
weight supplied through `PDF_PREFLIGHT_VISUAL_MODEL_DIR`; it was not selected
for production until it is benchmarked on the same Gold set.

## Benchmark

Run the retained comparison from the repository root:

```powershell
& '..\.venv-paddleocr\Scripts\python.exe' evaluation\scripts\benchmark_pdf_preflight_predictors.py `
  --backends glyphrush,cascade-pp-doclayout-s `
  --runs 1 `
  --output-json evaluation\results\pdf_preflight_predictor_benchmark.json `
  --output-markdown evaluation\results\pdf_preflight_predictor_benchmark.md
```

Current retained local benchmark result on 32 PDFs / 2,120 pages, with 13 accepted
human routing labels:

| Predictor | Exact | Under-route | Over-route | Weighted loss | Vision pages | Median ms/page |
|---|---:|---:|---:|---:|---:|---:|
| GlyphRush | 53.8% | 1 | 5 | 9 | 0 | 6.629 |
| Cascade + PP-DocLayout-S | 84.6% | 0 | 2 | 2 | 79 (3.7%) | 50.180 |

In the current policy, exact route accuracy improved by 30.8 percentage points
and the remaining unsafe under-route was removed. The two misses are conservative
`layout -> fallback` decisions on image-only forms that GlyphRush marks as
requiring OCR; the cascade intentionally refuses to downgrade those pages.

This is still a purposive 13-page pilot with no `native_fast` Gold examples.
It validates the safety logic but is not a final population estimate. Expand
the Gold set with native/simple pages and repeat the document-disjoint
benchmark before claiming general accuracy in a paper.

The earlier predictor-selection run compared pdf-inspector with a previous
GlyphRush policy. Its values are retained as historical context in the
[research status document](../evaluation/PARSING_ROUTER_RESEARCH_2026.md),
not as a directly comparable row in the current table.

## Failure behavior

- Unknown GlyphRush routes and broken text layers fail to `fallback`.
- A visual worker timeout/crash cannot leave a suspicious page on
  `native_fast`; it becomes at least `layout`.
- A hard OCR page is never visually downgraded.
- If the visual budget is exhausted, conservative routes are retained.
- Native/layout parser exceptions and post-parse quality failures repair only
  the affected pages with `fallback`.
- Worker commands use argument arrays and `shell=False`.

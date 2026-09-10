# RAG evaluation

گزارش‌های نگهداری‌شده و canonical عبارت‌اند از:

- [برنامه و وضعیت پژوهش Parser Router](PARSING_ROUTER_RESEARCH_2026.md)
- [پایلوت parser نسخهٔ ۲](results/pdf_parser_pilot_v2.md)
- [benchmark واحد preflight predictor](results/pdf_preflight_predictor_benchmark.md)
- [benchmark کامل embedding فارسی: Tooka و Matina](results/embedding_benchmark_full.md)
- [آزمون واقعی Spreadsheet Text-to-SQL](results/spreadsheet_text_to_sql_real_smoke.md)

گزارش smoke embedding، پایلوت parser نسخهٔ ۱ و گزارش جداگانهٔ cascade حذف
شده‌اند؛ نتیجه‌های معتبر یا تاریخی لازم در فایل‌های بالا ادغام شده‌اند.

Install the reproducible development profile before running evaluation or
parser benchmarks. It includes the runtime, Docling, test tools, and the
`evaluation` dependency group:

```powershell
py -3.12 scripts/bootstrap.py --profile dev --models required
```

Run subsequent commands with `.\.venv\Scripts\python.exe` so they use the
locked project environment.

## Verified real-workbook Text-to-SQL smoke test

The repository includes two small public Excel fixtures and a disposable API-level
runner with ten analytical questions per workbook:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_api_spreadsheet_sql.py `
  --timeout 600 `
  --report tmp\spreadsheet_sql_20q_report.json
```

The verified 2026-09-07 run passed all 188 ingestion, exact-value, SQL-safety,
verification, provenance, document-scope, and planner-observability checks. Three
queries used the deterministic planner and 17 used the LLM fallback. The complete
question-level results, timings, discovered failure modes, fixes, source hashes,
and interpretation limits are recorded in the
[Persian real-workbook report](results/spreadsheet_text_to_sql_real_smoke.md).

The JSON report is a reproducible temporary artifact and is intentionally ignored
by Git. The Markdown report is the reviewed persistent record.

The benchmark runner is offline and deterministic by default:

```powershell
.\.venv\Scripts\python.exe evaluation/scripts/run_evaluation.py `
  --dataset evaluation/datasets/benchmark_smoke.json `
  --output-dir evaluation/results
```

It writes `results.csv`, `report.md`, `summary.svg`, and `coverage.json`. Optional modes are
explicit:

```powershell
# Semantic similarity through the configured local Tooka embedding model.
.\.venv\Scripts\python.exe evaluation/scripts/run_evaluation.py --local-embeddings

# LLM-as-a-judge through the project's main configured API and rate limiter.
.\.venv\Scripts\python.exe evaluation/scripts/run_evaluation.py --live-judge
```

No OpenAI embedding is constructed by the evaluator. Live judging is not a
replacement for deterministic checks or human labels.

The model-free run reports `lexical_grounding` and
`lexical_answer_similarity`; it deliberately does not label either proxy as
faithfulness. With `--local-embeddings`, Tooka measures answer-to-context
support relative to reference-answer-to-context support for the same record,
then combines that calibrated ratio with exact number/identifier checks to
produce `faithfulness`. Raw cosine values remain available for diagnostics but
are not treated as percentage-quality scores. The optional project LLM judge
can replace the final score for calibrated release decisions.

`noise_robustness` requires paired records carrying the same `noise_group` and
the variants `clean` and `noisy`. It measures answer consistency and quality
retention; retrieval precision is reported separately and is not folded into
robustness.

For reliable context precision, label `expected_chunk_ids` and
`retrieved_chunk_ids`. Source-level labels are retained as a coarser fallback.

Production benchmarks should contain held-out, human-reviewed records across
Persian, English, and mixed content; native and scanned PDF; DOCX; spreadsheets;
tables; images; exact identifiers; calculations; multi-document questions; and
unanswerable questions. Do not tune prompts on the `test` split.

Coverage profiles make those requirements executable:

- `minimum`: at least 50 records for a basic quality check;
- `development`: at least 100 balanced records for iteration;
- `release`: at least 300 held-out records for a release gate.

The `release` profile is a real quality gate, not only a dataset-size check. It
requires `split: "test"`, references, Tooka embeddings or the project judge,
and enforces minimum faithfulness, answer relevance, retrieval, citation,
abstention, numeric/identifier grounding, and noise scores. It also enforces a
15-second default p95 latency ceiling. Override a project-specific ceiling with
`--fail-over latency_p95_ms=VALUE` only when the production SLO is documented.

The profiles check Persian/English balance, answerable/unanswerable coverage,
PDF/DOCX/XLSX/table representation, multi-step and comparison questions,
multi-source retrieval, exact citations, hard retrieval, noise, and typos.

## Build a benchmark from the current project

Generate grounded gold questions from real Oracle chunks. The generator uses
the configured project LLM, keeps the answers tied to the sampled evidence,
and refuses to pass the selected coverage profile unless the project contains
enough document diversity:

```powershell
.\.venv\Scripts\python.exe evaluation/scripts/generate_gold_question_bank.py `
  --project-id PROJECT_UUID `
  --profile development `
  --output evaluation/datasets/project_gold_questions.json
```

Generation is resumable. Every accepted LLM record is written atomically to a
`.checkpoint.json` file beside the requested output. If the provider returns a
429/502, malformed JSON, or an incomplete batch, rerun the same command and
only missing cases are requested. The checkpoint is removed after the complete
gold dataset and coverage report are safely written.

Run those questions through the live RAG pipeline:

```powershell
.\.venv\Scripts\python.exe evaluation/scripts/collect_data.py `
  --project-id PROJECT_UUID `
  --questions evaluation/datasets/project_gold_questions.json `
  --output evaluation/datasets/project_live_run.json
```

Before the first retrieval call, the collector verifies that every expected
chunk still belongs to the active document generation and that its content,
revision, parent/section structure, and generation match the fingerprint saved
when the Golden record was created. A Golden file generated before this
contract must be regenerated after re-indexing; matching chunk IDs alone are
not sufficient. Answerable table records also require an explicit
`metadata.human_reviewed=true`, because one locally correct table row does not
prove that a filtered lookup or aggregate is globally unambiguous. The
`--allow-legacy-evidence` and `--allow-unreviewed-tables` switches exist only
for diagnostics and must not be used for release measurements.

Evaluate the collected answers, retrieval, file/page/chunk citations, noise
robustness, and dataset coverage:

```powershell
.\.venv\Scripts\python.exe evaluation/scripts/run_evaluation.py `
  --dataset evaluation/datasets/project_live_run.json `
  --output-dir evaluation/results/project-development `
  --coverage-profile development `
  --require-reference `
  --local-embeddings `
  --live-judge
```

Each run now writes `manifest.json` with the dataset SHA-256, Git commit,
Python/platform details, arguments, thresholds, and machine-readable PASS/FAIL.

Use `--profile minimum`, `development`, or `release` to target roughly 50,
120, or 320 generated base cases. Noise and typo pairs can make the final
record count slightly higher. Release generation marks every record as held-out
`test`; never use that file for prompt or retrieval tuning. `--allow-coverage-gaps` is available only for
diagnosing a project whose uploaded document types cannot satisfy a profile.

## Source files required for a release benchmark

Use at least **24 independently authored files** and preferably **30-40**. The
goal is document diversity, not raw gigabytes. A practical release corpus is
roughly **150-500 MB** after upload and should contain enough usable text/table
chunks to build at least 320 human-reviewed held-out records.

| Source type | Minimum files | Recommended files | Practical size per file | Required variation |
|---|---:|---:|---:|---|
| Native PDF | 6 | 8-12 | 1-20 MB | short/long, headings, lists, tables, multi-column |
| Scanned PDF | 4 | 5-8 | 3-40 MB | clean/noisy scans, rotated pages, Persian and English OCR |
| DOCX | 5 | 6-10 | 100 KB-10 MB | paragraphs, lists, headers/footers, embedded images/tables |
| XLSX | 5 | 6-10 | 100 KB-25 MB | multiple sheets, formulas, dates, IDs, sparse and wide tables |
| Image-heavy/mixed documents | 4 | 5-8 | 1-30 MB | diagrams, charts, captions, screenshots, mixed text/image pages |

Across the final records, keep at least 40% Persian and 40% English; use the
remaining 20% for mixed Persian/English content. Include at least 12%
unanswerable, 12% table, 12% multi-step, 12% comparison, 12% multi-source, 15%
exact citation, 12% hard-retrieval, 10% clean/noisy pairs, and 8% typo cases.
Every answerable record needs a reviewed reference answer, exact document and
chunk IDs, and page/file citations. Keep duplicate templates, near-identical
files, and records derived from the same paragraph in the same group so they
cannot leak across datasets.

For final release, use a dedicated corpus not used during development. A good
target is **320-360 held-out records**: 300 is the hard minimum and the extra
records provide margin when human review rejects weak or duplicate questions.

Canonicalize and split a curated JSON/JSONL dataset:

```powershell
.\.venv\Scripts\python.exe evaluation/scripts/generate_benchmark_dataset.py `
  --input evaluation/datasets/curated.jsonl `
  --output evaluation/datasets/benchmark.json `
  --test-ratio 0.25
```

Collect a live run only when Oracle and the main LLM API are intentionally in
scope:

```powershell
.\.venv\Scripts\python.exe evaluation/scripts/collect_data.py `
  --project-id PROJECT_UUID `
  --questions evaluation/datasets/questions.json `
  --output evaluation/datasets/live_run.json
```

The collector passes retrieved images and tables through the same grounded
prompt path as production. If a question record supplies `chat_history`, it
also applies the production contextual-query rewrite and records the effective
query in metadata.

## Persian embedding model comparison (FaMTEB)

`benchmark_embedding_models.py` compares local SentenceTransformer models on
the same public Persian retrieval corpus. It uses exact cosine search,
nDCG@10, MAP@100, MRR@10, Recall@K, paired bootstrap confidence intervals,
and a paired randomization test. Tooka's required asymmetric retrieval prefixes
are an explicit profile rather than hidden preprocessing.

```powershell
.\.venv\Scripts\python.exe -m evaluation.scripts.benchmark_embedding_models `
  --model deployed=tooka_local_model `
  --model tooka-v2=tooka_local_model `
  --model matina=models/matina_sentence_embedding `
  --profile deployed=plain `
  --profile tooka-v2=tooka-v2 `
  --profile matina=symmetric `
  --output evaluation/results/embedding_benchmark.json
```

The full Matina model must already be present locally. Its official repository
is gated and its CC-BY-NC-4.0 terms prohibit commercial use. A README-only
partial download fails closed. The completed full-corpus result is recorded in
[`embedding_benchmark_full.md`](results/embedding_benchmark_full.md).
`--smoke-max-documents` is available for code validation, but its sampled-corpus
scores are labeled diagnostic and must not be reported as benchmark results.

## PDF page-router dataset and training

Collect cheap page features plus measured adaptive/Docling outcomes. Use
`--per-page-timing` for the final cost study; batch-average timing is faster for
initial data inspection.

```powershell
.\.venv\Scripts\python.exe -m evaluation.scripts.collect_pdf_router_dataset `
  D:\redacted-pdf-corpus `
  --output evaluation/datasets/pdf_router_pages.jsonl `
  --languages fas,eng `
  --per-page-timing
```

The collector labels its automatic text/structure utility as a proxy. Add
reference- or human-derived `gold_utility` to each candidate outcome before a
paper-quality training run; evaluating a model against its own heuristic proxy
is circular.

For a bounded, resumable smoke pilot, use a page-selection manifest. This also
collects an OCR-first Tesseract outcome and checkpoints after every document:

```powershell
.\.venv\Scripts\python.exe -m evaluation.scripts.collect_pdf_router_dataset `
  --selection-manifest evaluation/datasets/pdf_parser_pilot_v1.selection.json `
  --output evaluation/datasets/pdf_parser_pilot_v2.jsonl `
  --languages fas,eng `
  --parsers adaptive,docling,tesseract `
  --per-page-timing `
  --resume

.\.venv\Scripts\python.exe -m evaluation.scripts.summarize_pdf_parser_pilot `
  --input evaluation/datasets/pdf_parser_pilot_v2.jsonl `
  --output-json evaluation/results/pdf_parser_pilot_v2.json `
  --output-markdown evaluation/results/pdf_parser_pilot_v2.md
```

The selection file is purposive and the resulting utility is still an
automatic proxy. It is suitable for finding parser failures and estimating
annotation scope, not for significance tests or paper claims.

Build the blinded 13-page annotation-development pack with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.scripts.build_pdf_annotation_pack `
  --selection-manifest evaluation/datasets/pdf_parser_pilot_v1.selection.json `
  --pilot-jsonl evaluation/datasets/pdf_parser_pilot_v1.jsonl `
  --output-dir evaluation/annotation/pdf_parser_pilot_v1
```

The pack stores Poppler-rendered page images, immutable hashes, a native-text
typing aid that is explicitly not gold, and empty fields for transcription,
structure, reading order, double annotation, and adjudication. Parser outputs
are omitted from the annotation view to reduce bias.

The original pack prepared independently shuffled A/B assignments. For the
current project pilot, the owner accepted completed Annotator A as the sole
human reference. Build and validate the canonical single-annotator gold with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.scripts.finalize_pdf_single_annotation `
  --source evaluation/annotation/pdf_parser_pilot_v1/double_annotation/annotator_a.jsonl `
  --output evaluation/annotation/pdf_parser_pilot_v1/gold/annotator_a.gold.jsonl `
  --report-json evaluation/annotation/pdf_parser_pilot_v1/gold/readiness_report.json `
  --report-markdown evaluation/annotation/pdf_parser_pilot_v1/gold/readiness_report.md `
  --accepted-slot A
```

Annotate the assignments through the local, parser-blinded GUI instead of
editing normalized bounding boxes by hand:

```powershell
.\.venv\Scripts\python.exe -m evaluation.scripts.serve_pdf_annotation `
  --pack-dir evaluation/annotation/pdf_parser_pilot_v1/double_annotation `
  --slot A --port 8765 --open-browser
```

No slot B run is required for this pilot. The Persian workflow, backup recovery,
single-annotator finalization and completion checklist are documented in
`evaluation/ANNOTATION_UI_GUIDE_FA.md`.

The gate validates normalized bounding boxes, complete reading order, table
grids and spans, provenance, and immutable image hashes. It explicitly records
that no inter-annotator agreement or adjudication is available and never
promotes machine drafts to human gold.

```powershell
.\.venv\Scripts\python.exe -m evaluation.scripts.train_pdf_page_router `
  --input evaluation/datasets/pdf_router_pages.gold.jsonl `
  --output models/pdf_page_router.joblib `
  --metrics-output evaluation/results/pdf_page_router_cv.json
```

Set `PDF_ROUTER_MODEL_PATH=models/pdf_page_router.joblib` only for a trusted
local artifact. Positive `PDF_ROUTER_BUDGET_UNITS` values enable the hard
per-document upgrade ceiling; zero preserves unlimited quality-triggered
fallbacks. The complete design and publication protocol are documented in
`evaluation/PARSING_ROUTER_RESEARCH_2026.md`.

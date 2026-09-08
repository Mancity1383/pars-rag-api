# ParsIngest-RAG: research and implementation decision (2026-08-24)

## Bottom line

The project can support a defensible paper, but the publishable claim is not
"we built the strongest PDF parser." That claim is unstable and would require
training a large document VLM plus broad public benchmark wins. The stronger,
testable contribution is:

> Under a hard and matched ingestion-compute budget, page-level routing plus a
> structure-preserving verifier improves Persian-English enterprise PDF
> parsing and downstream evidence/citation accuracy over document-level or
> fixed-parser ingestion.

The implementation therefore uses a fast parser as a backbone, predicts the
*incremental utility* of expensive parsers, allocates a hard page budget, and
verifies every upgrade before accepting it. It is a routing system around
strong parsers, not an unvalidated replacement OCR model.

## What the literature changes

1. **AdaParse is the closest prior work.** The MLSys 2025 system selects a
   parser per *document*, combines preference-aligned quality with resource
   requirements, and reports a 17x throughput improvement at comparable
   accuracy. Therefore parser selection or cost awareness alone is not novel.
   The gap here must be page-level heterogeneity, Persian-English enterprise
   PDFs, structure-preserving selection, and downstream citation-grounded RAG.
   Source: [MLSys proceedings](https://proceedings.mlsys.org/paper_files/paper/2025/hash/678773d96b5822e93348aeb5c80d4dc5-Abstract-Conference.html).

2. **Modern page parsers are coarse-to-fine rather than uniformly expensive.**
   MinerU2.5 decouples global layout analysis from targeted high-resolution
   recognition, while PaddleOCR-VL uses a compact 0.9B VLM and dynamic visual
   resolution. These support selective escalation, but also mean the baselines
   must include a current VLM parser where hardware permits. Sources:
   [MinerU2.5](https://arxiv.org/abs/2509.22186),
   [PaddleOCR-VL](https://arxiv.org/abs/2510.14528), and the
   [official PaddleOCR implementation](https://github.com/PaddlePaddle/PaddleOCR).

3. **Selective correction plus rollback is a current design pattern.**
   ParseFixer parses a stable full-page representation, targets high-value
   failures, and verifies/rolls back corrections instead of rewriting healthy
   output. This directly supports keeping the existing deterministic page
   verifier after learned routing. Source:
   [ParseFixer](https://arxiv.org/abs/2606.11977).

4. **A parser score is not enough for a RAG paper.** A 2026 PDF-to-RAG study
   found hierarchy-aware chunking and metadata more consequential than the
   converter choice alone in its domain. Consequently, the primary paper must
   connect parsing to evidence-page recall and claim-level citation support.
   Source: [Applied Sciences article](https://doi.org/10.3390/app16105069).

5. **Visual RAG is a required alternative baseline for image-heavy pages.**
   VDocRAG avoids information lost by text parsing and reports gains on visually
   rich document QA. The proposed system should not claim universal superiority
   without a visual/page-image baseline. Source:
   [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/html/Tanaka_VDocRAG_Retrieval-Augmented_Generation_over_Visually-Rich_Documents_CVPR_2025_paper.html).

6. **Public parsing benchmarks are necessary but not sufficient.**
   OmniDocBench provides end-to-end, task-level, and attribute-level evaluation
   across 19 layout categories and 15 attributes, but its original language
   coverage does not establish Persian enterprise performance. A local Persian
   set must complement, not replace, a public benchmark. Source:
   [OmniDocBench, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.html).

7. **Persian support is backend-specific.** Current Docling documentation maps
   its `arabic` RapidOCR family to Persian and other Arabic-script languages;
   its OCR engines and language combinations have different limitations. The
   routing study must record the exact OCR engine/model, not merely "Docling."
   Source: [Docling OCR engines](https://docling-project.github.io/docling/concepts/OCR/).

8. **Static ingestion is not the only efficient design.** AgenticOCR performs
   query-time, region-selective OCR. It is related but answers a different
   question: dynamic evidence decompression after retrieval versus reusable,
   page-adaptive enterprise indexing. It should be discussed and, if feasible,
   added as an efficiency baseline. Source:
   [AgenticOCR](https://arxiv.org/abs/2602.24134).

## Project audit

The repository already has the correct physical parser stack:

- `pymupdf4llm-layout`: fast primary extraction;
- `adaptive`: page-selective native extraction plus OCR and geometry-aware
  Persian/English reading order;
- `docling`: page-selective layout/table/figure repair;
- quality gates for text, tables, figures, caption binding and reading order;
- section-aware parent-child chunking and source-page metadata;
- retrieval, citation, OCR, table and latency evaluation components.

The missing pieces were a trainable page decision policy, hard budget
allocation, exact page-route provenance, parser timing, leakage-safe model
training, and a dataset-collection path. These are now implemented.

## Implemented routing design

```text
PDF page
  -> cheap native/layout signals + fast parser output
  -> candidate utility prediction (ExtraTrees / HGB / MLP / cold-start rule)
  -> hard budget allocation by safety and expected gain per cost
  -> selected adaptive or Docling parse
  -> text/structure verifier
  -> accept, merge structural donors, or rollback
  -> persist page provenance into chunks and indexed source metadata
```

The predictor uses 28 stable numeric features: page geometry/rotation, native
text size and quality, invalid/long/RTL token ratios, primary text and structure
quality, image coverage, drawing count, expected tables/images/captions,
multi-column evidence, and a scan score. It predicts a bounded routing utility,
not a paper evaluation metric.

Training compares ExtraTrees, histogram gradient boosting, and an MLP. Model
selection uses document-grouped cross-validation and mean routing regret under
parser cost, with MAE only as a tie-break. This is preferable to choosing an
MLP in advance: page datasets are usually tabular and initially small, so the
best family must be established empirically.

The learned artifact is optional and schema-checked. If absent or incompatible,
the runtime falls back to a deterministic policy. An untrusted remote artifact
must never be loaded because `joblib` artifacts are executable Python objects.

## Required experimental protocol

### Dataset

- Split by PDF/document, never by page: development, validation, and locked
  test documents must be disjoint.
- Stratify and report Persian, English, mixed, born-digital, scanned,
  table-heavy, image/chart-heavy, multi-column and rotated/skewed pages.
- Preserve an out-of-organization test slice to measure domain shift.
- Start the pilot with enough pages to populate every stratum; determine the
  final sample size from paired pilot variance rather than an arbitrary total.
- Store stable `document_id`, source page number, page image hash, license and
  redaction status. Do not use parser-generated chunk IDs as gold evidence IDs.

### Gold annotation

- reference text with Persian normalization policy frozen in advance;
- block boxes/types and reading order;
- table HTML/grid structure and merged-cell identity;
- figure/table captions and binding;
- QA evidence at source-page and region/span level;
- claim-to-citation support labels, with double annotation and adjudication on
  a reported subset.

Automatic repository quality scores are suitable only as cold-start proxy
labels. Training and evaluating on the same heuristic score would be circular
and is not publishable evidence of accuracy.

### Baselines

1. true native-only PyMuPDF text-layer parser and PyMuPDF4LLM-layout;
2. all-adaptive/native+OCR;
3. all-Docling with exact engine/model configuration;
4. OCR-first fixed pipeline;
5. document-level router comparable to AdaParse;
6. proposed page-level heuristic router;
7. proposed learned cost-aware router plus verifier;
8. oracle per-page parser, as an upper bound;
9. PaddleOCR-VL or MinerU2.5 on permitted hardware;
10. visual/page-image RAG on the visually rich subset.

### Matched budgets

- Count primary CPU time, candidate CPU/GPU seconds, peak VRAM/RAM, rendered
  pixels or visual tokens, and parser wall time.
- Report hard budget curves rather than one hand-picked operating point.
- Hold retrieval index, embedding model, top-k/reranker, generator, prompt and
  total generation context tokens identical across ingestion variants.
- Warm models before timed trials; report cold-start separately.

### Metrics

- Parsing: CER/normalized edit distance, reading-order metric, layout/block F1,
  table TEDS or grid F1, caption-binding F1, and structure coverage.
- Routing: oracle decision accuracy, routing regret, budget violations, parser
  utilization, verifier rollback rate and calibration error.
- Retrieval: source-page Recall@k, MRR/nDCG and evidence-region recall.
- Answers: answer correctness, claim-level citation precision/recall/F1,
  unsupported-claim rate and abstention accuracy.
- Efficiency: pages/s, p50/p95 latency, CPU/GPU seconds, peak memory and cost.

Use paired bootstrap confidence intervals at the document level and a paired
randomization/permutation test for continuous metrics. Use paired binary tests
for per-question success and correct for multiple subgroup comparisons. Report
effect sizes and intervals, not only p-values.

## Ablations that make the paper credible

- page routing versus document routing;
- learned model versus deterministic rule;
- cost-unaware quality prediction versus gain-per-cost allocation;
- without structure features;
- without Persian/RTL features;
- without verifier/rollback;
- fixed chunks versus structure-aware chunks;
- text-only versus optional visual fallback;
- proxy-label pretraining versus human/reference labels;
- budget and context sensitivity curves.

## Current evidence boundary

The workspace now contains a 32-document, 2120-page seed corpus with source,
hash and rights metadata. Pilot v2 covers 13 purposively selected pages from 9
documents with five outcomes: true native-only PyMuPDF, PyMuPDF4LLM-layout,
adaptive, Docling and OCR-first Tesseract. It separately records preflight,
cold-call and warm in-process latency.

Against the native-only proxy baseline, adaptive was better on 11/13 pages and
equal on 2/13, but its warm median latency was about 23.2 seconds versus 17.9
milliseconds. PyMuPDF4LLM-layout was also better on 11/13 at a 669-millisecond
warm median. This is a useful feasibility signal for cost-aware routing, not an
accuracy result: utility remains a repository proxy, the sample is purposive,
and one Docling scan received near-perfect proxy text quality from only nine
characters.

The pilot found and fixed a real dense-form false positive in both spatial and
textual TOC detection. A blinded 13-page annotation pack contains Poppler
renders, stable hashes, transcription/structure/reading-order fields, and the
original A/B workflow artifacts. Annotator A completed all 13 pages; every row
and immutable image hash passed validation. The project owner explicitly
accepted A as the sole human annotation for this development pilot, so B and
adjudication are no longer active requirements. The canonical dataset records
this as `single_human_annotation_user_accepted`: 13 pages from 9 documents,
32,709 reference characters, 177 text blocks, 6 tables and 6 figures.

The predictor comparison now uses these human page requirements instead of the
automatic parser-utility proxy. GlyphRush remains the selected predictor with
cost-sensitive routing loss 17 versus 48 for pdf-inspector; this is a routing
safety diagnostic, not direct parser accuracy. There is no inter-annotator
agreement estimate, the sample remains purposive, and reference-based parser
metrics plus a larger document-disjoint set are still required before
statistical or downstream RAG claims.

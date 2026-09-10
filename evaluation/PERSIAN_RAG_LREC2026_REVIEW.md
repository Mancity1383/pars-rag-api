# LREC 2026 Persian RAG paper: project crosswalk

Source reviewed: *Advancing Retrieval-Augmented Generation for Persian:
Development of Language Models, Comprehensive Benchmarks, and Best Practices
for Optimization* (LREC 2026).

## What the paper contributes

- MatinaRoberta, continued Persian pretraining of XLM-RoBERTa-Large.
- MatinaSRoberta, a 1024-dimensional Sentence-BERT retriever with a 512-token
  input window.
- Three Persian RAG evaluation domains: PQuad, scientific textbooks, and an
  organizational report.
- Ablations for chunk size, temperature, and summary-assisted indexing.

## Evidence-aware interpretation

The paper is useful, but its reported best values must not be copied as global
defaults:

- No chunk size wins every domain. 1024 is slightly best on PQuad and the
  scientific set, while 512 wins the organizational set. Both sizes exceed a
  512-token encoder unless a separate chunk representation or truncation rule
  is disclosed.
- Temperature 0, 0.25, and 0.5 each win a different domain. The project should
  tune generation temperature on held-out data, not hard-code 0.25.
- Summary indexing improves all three reported domains, but the paper does not
  describe the summary generator, grounding checks, prompt, token budget, or
  leakage controls sufficiently for exact reproduction.
- The embedding table uses a custom weighted top-three score rather than the
  usual nDCG/MRR/MAP family and reports no confidence intervals or significance
  tests.
- The model card lists training sources related to PQuad and MIRACL, so public
  evaluation on overlapping families is not enough to establish generalization.

## Project state and implemented changes

| Paper idea / risk | Existing project state | Decision and implementation |
|---|---|---|
| Dense Persian embedding | Local Tooka-SBERT-V2-Large, 1024 dimensions | Full FaMTEB comparison completed; keep plain Tooka because Matina did not show a statistically reliable improvement and is non-commercially licensed. |
| Correct encoder protocol | Tooka was encoded without its documented retrieval prefixes | Added explicit `plain`, `symmetric`, and `tooka-v2` profiles. Tooka-V2 uses `سوال:` for queries and `متن:` for documents. |
| Index/model compatibility | Model/profile changes could query old vectors silently | Every newly completed document records an embedding signature. Non-plain profiles reject unsigned or mismatched active indexes with HTTP 409 and require re-indexing. |
| Chunk-size ablation | Real retrieval grid already reports Recall/MRR/nDCG | Removed the invalid 768-token default and reject grid points larger than the usable encoder window. |
| Summary-assisted indexing | Grounded per-chunk contextual prefix, summary, facts, entities, questions and literal terms already exist | Retained, but generated enrichment is capped at 25% of the embedding window and the original source receives the remaining budget. Unsupported numbers and low-overlap generations remain rejected. |
| Long tables/code | Config allowed 700/800 searchable tokens with a 512-token encoder | Capped both policies at 480 and enforce a model-window hard limit in configuration. |
| Persian retrieval evaluation | Project golden evaluation is richer than the paper but model comparison lacked an independent public suite | Added a full-corpus FaMTEB runner with nDCG@10, MAP@100, MRR@10, Recall@K, latency, throughput, GPU memory, paired bootstrap CIs and paired randomization tests. |
| Fixed temperature | Project temperature is configurable | No change without a held-out answer-quality ablation. |

## Model-selection protocol

The primary decision metric is nDCG@10 on the full corpus. MAP@100 and MRR@10
are secondary, with Recall@K diagnosing candidate coverage. A candidate is
called better only when the paired 95% bootstrap interval for its nDCG@10
difference excludes zero and the two-sided paired-randomization test has
`p < 0.05`. Latency, peak GPU memory, disk size, and license are separate
deployment gates.

### Full-corpus Tooka–Matina result (166,819 documents, 799 evaluable queries)

| Profile | nDCG@10 | MAP@100 | MRR@10 | Recall@10 | Recall@100 |
|---|---:|---:|---:|---:|---:|
| Current deployment (`plain`) | 0.4447 | 0.3591 | 0.6174 | 0.3747 | 0.7703 |
| Official asymmetric Tooka-V2 | 0.4385 | 0.3496 | 0.6189 | 0.3621 | 0.7621 |
| Matina (`symmetric`) | 0.4292 | 0.3424 | 0.6019 | 0.3628 | 0.7059 |

For Tooka-V2 minus plain, the primary nDCG@10 difference is -0.0062 with a
paired-bootstrap 95% interval of [-0.0128, 0.0001] and paired-randomization
`p=0.0648`. Therefore there is no statistically reliable nDCG winner. MAP@100
is significantly lower for the asymmetric profile (difference -0.0095,
95% CI [-0.0149, -0.0043], `p=0.0005`). The project must keep the current
`plain` profile unless its own held-out company-safe benchmark shows a different
result; the official Tooka prefix is supported but not enabled in the existing
`.env`. Matina minus plain Tooka has ΔnDCG@10 = -0.0155 with a 95% interval
of [-0.0341, 0.0022] and `p=0.0970`; it also has lower Recall@100 (0.7059
versus 0.7703). This is not evidence that Matina is significantly worse, but it
does show that replacing Tooka is unsupported by this benchmark.

The downloaded `PersianWebDocumentRetrieval` dataset declares its license as
unknown, so it is suitable for internal research comparison only until dataset
provenance/usage rights are independently confirmed. The Matina model declares
CC-BY-NC-4.0 and therefore must not be selected for commercial production
without separate permission.

## Reproducible commands

The completed full comparison can be reproduced after downloading the gated
Matina model:

```powershell
py -3.12 -m evaluation.scripts.benchmark_embedding_models `
  --model deployed=tooka_local_model `
  --model tooka-v2=tooka_local_model `
  --model matina=models/matina_sentence_embedding `
  --profile deployed=plain `
  --profile tooka-v2=tooka-v2 `
  --profile matina=symmetric `
  --device cuda `
  --batch-size 64 `
  --output evaluation/results/embedding_benchmark_matina_full.json
```

Canonical result: [`results/embedding_benchmark_full.md`](results/embedding_benchmark_full.md).

Chunk-size comparison must use materialized results from real re-chunking and
retrieval. It rejects a single reused ranking and encoder-overflowing configs:

```powershell
py -3.12 -m evaluation.scripts.chunking_grid_search `
  --dataset evaluation/datasets/chunking_eval_dataset.json `
  --embedding-max-sequence-tokens 512 `
  --reserved-tokens 16
```

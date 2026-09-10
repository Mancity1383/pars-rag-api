# Persian embedding retrieval benchmark

Generated: `2026-09-09T20:23:11.655988+00:00`

Dataset: `evaluation/datasets/famteb_persian_web`

**Full-corpus evaluation: 166,819 documents and 799 evaluable queries.**

| Model | Profile | nDCG@10 | MAP@100 | MRR@10 | R@10 | R@100 | q p50 ms | License |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Tooka deployed | plain | **0.4447** | **0.3591** | **0.6174** | **0.3747** | **0.7703** | **18.88** | not declared |
| Tooka-V2 | tooka-v2 | 0.4385 | 0.3496 | 0.6189 | 0.3621 | 0.7621 | 19.75 | not declared |
| Matina | symmetric | 0.4292 | 0.3424 | 0.6019 | 0.3628 | 0.7059 | 21.94 | CC-BY-NC-4.0 |

## Paired comparisons

- `Tooka-V2` minus deployed Tooka: ΔnDCG@10 = -0.0062, 95% bootstrap CI [-0.0128, 0.0001], paired-randomization p = 0.0648.
- `Matina` minus deployed Tooka: ΔnDCG@10 = -0.0155, 95% bootstrap CI [-0.0341, 0.0022], paired-randomization p = 0.0970.
- `Matina` minus Tooka-V2: ΔnDCG@10 = -0.0093, 95% bootstrap CI [-0.0282, 0.0091], paired-randomization p = 0.3354.

None of the nDCG@10 differences meets the pre-declared significance rule. The
deployed plain Tooka profile therefore remains the conservative default: it has
the best point estimate, best deep recall, lowest measured median query latency,
and no non-commercial Matina license constraint.

## Matina runtime observation

On an NVIDIA GeForce RTX 2060 6 GB with batch size 64, Matina encoded the full
corpus in 2,692.94 seconds (61.95 documents/s). Its peak allocated GPU memory was
3,927,122,944 bytes, model files occupied 2,261,904,576 bytes, and p50/p95
single-query latency was 21.94/24.98 ms. Tooka corpus throughput is not compared
from this run because its full embeddings were intentionally read from cache.

## Protocol notes

- Relevance is defined as qrel score > 0; zero-grade judgments are negatives.
- Corpus and query embeddings are L2-normalized; ranking is exact cosine search.
- Model-specific prefixes are explicit profiles, not inferred from model names.
- The primary measure is nDCG@10; MAP@100 and MRR@10 are secondary.
- A winner requires a 95% paired-bootstrap interval excluding zero and a two-sided paired-randomization p < 0.05.
- The diagnostic 20-query smoke run is excluded from the reported decision.
- Matina is licensed CC-BY-NC-4.0 and is not a commercial deployment candidate without separate permission.

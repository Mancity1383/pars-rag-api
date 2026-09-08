# Persian embedding retrieval benchmark

Generated: `2026-08-24T05:31:19.545379+00:00`

Dataset: `D:\Python\Rag project\six-figure-rag-api\evaluation\datasets\famteb_persian_web`

**Diagnostic smoke run — do not cite these scores.**

| Model | Profile | nDCG@10 | MAP@100 | MRR@10 | R@10 | R@100 | q p50 ms | License |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deployed | plain | 0.8828 | 0.8901 | 0.9250 | 0.7346 | 1.0000 | 24.07 | not declared |
| tooka-v2 | tooka-v2 | 0.8802 | 0.8726 | 0.9167 | 0.7429 | 1.0000 | 28.22 | not declared |

## Paired comparisons

- `tooka-v2` − `deployed`: ΔnDCG@10=-0.0025, 95% bootstrap CI [-0.0149, 0.0101], paired randomization p=0.6785; decision: `no_statistically_reliable_winner`.

## Protocol notes

- Relevance is defined as qrel score > 0; zero-grade judgments are negatives.
- Corpus and query embeddings are L2-normalized; ranking is exact cosine search.
- Model-specific prefixes are explicit profiles, not inferred from model names.
- The primary effectiveness measure is nDCG@10; MAP@100 and MRR@10 are secondary.
- A winner requires both a 95% paired-bootstrap interval excluding zero and a two-sided paired-randomization p < 0.05.

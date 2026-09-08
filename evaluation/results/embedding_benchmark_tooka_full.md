# Persian embedding retrieval benchmark

Generated: `2026-08-24T08:17:58.327640+00:00`

Dataset: `D:\Python\Rag project\six-figure-rag-api\evaluation\datasets\famteb_persian_web`

**Full-corpus evaluation.**

| Model | Profile | nDCG@10 | MAP@100 | MRR@10 | R@10 | R@100 | q p50 ms | License |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deployed | plain | 0.4447 | 0.3591 | 0.6174 | 0.3747 | 0.7703 | 29.15 | not declared |
| tooka-v2 | tooka-v2 | 0.4385 | 0.3496 | 0.6189 | 0.3621 | 0.7621 | 20.36 | not declared |

## Paired comparisons

- `tooka-v2` − `deployed`: ΔnDCG@10=-0.0062, 95% bootstrap CI [-0.0128, 0.0001], paired randomization p=0.0648; decision: `no_statistically_reliable_winner`.

## Protocol notes

- Relevance is defined as qrel score > 0; zero-grade judgments are negatives.
- Corpus and query embeddings are L2-normalized; ranking is exact cosine search.
- Model-specific prefixes are explicit profiles, not inferred from model names.
- The primary effectiveness measure is nDCG@10; MAP@100 and MRR@10 are secondary.
- A winner requires both a 95% paired-bootstrap interval excluding zero and a two-sided paired-randomization p < 0.05.

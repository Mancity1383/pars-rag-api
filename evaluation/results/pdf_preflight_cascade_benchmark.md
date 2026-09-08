# PDF preflight predictor benchmark

Winner: **cascade-pp-doclayout-s** — lower cost-sensitive routing loss.

Gold labels: `D:\Python\Rag project\six-figure-rag-api\evaluation\annotation\pdf_parser_pilot_v1\gold\annotator_a.gold.jsonl`

| Backend | Docs | Pages | Vision pages | Exact route accuracy | Under-routed | Weighted loss | Median ms/page | P95 ms/page | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| glyphrush | 32 | 2120 | 0 | 53.8% | 1 | 9 | 6.629 | 28.653 | 0 |
| cascade-pp-doclayout-s | 32 | 2120 | 79 | 84.6% | 0 | 2 | 50.18 | 126.754 | 0 |

## Selection rule

Under-routing is penalized 4× per route level and over-routing 1×. Lowest loss wins; when total losses differ by at most one point, the lower median end-to-end latency per page wins.

## Important limitation

The route requirements come from one accepted human annotation. They remove the circular parser-utility proxy, but they do not provide inter-annotator agreement and are not parser-output accuracy scores.

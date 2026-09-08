# PDF preflight predictor benchmark

Winner: **cascade-pp-doclayout-s** - lower cost-sensitive routing loss.

Gold labels: `evaluation/annotation/pdf_parser_pilot_v1/gold/annotator_a.gold.jsonl`

| Backend | Docs | Pages | Vision pages | Exact route accuracy | Under-routed | Weighted loss | Median ms/page | P95 ms/page | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| glyphrush | 32 | 2120 | 0 | 38.5% | 3 | 17 | 6.825 | 27.827 | 0 |
| cascade-pp-doclayout-s | 32 | 2120 | 79 | 84.6% | 0 | 2 | 39.306 | 119.074 | 0 |

## Selection rule

Under-routing is penalized 4x per route level and over-routing 1x. Lowest loss
wins; when total losses differ by at most one point, lower steady-state median
latency wins.

## Interpretation

The cascade removed all three unsafe under-routes. Its two remaining misses
are conservative `layout -> fallback` decisions for image-only forms marked as
requiring OCR. Visual inference was limited to 79 of 2,120 pages (3.7%).

## Important limitation

The route requirements come from one accepted human annotation containing 13
purposively selected hard pages and no `native_fast` Gold examples. They are
not parser-output accuracy scores and do not provide inter-annotator agreement
or a population-level estimate. The benchmark used one measured corpus pass;
repeat with more runs after expanding the Gold set.

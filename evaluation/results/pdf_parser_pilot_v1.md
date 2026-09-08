# PDF parser pilot v1

> Diagnostic proxy pilot only — not paper evidence and not a locked test result.

Input: `evaluation/datasets/pdf_parser_pilot_v1.jsonl`
Documents: **9**  
Pages: **13**

## Parser summary

| Parser | Mean utility | Mean structure | Median latency (ms) | p95 latency (ms) | Saturated pages | Zero-element pages |
|---|---:|---:|---:|---:|---:|---:|
| pymupdf4llm-layout | 0.9321 | 0.8575 | 1697.5 | 6195.1 | 6 | 0 |
| adaptive | 0.9136 | 0.8959 | 54793.4 | 283652.0 | 10 | 1 |
| docling | 0.7991 | 0.7557 | 15201.0 | 31543.9 | 5 | 0 |
| tesseract | 0.7829 | 0.3846 | 3439.2 | 7686.4 | 4 | 0 |

## Paired comparison with primary

| Parser | Mean utility delta | Better | Equal | Worse | Median latency ratio |
|---|---:|---:|---:|---:|---:|
| adaptive | -0.0185 | 5 | 7 | 1 | 32.28x |
| docling | -0.1329 | 4 | 3 | 6 | 8.96x |
| tesseract | -0.1492 | 2 | 4 | 7 | 2.03x |

## Proxy diagnostics

- `docling` reports near-perfect text quality with only 9 characters on `iran-data-portal_census-1966_en_scan.pdf` page 20.

## Limitations

- Purposive sample; no statistical inference or significance claim.
- Utility is an automatic repository proxy, not CER/TEDS/human preference.
- The primary parser enables automatic OCR and is not a native-only baseline.
- Cold-start and warm-run timing are mixed in this first pilot.
- Structure-preflight wall time was not persisted in v1 rows; the collector now records it for subsequent runs.
- Detected language derives from primary output and can fail on scans or broken fonts.

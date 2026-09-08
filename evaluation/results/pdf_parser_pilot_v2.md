# PDF parser pilot: pdf_parser_pilot_v2

> Diagnostic proxy pilot only — not paper evidence and not a locked test result.

Input: `evaluation/datasets/pdf_parser_pilot_v2.jsonl`
Documents: **9**  
Pages: **13**

## Parser summary

| Parser | Mean utility | Mean structure | Warm median ms | Warm p95 ms | Cold pages | Saturated pages | Zero-element pages |
|---|---:|---:|---:|---:|---:|---:|---:|
| pymupdf-native | 0.5278 | 0.3846 | 17.9 | 33.5 | 1 | 2 | 3 |
| adaptive | 0.9549 | 0.8710 | 23164.0 | 273700.7 | 2 | 10 | 0 |
| docling | 0.7857 | 0.7172 | 11335.2 | 27958.1 | 1 | 5 | 0 |
| pymupdf4llm-layout | 0.9186 | 0.8190 | 669.3 | 6359.4 | 1 | 5 | 0 |
| tesseract | 0.7829 | 0.3846 | 3128.6 | 5988.8 | 1 | 4 | 0 |

## Paired comparison with primary

| Parser | Mean utility delta | Better | Equal | Worse | Median latency ratio |
|---|---:|---:|---:|---:|---:|
| adaptive | +0.4270 | 11 | 2 | 0 | 1291.91x |
| docling | +0.2578 | 8 | 5 | 0 | 632.19x |
| pymupdf4llm-layout | +0.3908 | 11 | 2 | 0 | 37.33x |
| tesseract | +0.2550 | 6 | 7 | 0 | 174.49x |

## Timing protocol

- Allocated structure-preflight median: 628.5 ms/page; p95: 2199.7 ms/page.
- Parser latency table uses warm observations when phase labels are available; cold-call counts are reported separately.

## Proxy diagnostics

- `docling` reports near-perfect text quality with only 9 characters on `iran-data-portal_census-1966_en_scan.pdf` page 20.

## Limitations

- Purposive sample; no statistical inference or significance claim.
- Utility is an automatic repository proxy, not CER/TEDS/human preference.
- Detected language derives from the layout/OCR primary output and can fail on scans or broken fonts.
- Cold/warm labels are in-process observations on one machine, not hardware-independent cost estimates.

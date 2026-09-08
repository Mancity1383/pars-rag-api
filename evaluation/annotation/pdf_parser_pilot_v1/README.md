# PDF parser pilot gold annotation

This pack contains the 13 purposively selected pilot pages rendered at 150 DPI.
It is an annotation-development set, not the locked paper test set.

## Annotation protocol

1. Open the PNG named in `page_image.file`; do not inspect parser identities or
   parser outputs while annotating.
2. Set `gold.status` to `in_progress`, then label page language, acquisition
   (`native`, `scan`, or `hybrid`), layout flags, and legibility.
3. Transcribe visible content into `gold.reference_text`. Preserve logical text
   and numbers; do not preserve decorative whitespace.
4. Add `gold.text_blocks` with stable IDs (`b1`, `b2`, ...), normalized bounding
   boxes `[x0, y0, x1, y1]` in the 0–1 range, semantic type, and block text.
5. Put the block IDs in `gold.reading_order`. For mixed RTL/LTR material, follow
   semantic reading order rather than raw x-coordinate order.
6. Add tables with table ID, bbox, row/column counts, cell coordinates, cell
   text, and merged-cell spans. Add figures/captions separately.
7. Record illegible, clipped, corrupted-font, handwritten, decorative, or
   uncertain regions in `gold.quality_flags`; never silently guess.
8. Set `gold.status` to `complete` and fill the primary provenance fields. A
   second annotator reviews the page independently; disagreements are resolved
   by the adjudicator and marked `resolved`.

`machine_prefill_not_gold.native_text` is only a typing aid. It may be empty or
wrong, especially on scans and legacy Persian font maps, and must not be treated
as reference truth. Parser outcomes are deliberately absent to reduce bias.

Recommended agreement measures are character error rate for transcription,
block/table detection F1 at a fixed IoU threshold, cell-level exact/F1, and
Kendall-style reading-order agreement. Keep the final paper test set disjoint
from pages used to tune the router or parser heuristics.

The generated `double_annotation/` directory contains independently shuffled,
parser-blinded A/B assignments. Its machine-draft file is physically separate
and must remain hidden until both human passes are complete. Run
`score_pdf_double_annotation.py` after each annotation round; a paper-quality
gold set is blocked until validation, agreement thresholds, and adjudication all
pass.

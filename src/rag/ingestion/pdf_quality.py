"""Quality gates for PDF extraction and structure preservation.

Text/page scoring lives in :mod:`pdf_text_quality`; this module retains the
PDF-structure probes and re-exports the stable public quality API.
"""

import re
from collections import Counter

from src.rag.ingestion.element_context import parse_caption
from src.rag.ingestion.pdf_text_quality import (
    _CODE_SIGNAL,
)
from src.rag.ingestion.pdf_text_quality import (
    elements_by_page as elements_by_page,
)
from src.rag.ingestion.pdf_text_quality import (
    evaluate_page_elements as evaluate_page_elements,
)
from src.rag.ingestion.pdf_text_quality import (
    evaluate_partition as evaluate_partition,
)
from src.rag.ingestion.pdf_text_quality import (
    evaluate_text_quality as evaluate_text_quality,
)
from src.rag.ingestion.pdf_text_quality import (
    inspect_material_pdf_pages as inspect_material_pdf_pages,
)
from src.rag.ingestion.pdf_text_quality import (
    page_has_material_content as page_has_material_content,
)
from src.utils.document_heuristics import is_figure_caption
from src.utils.persian_normalizer import normalize_persian_text


def _has_borderless_matrix_candidate(page) -> bool:
    """Detect dense aligned matrices that line-based table detection misses.

    This intentionally targets only high-confidence categorical/numeric
    matrices. Treating every text-aligned region as a table turns ordinary
    multi-column prose into destructive pseudo-tables.
    """
    # Hidden OCR layers on scanned prose can contain dozens of spurious,
    # character-sized columns. PyMuPDF's text strategy may then report the
    # entire page as a huge borderless table. A low-quality native text layer
    # is not reliable enough to create a hard structure-preservation target.
    native_text_quality = evaluate_text_quality(page.get_text("text") or "")
    if native_text_quality["score"] < 0.75:
        return False

    try:
        candidates = page.find_tables(
            strategy="text",
            min_words_vertical=6,
            min_words_horizontal=2,
        ).tables
    except Exception:
        return False

    for table in candidates:
        rows = table.extract() or []
        qualifying_signatures = []
        for row in rows:
            values = {
                index: str(value).strip()
                for index, value in enumerate(row or [])
                if value is not None and str(value).strip()
            }
            if len(values) < 3:
                continue
            atomic_cells = {
                index
                for index, value in values.items()
                if (
                    len(value) <= 10
                    and re.fullmatch(
                        r"[A-Za-z0-9۰-۹٠-٩]" r"[A-Za-z0-9۰-۹٠-٩ ./+_%()\-]{0,9}",
                        value,
                    )
                )
            }
            if len(atomic_cells) < 3:
                continue
            qualifying_signatures.append(atomic_cells)

        if len(qualifying_signatures) < 4:
            continue
        frequencies = Counter(
            column for signature in qualifying_signatures for column in signature
        )
        stable_columns = {
            column for column, frequency in frequencies.items() if frequency >= 4
        }
        if len(stable_columns) >= 3:
            return True
    return False


def _semantic_raster_image_count(
    page,
    xref_page_counts,
) -> int:
    """Return a conservative count of document-level raster figures.

    Dense collections of independent XRefs are commonly slide decorations,
    icons, masks, or pieces of one composite visual. They should trigger a
    preservation requirement, but not one requirement per internal asset.
    """
    page_area = max(1.0, page.rect.width * page.rect.height)
    meaningful_rects = []
    seen_xrefs = set()
    for image_info in page.get_images(full=True):
        xref = image_info[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)
        try:
            rects = page.get_image_rects(xref)
        except Exception:
            rects = []
        ratios = [max(0.0, rect.width * rect.height) / page_area for rect in rects]
        largest_ratio = max(ratios, default=0.0)
        # Reused XRefs are normally logos, page backgrounds or watermarks.
        # Large translucent watermarks are especially harmful because an area
        # threshold alone makes them look like important document figures.
        repeated_decoration = xref_page_counts[xref] >= 3
        if repeated_decoration:
            continue
        if not rects:
            meaningful_rects.append(None)
        elif 0.005 <= largest_ratio <= 0.92:
            meaningful_rects.append(
                max(
                    rects,
                    key=lambda rect: rect.width * rect.height,
                )
            )

    if not meaningful_rects:
        return 0
    # A page made from many raster assets is a composite design. Requiring
    # every mask/icon independently produced false structural failures while
    # preserving one coherent page figure is sufficient for RAG.
    if len(meaningful_rects) > 8:
        return 1
    return min(4, len(meaningful_rects))


def _table_furniture_signature(page, group) -> str | None:
    """Identify repeated header/footer tables without suppressing body tables."""
    bbox = group.get("bbox") or (0, 0, 0, 0)
    page_height = max(1.0, float(page.rect.height))
    in_margin = (
        float(bbox[3]) <= page_height * 0.16 or float(bbox[1]) >= page_height * 0.84
    )
    if not in_margin:
        return None
    text = normalize_persian_text(repr(group.get("rows") or [])).casefold()
    text = re.sub(r"\d+", "#", text)
    return re.sub(r"\s+", " ", text).strip()[:3000]


def _table_content_signature(rows) -> list[str]:
    """Return a language-neutral lexical fingerprint for one detected table."""
    text = normalize_persian_text(
        " ".join(str(cell or "") for row in (rows or []) for cell in (row or []))
    ).casefold()
    return sorted(set(re.findall(r"[^\W_]+", text, flags=re.UNICODE)))


def _signature_similarity(left: list[str], right: list[str]) -> float:
    """Containment similarity tolerates OCR punctuation and cell-boundary drift."""
    left_set, right_set = set(left or []), set(right or [])
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / min(len(left_set), len(right_set))


def _matched_table_identities(
    expected_signatures: list[list[str]],
    actual_tables: list,
) -> int:
    """Greedily match expected tables to extracted tables by independent content."""
    actual_signatures = [
        _table_content_signature([[getattr(table, "text", "") or ""]])
        for table in actual_tables
    ]
    available = set(range(len(actual_signatures)))
    matched = 0
    for expected in sorted(expected_signatures, key=len, reverse=True):
        candidates = [
            (_signature_similarity(expected, actual_signatures[index]), index)
            for index in available
        ]
        score, index = max(candidates, default=(0.0, -1))
        if score >= 0.55:
            matched += 1
            available.remove(index)
    return matched


def inspect_pdf_structure(filename, page_numbers=None):
    """Inspect high-confidence structural signals before choosing a parser.

    ``page_numbers`` uses the one-based source-page convention.  Leaving it
    unset preserves full-document inspection; pilot and router data collection
    can restrict the expensive table/figure pass to selected pages.
    """
    import fitz

    selected_pages = (
        {int(page) for page in page_numbers if int(page) >= 1}
        if page_numbers is not None
        else None
    )
    expectations = {}
    with fitz.open(filename) as document:
        xref_page_counts = Counter()
        table_groups_by_page = {}
        table_furniture_counts = Counter()
        for page in document:
            page_number = page.number + 1
            xref_page_counts.update(
                {image_info[0] for image_info in page.get_images(full=True)}
            )
            if selected_pages is not None and page_number not in selected_pages:
                continue
            groups = find_high_confidence_table_groups(page)
            table_groups_by_page[page_number] = groups
            for group in groups:
                signature = _table_furniture_signature(page, group)
                if signature:
                    table_furniture_counts[signature] += 1

        for page in document:
            page_number = page.number + 1
            if selected_pages is not None and page_number not in selected_pages:
                continue
            all_table_groups = table_groups_by_page.get(page_number, [])
            table_groups = [
                group
                for group in all_table_groups
                if (
                    not (signature := _table_furniture_signature(page, group))
                    or table_furniture_counts[signature] < 3
                )
            ]
            table_count = len(table_groups)
            has_borderless_matrix = (
                not table_count and _has_borderless_matrix_candidate(page)
            )
            if has_borderless_matrix:
                table_count = 1

            image_count = _semantic_raster_image_count(
                page,
                xref_page_counts,
            )

            drawings = page.get_drawings()
            captions = [
                parsed
                for block in page.get_text("blocks", sort=True)
                if len((block[4] or "").strip()) <= 250
                and (parsed := parse_caption(block[4] or "")) is not None
            ]
            has_figure_caption = any(
                caption["kind"] == "figure" for caption in captions
            )
            vector_figures = int(
                page_has_vector_figure(
                    page,
                    drawings=drawings,
                    has_caption=has_figure_caption,
                    # A borderless matrix is still a table even though it has
                    # no line-derived group. Do not count its grid/alignment
                    # as a second vector figure expectation.
                    table_groups=(
                        all_table_groups
                        if all_table_groups
                        else ([{}] if has_borderless_matrix else [])
                    ),
                )
            )
            expectations[page_number] = {
                "tables": table_count,
                "images": image_count + vector_figures,
                "table_captions": sum(
                    caption["kind"] == "table" for caption in captions
                ),
                "figure_captions": sum(
                    caption["kind"] == "figure" for caption in captions
                ),
                "table_signatures": [
                    _table_content_signature(group.get("rows") or [])
                    for group in table_groups
                    if _table_content_signature(group.get("rows") or [])
                ],
            }
    return expectations


def page_has_vector_figure(
    page,
    drawings=None,
    has_caption=None,
    table_groups=None,
):
    """Recognize diagrams made from PDF vectors while rejecting table grids."""
    drawings = drawings if drawings is not None else page.get_drawings()
    if has_caption is None:
        has_caption = any(
            len(block[4].strip()) <= 250 and is_figure_caption(block[4] or "")
            for block in page.get_text("blocks", sort=True)
        )
    # A caption-like line by itself is not proof of a figure (headings and
    # cross-references often begin with "Figure"/"شکل"). Require nearby
    # drawing activity; raster images are counted separately above.
    if has_caption and len(drawings) >= 4:
        return True
    if len(drawings) < 20:
        return False
    table_groups = (
        table_groups
        if table_groups is not None
        else find_high_confidence_table_groups(page)
    )
    return not table_groups


def evaluate_structure_coverage(elements, expectations):
    """Measure object preservation plus independently verifiable relationships.

    Count coverage remains available for parsers without richer metadata.  If
    the source PDF exposes table content or captions, identity and caption
    binding are scored as additional components instead of treating any
    arbitrary table/image as a successful extraction.
    """
    grouped = elements_by_page(elements)
    missing = {}
    expected_tables = 0
    expected_images = 0
    detected_tables = 0
    detected_images = 0
    expected_table_identities = 0
    detected_table_identities = 0
    expected_caption_links = 0
    detected_caption_links = 0

    for page_number, expected in expectations.items():
        page_elements = grouped.get(page_number, [])
        table_elements = [
            element for element in page_elements if type(element).__name__ == "Table"
        ]
        image_elements = [
            element for element in page_elements if type(element).__name__ == "Image"
        ]
        actual_tables = len(table_elements)
        actual_images = len(image_elements)
        page_expected_tables = int(expected.get("tables", 0) or 0)
        page_expected_images = int(expected.get("images", 0) or 0)
        expected_tables += page_expected_tables
        expected_images += page_expected_images
        detected_tables += min(actual_tables, page_expected_tables)
        detected_images += min(actual_images, page_expected_images)

        table_signatures = list(expected.get("table_signatures") or [])
        page_identity_matches = _matched_table_identities(
            table_signatures,
            table_elements,
        )
        expected_table_identities += len(table_signatures)
        detected_table_identities += page_identity_matches

        expected_table_captions = int(expected.get("table_captions", 0) or 0)
        expected_figure_captions = int(expected.get("figure_captions", 0) or 0)
        bound_table_captions = sum(
            bool(getattr(element.metadata, "table_caption", None))
            for element in table_elements
        )
        bound_figure_captions = sum(
            bool(getattr(element.metadata, "caption", None))
            for element in image_elements
        )
        expected_caption_links += expected_table_captions + expected_figure_captions
        detected_caption_links += min(
            bound_table_captions,
            expected_table_captions,
        ) + min(bound_figure_captions, expected_figure_captions)
        reasons = []
        if actual_tables < page_expected_tables:
            if actual_tables == 0:
                reasons.append("table_not_preserved")
            else:
                reasons.append(
                    "tables_partially_preserved:"
                    f"{actual_tables}/{page_expected_tables}"
                )
        if actual_images < page_expected_images:
            if actual_images == 0:
                reasons.append("figure_or_image_not_preserved")
            else:
                reasons.append(
                    "images_partially_preserved:"
                    f"{actual_images}/{page_expected_images}"
                )
        if table_signatures and page_identity_matches < len(table_signatures):
            reasons.append(
                "table_identity_not_preserved:"
                f"{page_identity_matches}/{len(table_signatures)}"
            )
        if bound_table_captions < expected_table_captions:
            reasons.append(
                "table_caption_not_bound:"
                f"{bound_table_captions}/{expected_table_captions}"
            )
        if bound_figure_captions < expected_figure_captions:
            reasons.append(
                "figure_caption_not_bound:"
                f"{bound_figure_captions}/{expected_figure_captions}"
            )
        if reasons:
            missing[page_number] = reasons

    expected_total = expected_tables + expected_images
    detected_total = detected_tables + detected_images
    components: list[tuple[float, float]] = []
    if expected_total:
        components.append((detected_total / expected_total, 0.70))
    if expected_table_identities:
        components.append((detected_table_identities / expected_table_identities, 0.15))
    if expected_caption_links:
        components.append((detected_caption_links / expected_caption_links, 0.15))
    total_weight = sum(weight for _, weight in components)
    score = (
        sum(value * weight for value, weight in components) / total_weight
        if total_weight
        else 1.0
    )
    return {
        "score": round(score, 4),
        "expected_tables": expected_tables,
        "expected_images": expected_images,
        "detected_tables": detected_tables,
        "detected_images": detected_images,
        "expected_table_identities": expected_table_identities,
        "detected_table_identities": detected_table_identities,
        "expected_caption_links": expected_caption_links,
        "detected_caption_links": detected_caption_links,
        "missing_pages": missing,
    }


def find_high_confidence_table_groups(page):
    """
    Merge split header/body tables and reject isolated diagram labels.

    PDF line detectors often interpret flowchart boxes as one-row tables.
    A useful RAG table needs at least two rows after adjacent fragments with
    matching columns have been merged.
    """
    try:
        detected = sorted(
            page.find_tables().tables,
            key=lambda table: (table.bbox[1], table.bbox[0]),
        )
    except Exception:
        return []

    groups = []
    for table in detected:
        rows = table.extract() or []
        if not rows:
            continue
        bbox = tuple(table.bbox)
        column_count = max((len(row) for row in rows if row), default=0)
        if not column_count:
            continue
        header_row_count = 0
        table_header = getattr(table, "header", None)
        header_names = list(getattr(table_header, "names", None) or [])
        if rows and header_names and not bool(getattr(table_header, "external", False)):
            first_row = [normalize_persian_text(value or "") for value in rows[0]]
            normalized_names = [
                normalize_persian_text(value or "") for value in header_names
            ]
            comparable = [
                (left, right)
                for left, right in zip(first_row, normalized_names, strict=False)
                if left or right
            ]
            if comparable and (
                sum(left == right for left, right in comparable) / len(comparable)
                >= 0.6
            ):
                header_row_count = 1
        candidate = {
            "bbox": bbox,
            "rows": rows,
            "columns": column_count,
            "tables": [table],
            "header_row_count": header_row_count,
        }
        if groups:
            previous = groups[-1]
            horizontal_alignment = (
                abs(previous["bbox"][0] - bbox[0]) <= 6
                and abs(previous["bbox"][2] - bbox[2]) <= 6
            )
            vertical_gap = bbox[1] - previous["bbox"][3]
            if (
                previous["columns"] == column_count
                and horizontal_alignment
                and -2 <= vertical_gap <= 24
            ):
                previous["rows"].extend(rows)
                previous["tables"].append(table)
                previous["bbox"] = (
                    min(previous["bbox"][0], bbox[0]),
                    min(previous["bbox"][1], bbox[1]),
                    max(previous["bbox"][2], bbox[2]),
                    max(previous["bbox"][3], bbox[3]),
                )
                continue
        groups.append(candidate)

    accepted = []
    for group in groups:
        rows = group["rows"]
        cell_texts = [
            normalize_persian_text(cell or "") for row in rows if row for cell in row
        ]
        has_line_number_gutter = any(
            sum(line.strip().isdigit() for line in cell.splitlines() if line.strip())
            >= 4
            for cell in cell_texts
        )
        if has_line_number_gutter and any(
            _CODE_SIGNAL.search(cell) for cell in cell_texts
        ):
            continue
        cell_count = sum(len(row) for row in rows if row)
        populated_cells = sum(bool(cell) for cell in cell_texts)
        density = populated_cells / max(1, cell_count)
        populated_rows = sum(
            any(normalize_persian_text(cell or "") for cell in row)
            for row in rows
            if row
        )
        relational_columns = sum(
            sum(
                bool(normalize_persian_text(row[column] if column < len(row) else ""))
                for row in rows
                if row
            )
            >= 2
            for column in range(group["columns"])
        )
        # Single-column boxes/lists and flowchart nodes are frequently
        # reported by PyMuPDF as tables. They do not carry tabular relations
        # useful to RAG and should not become hard structure expectations.
        if (
            len(rows) >= 2
            and populated_rows >= 2
            and group["columns"] >= 2
            and relational_columns >= 2
            and populated_cells >= 4
            and density >= 0.35
        ):
            accepted.append(group)
    return accepted

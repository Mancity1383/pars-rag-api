"""Element rendering, section metadata, and parent-chunk helpers."""

import copy
import json
import uuid

from unstructured.documents.elements import CompositeElement, ElementMetadata

from src.config.index import appConfig
from src.rag.ingestion.chunk_text import classify_element, count_tokens
from src.rag.ingestion.element_context import parse_caption
from src.rag.ingestion.parent_child import combine_chunks
from src.rag.ingestion.semantic_boundary import SemanticUnit
from src.rag.ingestion.table_structure import canonicalize_table
from src.utils.persian_normalizer import normalize_persian_text


def _composite(text, original_elements, content_type, page_number=None):
    first_metadata = (
        getattr(original_elements[0], "metadata", None) if original_elements else None
    )
    metadata = copy.deepcopy(first_metadata) if first_metadata else ElementMetadata()
    metadata.orig_elements = original_elements
    # Preserve every source-page routing decision when a narrative chunk spans
    # a page boundary.  Keeping only the first element's metadata makes parser
    # ablations and citation audits silently misattribute the second page.
    provenance_by_page = {}
    for original in original_elements:
        original_metadata = getattr(original, "metadata", None)
        provenance = getattr(original_metadata, "parser_provenance", None)
        if not isinstance(provenance, dict):
            continue
        nested_pages = provenance.get("pages")
        records = nested_pages if isinstance(nested_pages, list) else [provenance]
        for record in records:
            if not isinstance(record, dict):
                continue
            source_page = record.get("page_number") or getattr(
                original_metadata,
                "page_number",
                None,
            )
            if source_page is not None:
                provenance_by_page[int(source_page)] = copy.deepcopy(record)
    if len(provenance_by_page) == 1:
        metadata.parser_provenance = next(iter(provenance_by_page.values()))
    elif provenance_by_page:
        metadata.parser_provenance = {
            "pages": [provenance_by_page[key] for key in sorted(provenance_by_page)]
        }
    if page_number is not None:
        metadata.page_number = page_number
    metadata.category_depth = {
        "text": 0,
        "title": 1,
        "structured": 2,
        "table": 3,
        "image": 4,
        "code": 5,
    }.get(content_type, 0)
    return CompositeElement(text=text, metadata=metadata)


def build_embedding_text(
    chunk, tokenizer=None, text_override: str | None = None
) -> str:
    """Construct the complete, context-enriched text for vector database embedding.

    Combines ``code_context`` (or ``embedding_prefix``) with ``chunk.text`` for vector indexing
    WITHOUT mutating ``chunk.text`` so that LLM generation receives clean text.
    """
    metadata = getattr(chunk, "metadata", None)
    base_text = chunk.text if text_override is None else text_override
    context_parts = []

    if metadata is not None:
        section_path = getattr(metadata, "section_path", None)
        section_title = getattr(metadata, "section_title", None)
        if section_path:
            context_parts.append(f"Section: {section_path}")
        elif section_title:
            context_parts.append(f"Section: {section_title}")

        code_context = getattr(metadata, "code_context", None)
        embedding_prefix = getattr(metadata, "embedding_prefix", None)
        for value in (code_context, embedding_prefix):
            if value and value.strip() and value.strip() not in context_parts:
                context_parts.append(value.strip())

        # Token-aware truncation for related_text_before and related_text_after
        related_before = getattr(metadata, "related_text_before", None)
        related_after = getattr(metadata, "related_text_after", None)

        if (related_before or related_after) and tokenizer:
            from src.rag.ingestion.chunking import _token_offsets

            if related_before:
                related_before = related_before.strip()
                offsets = _token_offsets(tokenizer, related_before)
                if len(offsets) > 48:
                    # Keep the last 48 tokens of before-text
                    start_char = offsets[-48][0]
                    related_before = "..." + related_before[start_char:].strip()
                context_parts.append(f"Previous Context: {related_before}")

            if related_after:
                related_after = related_after.strip()
                offsets = _token_offsets(tokenizer, related_after)
                if len(offsets) > 48:
                    # Keep the first 48 tokens of after-text
                    end_char = offsets[47][1]
                    related_after = related_after[:end_char].strip() + "..."
                # Put related_after at the end of the base text, so we'll append it later
                base_text = f"{base_text}\n\nFollowing Context: {related_after}"

    if context_parts:
        context_header = "\n".join(context_parts)
        return f"{context_header}\n\n{base_text}".strip()
    return base_text


def _attach_section_metadata(chunk, section_id, section_path, section_title=None):
    """Attach section tracking metadata to a chunk for parent-child retrieval."""
    if section_id is not None:
        chunk.metadata.section_id = section_id
    if section_path:
        chunk.metadata.section_path = " > ".join(section_path)
    if section_title is not None:
        chunk.metadata.section_title = section_title


def _attach_window_metadata(chunk, window) -> None:
    """Persist local span and exact incoming-overlap provenance in memory."""

    if isinstance(window, str):
        return
    overlap_prefix = str(getattr(window, "overlap_prefix", "") or "")
    chunk.metadata.overlap_prefix_text = overlap_prefix
    chunk.metadata.overlap_prefix_tokens = int(
        getattr(window, "overlap_tokens", 0) or 0
    )
    start_char = getattr(window, "start_char", None)
    end_char = getattr(window, "end_char", None)
    if start_char is not None:
        chunk.metadata.chunk_window_start_char = int(start_char)
    if end_char is not None:
        chunk.metadata.chunk_window_end_char = int(end_char)


def _build_parent_chunks(
    child_chunks,
    tokenizer,
    parent_max_tokens=1200,
    parent_max_children=5,
):
    """Group sequential child chunks into parent section chunks.

    Parent chunks combine 2-5 consecutive narrative children from one logical
    section. Tables, images and code use explicit context groups instead. The
    parents are stored without embeddings and resolved only after child hits.
    """
    if not child_chunks:
        return []

    parents = []
    current_group = []
    current_key = None
    safe_max_children = max(2, min(12, int(parent_max_children)))

    def grouping_key(child):
        metadata = getattr(child, "metadata", None)
        section_id = getattr(metadata, "section_id", None)
        # Section-less chunks must never create parents across page boundaries.
        return (
            ("section", str(section_id))
            if section_id
            else ("page", getattr(metadata, "page_number", None))
        )

    def is_eligible(child):
        depth = getattr(getattr(child, "metadata", None), "category_depth", 0)
        return depth not in {3, 4, 5}

    def flush_group():
        nonlocal current_group
        if len(current_group) >= 2:
            parents.append(_merge_children_to_parent(current_group))
        current_group = []

    for child in child_chunks:
        if not is_eligible(child):
            flush_group()
            current_key = None
            continue
        if current_group and getattr(child.metadata, "semantic_boundary_before", False):
            flush_group()
            current_key = None
        child_key = grouping_key(child)
        candidate_group = [*current_group, child]
        candidate_text = combine_chunks(candidate_group)
        exceeds_budget = (
            bool(current_group)
            and count_tokens(tokenizer, candidate_text) > parent_max_tokens
        )
        if current_group and (
            child_key != current_key
            or len(current_group) >= safe_max_children
            or exceeds_budget
        ):
            flush_group()
        current_group.append(child)
        current_key = child_key

    flush_group()

    return parents


def _merge_children_to_parent(children):
    """Merge a list of child chunks into a single parent chunk."""
    combined_text = combine_chunks(children)
    all_elements = []
    for child in children:
        all_elements.extend(
            getattr(child.metadata, "orig_elements", None) or [child],
        )

    first = children[0]
    page_number = getattr(first.metadata, "page_number", None)
    parent = _composite(combined_text, all_elements, "text", page_number)
    parent_id = str(uuid.uuid4())
    parent._element_id = parent_id
    parent.metadata.is_parent_chunk = True
    parent.metadata.child_count = len(children)
    child_pages = list(
        dict.fromkeys(
            getattr(child.metadata, "page_number", None) for child in children
        )
    )
    child_pages = [page for page in child_pages if page is not None]
    parent.metadata.child_pages = child_pages
    if child_pages:
        parent.metadata.page_number = child_pages[0]
        parent.metadata.page_end = child_pages[-1]
    for child in children:
        child.metadata.parent_chunk_id = parent_id
    section_id = getattr(first.metadata, "section_id", None)
    section_path = getattr(first.metadata, "section_path", None)
    section_title = getattr(first.metadata, "section_title", None)
    if section_id:
        parent.metadata.section_id = section_id
    if section_path:
        parent.metadata.section_path = section_path
    if section_title:
        parent.metadata.section_title = section_title
    return parent


def _table_fragment(element, piece: str, piece_index: int, piece_count: int):
    """Create lossless metadata for one oversized canonical table fragment."""

    fragment = copy.deepcopy(element)
    fragment.text = piece
    if getattr(fragment, "metadata", None) is not None:
        fragment.metadata.text_as_html = None
        fragment.metadata.table_fragment_index = piece_index
        fragment.metadata.table_fragment_count = piece_count
        structure = canonicalize_table(piece)
        fragment.metadata.table_schema_json = json.dumps(
            structure.headers,
            ensure_ascii=False,
        )
        fragment.metadata.table_rows_json = json.dumps(
            structure.rows,
            ensure_ascii=False,
        )
    return fragment


def _section_path_parts(value) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(part).strip() for part in value if str(part).strip()]
    if isinstance(value, str):
        return [part.strip() for part in value.split(">") if part.strip()]
    return []


def _semantic_units(elements) -> list[SemanticUnit]:
    """Build structurally isolated narrative units for one embedding batch."""

    units: list[SemanticUnit] = []
    group_id = 0
    no_section_seen = object()
    previous_section = no_section_seen
    min_chars = int(appConfig.get("semantic_boundary_min_chars", 24))

    for element_index, element in enumerate(elements):
        metadata = getattr(element, "metadata", None)
        if getattr(metadata, "caption_bound", False):
            continue
        content_type = classify_element(element)
        text = normalize_persian_text(getattr(element, "text", "") or "")
        is_caption = bool(getattr(metadata, "is_caption", False)) or (
            parse_caption(text) is not None
        )
        is_narrative = content_type in {"text", "structured"} and not is_caption
        if not is_narrative:
            group_id += 1
            previous_section = no_section_seen
            continue

        section_id = getattr(metadata, "section_id", None)
        if previous_section is not no_section_seen and previous_section != section_id:
            group_id += 1
        previous_section = section_id
        if len(text.strip()) < 8:
            continue
        units.append(
            SemanticUnit(
                element_index=element_index,
                text=text,
                group_id=group_id,
                page_number=getattr(metadata, "page_number", None),
                boundary_eligible=len(text.strip()) >= min_chars,
            )
        )
    return units

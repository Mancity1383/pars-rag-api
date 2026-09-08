"""Public chunking facade and advanced structure-aware chunk orchestrator."""

import re
from collections import Counter

from src.config.index import appConfig
from src.rag.ingestion.chunk_buffer import ChunkBuffer
from src.rag.ingestion.chunk_postprocessing import finalize_chunks
from src.rag.ingestion.chunking_support import (
    _CODE_OCR_ARTIFACTS as _CODE_OCR_ARTIFACTS,
)
from src.rag.ingestion.chunking_support import (
    _CODE_PATTERN as _CODE_PATTERN,
)
from src.rag.ingestion.chunking_support import (
    _SENTENCE_BOUNDARY as _SENTENCE_BOUNDARY,
)
from src.rag.ingestion.chunking_support import (
    _TABLE_ROW_LINE as _TABLE_ROW_LINE,
)
from src.rag.ingestion.chunking_support import (
    TextChunkWindow as TextChunkWindow,
)
from src.rag.ingestion.chunking_support import (
    _attach_section_metadata as _attach_section_metadata,
)
from src.rag.ingestion.chunking_support import (
    _attach_window_metadata as _attach_window_metadata,
)
from src.rag.ingestion.chunking_support import (
    _bounded_overlap as _bounded_overlap,
)
from src.rag.ingestion.chunking_support import (
    _bounded_prefix as _bounded_prefix,
)
from src.rag.ingestion.chunking_support import (
    _bounded_suffix as _bounded_suffix,
)
from src.rag.ingestion.chunking_support import (
    _build_parent_chunks as _build_parent_chunks,
)
from src.rag.ingestion.chunking_support import (
    _choose_semantic_end as _choose_semantic_end,
)
from src.rag.ingestion.chunking_support import (
    _composite as _composite,
)
from src.rag.ingestion.chunking_support import (
    _fit_end_to_token_budget as _fit_end_to_token_budget,
)
from src.rag.ingestion.chunking_support import (
    _get_chunk_policy as _get_chunk_policy,
)
from src.rag.ingestion.chunking_support import (
    _get_sentence_overlap as _get_sentence_overlap,
)
from src.rag.ingestion.chunking_support import (
    _is_word_boundary as _is_word_boundary,
)
from src.rag.ingestion.chunking_support import (
    _is_word_character as _is_word_character,
)
from src.rag.ingestion.chunking_support import (
    _merge_children_to_parent as _merge_children_to_parent,
)
from src.rag.ingestion.chunking_support import (
    _section_path_parts as _section_path_parts,
)
from src.rag.ingestion.chunking_support import (
    _semantic_units as _semantic_units,
)
from src.rag.ingestion.chunking_support import (
    _snap_end_to_word_boundary as _snap_end_to_word_boundary,
)
from src.rag.ingestion.chunking_support import (
    _snap_start_to_word_boundary as _snap_start_to_word_boundary,
)
from src.rag.ingestion.chunking_support import (
    _table_fragment as _table_fragment,
)
from src.rag.ingestion.chunking_support import (
    _token_offsets as _token_offsets,
)
from src.rag.ingestion.chunking_support import (
    _trim_span as _trim_span,
)
from src.rag.ingestion.chunking_support import (
    build_embedding_text as build_embedding_text,
)
from src.rag.ingestion.chunking_support import (
    classify_element as classify_element,
)
from src.rag.ingestion.chunking_support import (
    clean_extracted_code as clean_extracted_code,
)
from src.rag.ingestion.chunking_support import (
    compose_embedding_content as compose_embedding_content,
)
from src.rag.ingestion.chunking_support import (
    count_tokens as count_tokens,
)
from src.rag.ingestion.chunking_support import (
    split_table_by_rows as split_table_by_rows,
)
from src.rag.ingestion.chunking_support import (
    split_text_by_tokens as split_text_by_tokens,
)
from src.rag.ingestion.chunking_support import (
    split_text_with_spans as split_text_with_spans,
)
from src.rag.ingestion.chunking_support import (
    truncate_visual_text_by_tokens as truncate_visual_text_by_tokens,
)
from src.rag.ingestion.code_chunking import chunk_code
from src.rag.ingestion.element_context import parse_caption
from src.rag.ingestion.semantic_boundary import (
    SemanticTransitionPlan,
    plan_semantic_transitions,
)
from src.rag.ingestion.table_structure import canonicalize_table_elements
from src.utils.persian_normalizer import normalize_persian_text


def chunk_elements_advanced(
    elements,
    tokenizer,
    max_tokens=384,
    overlap_tokens=64,
    *,
    embed_fn=None,
):
    """Token-aware, structure-preserving child and parent chunking."""

    max_tokens = max(1, int(max_tokens))
    overlap_tokens = _bounded_overlap(max_tokens, overlap_tokens)
    semantic_plan: SemanticTransitionPlan = plan_semantic_transitions(
        _semantic_units(elements),
        embed_fn,
    )
    chunks = []
    atomic_pieces_created = 0
    type_counts = Counter()
    buffer = ChunkBuffer(
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        chunks=chunks,
        split_text=split_text_with_spans,
        overlap_tail=_get_sentence_overlap,
        count_tokens=count_tokens,
        make_composite=_composite,
        attach_section=_attach_section_metadata,
    )

    current_section_id = None
    current_section_title = None
    current_section_path = []
    section_counter = 0

    for element_index, raw_element in enumerate(elements):
        element = raw_element
        content_type = classify_element(element)
        metadata = getattr(element, "metadata", None)
        if getattr(metadata, "caption_bound", False):
            # The caption is already carried by its target's metadata. Keeping
            # it as a second narrative element duplicates retrieval text and,
            # when it follows an image, can attach it to the next section.
            continue
        type_counts[content_type] += 1
        if content_type == "table":
            element = canonicalize_table_elements([element])[0]
            metadata = getattr(element, "metadata", None)
        page_number = getattr(metadata, "page_number", None)
        raw_text = getattr(element, "text", "") or ""
        text = normalize_persian_text(raw_text)

        metadata_section_id = getattr(metadata, "section_id", None)
        metadata_section_title = getattr(metadata, "section_title", None)
        metadata_section_path = _section_path_parts(
            getattr(metadata, "section_path", None)
        )
        element_type_name = type(element).__name__
        is_caption = bool(getattr(metadata, "is_caption", False)) or (
            parse_caption(text) is not None
        )
        is_section_heading = not is_caption and (
            element_type_name in {"Title", "Header"}
            or bool(getattr(metadata, "heading_level", None))
        )

        if is_section_heading and text.strip():
            if metadata_section_id:
                current_section_id = metadata_section_id
                current_section_title = metadata_section_title or text.strip()
                current_section_path = metadata_section_path or [current_section_title]
            else:
                section_counter += 1
                current_section_id = f"sec-{section_counter}"
                current_section_title = text.strip()
                current_section_path = [current_section_title]
        elif metadata_section_id:
            current_section_id = metadata_section_id
            current_section_title = metadata_section_title or current_section_title
            current_section_path = metadata_section_path or (
                [current_section_title] if current_section_title else []
            )

        if content_type == "code":
            # Use the original extraction here. Prose normalization collapses
            # indentation around newlines, which invalidates Python blocks.
            text = clean_extracted_code(raw_text)
            if len(text) < 40 and not re.search(
                r"\b(?:def|class|return|import|from)\b|[=(\[\]{]",
                text,
            ):
                continue
        if content_type == "image" and not text:
            text = f"[Image on page {page_number or 'unknown'}]"
        if (
            content_type not in {"image", "table"}
            and len(re.findall(r"\w", text, flags=re.UNICODE)) < 3
        ):
            continue

        element_token_count = count_tokens(tokenizer, text)
        is_atomic = content_type in {"table", "image", "code"}
        semantic_boundary_before = element_index in semantic_plan.boundaries
        semantic_page_continuation = element_index in semantic_plan.page_continuations
        semantic_similarity = semantic_plan.similarities.get(element_index)
        if semantic_boundary_before:
            metadata.semantic_boundary_before = True
        if semantic_page_continuation:
            metadata.semantic_page_continuation = True
        if semantic_similarity is not None:
            metadata.semantic_similarity_previous = round(semantic_similarity, 6)

        if content_type == "image":
            title, title_elements = buffer.take_title_prefix(page_number)
            if not title_elements:
                buffer.flush()
            combined = f"{title}\n\n{text}".strip() if title else text
            chunk = _composite(
                truncate_visual_text_by_tokens(
                    tokenizer,
                    combined,
                    max_tokens=max_tokens,
                ),
                title_elements + [element],
                content_type,
                page_number,
            )
            _attach_section_metadata(
                chunk,
                current_section_id,
                current_section_path,
                current_section_title,
            )
            chunks.append(chunk)
            atomic_pieces_created += 1
            continue

        policy = _get_chunk_policy(content_type, max_tokens, overlap_tokens)
        type_max_tokens = policy["max_tokens"]
        type_overlap = policy["overlap_tokens"]

        if semantic_boundary_before and buffer.texts:
            buffer.flush()

        continuing_long_narrative = (
            not is_atomic
            and content_type in {"text", "structured"}
            and element_token_count > type_max_tokens
            and semantic_page_continuation
            and buffer.crosses_page(page_number)
            and buffer.has_narrative
        )
        if continuing_long_narrative:
            buffer.flush(carry_overlap=True)
            buffer.append(
                text=text,
                element=element,
                token_count=element_token_count,
                page_number=page_number,
                content_type=content_type,
                section_id=current_section_id,
                section_title=current_section_title,
                section_path=current_section_path,
            )
            buffer.flush()
            continue

        if is_atomic or element_token_count > type_max_tokens:
            title = ""
            title_elements = []
            if is_atomic or content_type in {"text", "structured"}:
                title, title_elements = buffer.take_title_prefix(page_number)
            if not title_elements:
                buffer.flush()
            combined = f"{title}\n\n{text}".strip() if title else text

            if content_type == "code" and appConfig.get(
                "ast_code_chunking_enabled", False
            ):
                source_name = getattr(metadata, "filename", None) or getattr(
                    metadata, "file_name", None
                )
                language_hint = next(
                    (
                        str(value)
                        for value in (
                            getattr(metadata, "code_language", None),
                            getattr(metadata, "programming_language", None),
                            getattr(metadata, "language", None),
                            source_name,
                        )
                        if value
                    ),
                    None,
                )
                context_reserve = min(
                    max(0, int(appConfig.get("code_context_reserve_tokens", 96))),
                    max(0, type_max_tokens // 4),
                )
                code_token_budget = max(1, type_max_tokens - context_reserve)
                segments = chunk_code(
                    combined,
                    code_token_budget,
                    lambda value: count_tokens(tokenizer, value),
                    language_hint=language_hint,
                    sql_dialect=appConfig.get("sql_code_dialect", "oracle"),
                    source_name=source_name,
                )
                for segment in segments:
                    chunk = _composite(
                        segment.code,
                        title_elements + [element],
                        content_type,
                        page_number,
                    )
                    chunk.metadata.code_symbol = segment.symbol
                    chunk.metadata.code_start_line = segment.start_line
                    chunk.metadata.code_end_line = segment.end_line
                    chunk.metadata.code_context = segment.code_context
                    chunk.metadata.code_language = segment.language
                    chunk.metadata.code_node_type = segment.node_type
                    chunk.metadata.code_parse_status = segment.parse_status
                    chunk.metadata.code_structural_path = segment.structural_path
                    chunk.metadata.code_definitions = segment.definitions
                    chunk.metadata.code_references = segment.references
                    chunk.metadata.code_calls = segment.calls
                    chunk.metadata.code_fragment_index = segment.fragment_index
                    chunk.metadata.code_fragment_count = segment.fragment_count
                    chunk.metadata.code_source_exact = segment.source_exact
                    chunk.metadata.decorators = segment.decorators
                    chunk.metadata.base_classes = segment.base_classes
                    chunk.metadata.nested_class_path = segment.nested_class_path
                    if segment.language == "sql":
                        chunk.metadata.sql_dialect = segment.sql_dialect
                        chunk.metadata.sql_targets = segment.sql_targets
                        chunk.metadata.sql_tables = segment.sql_tables
                        chunk.metadata.sql_columns = segment.sql_columns
                        chunk.metadata.sql_outputs = segment.sql_outputs
                        chunk.metadata.sql_ctes = segment.sql_ctes
                        chunk.metadata.sql_functions = segment.sql_functions
                    _attach_section_metadata(
                        chunk,
                        current_section_id,
                        current_section_path,
                        current_section_title,
                    )
                    chunks.append(chunk)
                    atomic_pieces_created += 1
                continue

            pieces = (
                split_table_by_rows(
                    tokenizer,
                    combined,
                    max_tokens=type_max_tokens,
                )
                if content_type == "table"
                else split_text_with_spans(
                    tokenizer,
                    combined,
                    max_tokens=type_max_tokens,
                    overlap_tokens=type_overlap,
                )
            )
            atomic_pieces_created += len(pieces)
            for piece_index, piece in enumerate(pieces):
                piece_text = str(getattr(piece, "text", piece))
                original_elements = title_elements + [element]
                if content_type == "table" and len(pieces) > 1:
                    fragment = _table_fragment(
                        element,
                        piece_text,
                        piece_index,
                        len(pieces),
                    )
                    original_elements = title_elements + [fragment]
                chunk = _composite(
                    piece_text,
                    original_elements,
                    content_type,
                    page_number,
                )
                _attach_section_metadata(
                    chunk,
                    current_section_id,
                    current_section_path,
                    current_section_title,
                )
                _attach_window_metadata(chunk, piece)
                chunk.metadata.semantic_boundary_before = bool(
                    semantic_boundary_before and piece_index == 0
                )
                chunks.append(chunk)
            continue

        # A heading closes an existing body, but consecutive headings are kept
        # pending and attached to the next body/atomic element. This avoids
        # indexing breadcrumb-like headings as tiny standalone chunks while
        # retaining their original order and provenance.
        if (
            semantic_boundary_before
            or (buffer.crosses_page(page_number) and not semantic_page_continuation)
            or (
                content_type in {"text", "structured"}
                and buffer.crosses_section(current_section_id)
            )
            or (content_type == "title" and buffer.has_narrative)
        ):
            buffer.flush()
        elif buffer.tokens + element_token_count > max_tokens:
            buffer.flush(
                carry_overlap=buffer.can_overlap_with(
                    page_number=page_number,
                    section_id=current_section_id,
                    content_type=content_type,
                    allow_cross_page=semantic_page_continuation,
                )
            )
        buffer.append(
            text=text,
            element=element,
            token_count=element_token_count,
            page_number=page_number,
            content_type=content_type,
            section_id=current_section_id,
            section_title=current_section_title,
            section_path=current_section_path,
        )

    buffer.flush()
    semantic_segment = 0
    for chunk in chunks:
        if getattr(chunk.metadata, "semantic_boundary_before", False):
            semantic_segment += 1
        chunk.metadata.semantic_segment_id = f"semantic-{semantic_segment}"
    final_chunks, metrics = finalize_chunks(
        chunks,
        tokenizer=tokenizer,
        raw_pieces_created=(atomic_pieces_created + buffer.raw_pieces_created),
        type_counts=type_counts,
        count_tokens=count_tokens,
        build_parent_chunks=_build_parent_chunks,
        parent_enabled=appConfig.get("parent_chunk_enabled", False),
        parent_max_tokens=appConfig.get("parent_chunk_max_tokens", 1200),
        parent_max_children=appConfig.get("parent_chunk_max_children", 5),
        child_max_tokens=max_tokens,
        min_chunk_tokens=appConfig.get("chunk_min_tokens", 48),
    )
    similarities = list(semantic_plan.similarities.values())
    metrics.update(
        {
            "semantic_chunking_enabled": bool(
                appConfig.get("semantic_boundary_enabled", False)
            ),
            "semantic_units_embedded": semantic_plan.embedded_units,
            "semantic_boundaries": len(semantic_plan.boundaries),
            "semantic_page_continuations": len(semantic_plan.page_continuations),
            "semantic_average_similarity": (
                round(sum(similarities) / len(similarities), 4)
                if similarities
                else None
            ),
            "semantic_fallback_reason": semantic_plan.failure_reason,
        }
    )
    return final_chunks, metrics

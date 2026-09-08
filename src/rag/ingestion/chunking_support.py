"""Backward-compatible facade for chunking helper modules."""

from src.rag.ingestion.chunk_structure import (
    _attach_section_metadata as _attach_section_metadata,
)
from src.rag.ingestion.chunk_structure import (
    _attach_window_metadata as _attach_window_metadata,
)
from src.rag.ingestion.chunk_structure import (
    _build_parent_chunks as _build_parent_chunks,
)
from src.rag.ingestion.chunk_structure import _composite as _composite
from src.rag.ingestion.chunk_structure import (
    _merge_children_to_parent as _merge_children_to_parent,
)
from src.rag.ingestion.chunk_structure import _section_path_parts as _section_path_parts
from src.rag.ingestion.chunk_structure import _semantic_units as _semantic_units
from src.rag.ingestion.chunk_structure import _table_fragment as _table_fragment
from src.rag.ingestion.chunk_structure import (
    build_embedding_text as build_embedding_text,
)
from src.rag.ingestion.chunk_text import _CODE_OCR_ARTIFACTS as _CODE_OCR_ARTIFACTS
from src.rag.ingestion.chunk_text import _CODE_PATTERN as _CODE_PATTERN
from src.rag.ingestion.chunk_text import _SENTENCE_BOUNDARY as _SENTENCE_BOUNDARY
from src.rag.ingestion.chunk_text import _TABLE_ROW_LINE as _TABLE_ROW_LINE
from src.rag.ingestion.chunk_text import TextChunkWindow as TextChunkWindow
from src.rag.ingestion.chunk_text import _bounded_overlap as _bounded_overlap
from src.rag.ingestion.chunk_text import _bounded_prefix as _bounded_prefix
from src.rag.ingestion.chunk_text import _bounded_suffix as _bounded_suffix
from src.rag.ingestion.chunk_text import _choose_semantic_end as _choose_semantic_end
from src.rag.ingestion.chunk_text import (
    _fit_end_to_token_budget as _fit_end_to_token_budget,
)
from src.rag.ingestion.chunk_text import _get_chunk_policy as _get_chunk_policy
from src.rag.ingestion.chunk_text import _get_sentence_overlap as _get_sentence_overlap
from src.rag.ingestion.chunk_text import _is_word_boundary as _is_word_boundary
from src.rag.ingestion.chunk_text import _is_word_character as _is_word_character
from src.rag.ingestion.chunk_text import (
    _snap_end_to_word_boundary as _snap_end_to_word_boundary,
)
from src.rag.ingestion.chunk_text import (
    _snap_start_to_word_boundary as _snap_start_to_word_boundary,
)
from src.rag.ingestion.chunk_text import _token_offsets as _token_offsets
from src.rag.ingestion.chunk_text import _trim_span as _trim_span
from src.rag.ingestion.chunk_text import classify_element as classify_element
from src.rag.ingestion.chunk_text import clean_extracted_code as clean_extracted_code
from src.rag.ingestion.chunk_text import (
    compose_embedding_content as compose_embedding_content,
)
from src.rag.ingestion.chunk_text import count_tokens as count_tokens
from src.rag.ingestion.chunk_text import split_table_by_rows as split_table_by_rows
from src.rag.ingestion.chunk_text import split_text_by_tokens as split_text_by_tokens
from src.rag.ingestion.chunk_text import split_text_with_spans as split_text_with_spans
from src.rag.ingestion.chunk_text import (
    truncate_visual_text_by_tokens as truncate_visual_text_by_tokens,
)

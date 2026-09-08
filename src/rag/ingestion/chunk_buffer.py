"""Stateful packing buffer for narrative ingestion elements."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class ChunkBuffer:
    """Pack compatible small elements and flush them as composite chunks."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        max_tokens: int,
        overlap_tokens: int,
        chunks: list[Any],
        split_text: Callable[..., list[str]],
        overlap_tail: Callable[..., str],
        count_tokens: Callable[[Any, str], int],
        make_composite: Callable[..., Any],
        attach_section: Callable[..., Any],
    ) -> None:
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.chunks = chunks
        self.split_text = split_text
        self.overlap_tail = overlap_tail
        self.count_tokens = count_tokens
        self.make_composite = make_composite
        self.attach_section = attach_section
        self.raw_pieces_created = 0
        self._reset()

    def _reset(self) -> None:
        self.texts: list[str] = []
        self.elements: list[Any] = []
        self.tokens = 0
        self.page = None
        self.last_page = None
        self.pages: list[int] = []
        self.content_type = "text"
        self.section_id = None
        self.section_title = None
        self.section_path: list[str] = []
        self.has_narrative = False
        self.is_overlap_only = False
        self.incoming_overlap_text = ""

    def flush(self, *, carry_overlap: bool = False) -> None:
        carry_text = ""
        carry_elements: list[Any] = []
        carry_state = None
        if self.texts:
            if self.is_overlap_only:
                self._reset()
                return
            combined_text = "\n\n".join(self.texts)
            pieces = self.split_text(
                self.tokenizer,
                combined_text,
                max_tokens=self.max_tokens,
                overlap_tokens=self.overlap_tokens,
            )
            self.raw_pieces_created += len(pieces)
            for piece_index, piece in enumerate(pieces):
                piece_text = str(getattr(piece, "text", piece))
                chunk = self.make_composite(
                    piece_text,
                    list(self.elements),
                    self.content_type,
                    self.page,
                )
                self.attach_section(
                    chunk,
                    self.section_id,
                    self.section_path,
                    self.section_title,
                )
                if self.pages:
                    chunk.metadata.source_pages = list(self.pages)
                    if len(self.pages) > 1:
                        chunk.metadata.page_end = self.pages[-1]
                overlap_prefix = str(
                    getattr(piece, "overlap_prefix", "") or ""
                )
                if (
                    piece_index == 0
                    and self.incoming_overlap_text
                    and piece_text.startswith(self.incoming_overlap_text)
                ):
                    overlap_prefix = self.incoming_overlap_text
                chunk.metadata.overlap_prefix_text = overlap_prefix
                chunk.metadata.overlap_prefix_tokens = (
                    self.count_tokens(self.tokenizer, overlap_prefix)
                    if overlap_prefix
                    else 0
                )
                start_char = getattr(piece, "start_char", None)
                end_char = getattr(piece, "end_char", None)
                if start_char is not None:
                    chunk.metadata.chunk_window_start_char = int(start_char)
                if end_char is not None:
                    chunk.metadata.chunk_window_end_char = int(end_char)
                first_metadata = (
                    getattr(self.elements[0], "metadata", None)
                    if self.elements
                    else None
                )
                chunk.metadata.semantic_boundary_before = bool(
                    piece_index == 0
                    and getattr(first_metadata, "semantic_boundary_before", False)
                )
                self.chunks.append(chunk)
            if carry_overlap and self.has_narrative and self.overlap_tokens > 0:
                carry_text = self.overlap_tail(
                    combined_text,
                    overlap_tokens=self.overlap_tokens,
                    tokenizer=self.tokenizer,
                )
                if carry_text:
                    # Keep only a bounded suffix of source elements for citation
                    # provenance.  The carried text itself is the authoritative
                    # overlap boundary; these elements identify its source.
                    carry_elements = list(self.elements[-3:])
                    carry_page = self.last_page
                    carry_state = (
                        carry_page,
                        carry_page,
                        [carry_page] if carry_page is not None else [],
                        self.content_type,
                        self.section_id,
                        self.section_title,
                        list(self.section_path),
                    )
        self._reset()
        if carry_text and carry_state is not None:
            (
                self.page,
                self.last_page,
                self.pages,
                self.content_type,
                self.section_id,
                self.section_title,
                self.section_path,
            ) = carry_state
            self.texts = [carry_text]
            self.elements = carry_elements
            self.tokens = self.count_tokens(self.tokenizer, carry_text)
            self.has_narrative = True
            self.is_overlap_only = True
            self.incoming_overlap_text = carry_text

    def take_title_prefix(self, page_number: int | None) -> tuple[str, list[Any]]:
        """Detach a pending same-page title for an atomic element."""

        if not (
            self.texts
            and self.content_type == "title"
            and (self.page is None or page_number is None or self.page == page_number)
        ):
            return "", []
        prefix = "\n\n".join(self.texts)
        elements = list(self.elements)
        self._reset()
        return prefix, elements

    def crosses_page(self, page_number: int | None) -> bool:
        return (
            self.last_page is not None
            and page_number is not None
            and self.last_page != page_number
        )

    def crosses_section(self, section_id: str | None) -> bool:
        """Return whether an explicit logical section boundary was reached."""

        return bool(self.texts) and self.section_id != section_id

    def can_overlap_with(
        self,
        *,
        page_number: int | None,
        section_id: str | None,
        content_type: str,
        allow_cross_page: bool = False,
    ) -> bool:
        """Return whether a capacity flush may carry narrative context."""

        same_page = (
            allow_cross_page
            or self.last_page is None
            or page_number is None
            or self.last_page == page_number
        )
        same_section = self.section_id == section_id
        return (
            bool(self.texts)
            and self.has_narrative
            and content_type in {"text", "structured"}
            and same_page
            and same_section
        )

    def append(
        self,
        *,
        text: str,
        element: Any,
        token_count: int,
        page_number: int | None,
        content_type: str,
        section_id: str | None,
        section_title: str | None,
        section_path: list[str],
    ) -> None:
        if not self.texts:
            self.page = page_number
            self.last_page = page_number
            self.pages = [page_number] if page_number is not None else []
            self.content_type = content_type
            self.section_id = section_id
            self.section_title = section_title
            self.section_path = list(section_path)
        elif content_type == "title" and not self.has_narrative:
            # Consecutive headings form one pending heading chain.  Attribute
            # that chain to the most specific/latest heading so the following
            # body receives the correct section metadata.
            self.section_id = section_id
            self.section_title = section_title
            self.section_path = list(section_path)
        elif content_type in {"text", "structured"}:
            # Once a heading gains a body it is a narrative/structured child,
            # not a standalone searchable title chunk.
            if self.content_type == "title" or content_type == "structured":
                self.content_type = content_type
        self.texts.append(text)
        self.elements.append(element)
        self.tokens += token_count
        self.last_page = page_number if page_number is not None else self.last_page
        if page_number is not None and page_number not in self.pages:
            self.pages.append(page_number)
        self.is_overlap_only = False
        if content_type in {"text", "structured"}:
            self.has_narrative = True

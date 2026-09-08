"""Neighbor, parent, and multimodal context expansion implementations."""



from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.parent_child import is_parent_chunk_record
from src.rag.retrieval.context_budget import default_context_token_count
from src.rag.retrieval.metadata import (
    json_mapping,
)
from src.rag.retrieval.neighbor_selection import (
    is_heading_anchor_chunk,
    is_meaningful_neighbor_chunk,
    semantic_segment_id,
)
from src.services.oracle_db import oracle

logger = get_logger(__name__)

# Backward-compatible aliases retained for existing callers and diagnostics.
_default_context_token_count = default_context_token_count


def _expand_with_neighbors(chunks, radius=1, max_total_chunks=24):
    """Reserve bounded slots for logical narrative neighbors of strong hits."""

    try:
        safe_radius = max(0, min(8, int(radius)))
        safe_total = max(0, int(max_total_chunks))
    except (TypeError, ValueError):
        return []
    if not chunks or safe_total == 0:
        return []

    parents_by_id: dict[str, dict] = {}
    anonymous_parents: list[dict] = []
    for list_rank, source_chunk in enumerate(chunks):
        chunk = dict(source_chunk)
        if chunk.get("is_enabled") is False or chunk.get("is_enabled") == 0:
            continue
        try:
            parent_rank = int(chunk.get("_retrieval_rank", list_rank))
        except (TypeError, ValueError):
            parent_rank = list_rank
        chunk["_parent_rank"] = parent_rank
        chunk["_is_neighbor"] = False
        chunk_id = chunk.get("id")
        if chunk_id:
            parents_by_id.setdefault(str(chunk_id), chunk)
        else:
            anonymous_parents.append(chunk)

    parents = sorted(
        [*parents_by_id.values(), *anonymous_parents],
        key=lambda item: item["_parent_rank"],
    )[:safe_total]
    heading_parent_ids = {
        str(parent["id"])
        for parent in parents
        if parent.get("id") and is_heading_anchor_chunk(parent)
    }
    normal_max_additions = max(
        0, int(appConfig.get("neighbor_expansion_max_chunks", 2))
    )
    heading_max_additions = max(
        1,
        int(appConfig.get("neighbor_heading_expansion_max_chunks", 4)),
    )
    max_additions = min(
        max(
            normal_max_additions,
            heading_max_additions if heading_parent_ids else 0,
        ),
        max(0, safe_total - 1),
    )
    if safe_radius == 0 or max_additions == 0:
        return parents

    parent_ids = {str(chunk["id"]) for chunk in parents if chunk.get("id")}
    candidates_by_id: dict[str, dict] = {}
    for parent in parents:
        parent_id = parent.get("id")
        doc_id = parent.get("document_id")
        section_id = parent.get("section_id")
        page_number = parent.get("page_number")
        try:
            parent_index = int(parent.get("chunk_index"))
        except (TypeError, ValueError):
            continue
        if not parent_id or not doc_id:
            continue
        is_heading_anchor = str(parent_id) in heading_parent_ids
        parent_semantic_segment = semantic_segment_id(parent)
        requested_radius = heading_max_additions if is_heading_anchor else safe_radius

        try:
            rpc_res = oracle.rpc(
                "get_neighbor_chunks",
                {
                    "p_document_id": doc_id,
                    "p_chunk_index": parent_index,
                    "p_chunk_id": parent_id,
                    "p_section_id": section_id,
                    "p_radius": requested_radius,
                    "p_allow_forward_section_transition": is_heading_anchor,
                    "p_forward_only": is_heading_anchor,
                },
            ).execute()
            neighbors = rpc_res.data or []
        except Exception as exc:
            logger.debug(
                "neighbor_expansion_failed",
                document_id=doc_id,
                chunk_index=parent_index,
                error=str(exc),
            )
            continue

        for source_neighbor in neighbors:
            if (
                source_neighbor.get("is_enabled") is False
                or source_neighbor.get("is_enabled") == 0
            ):
                continue
            neighbor_id = source_neighbor.get("id")
            if not neighbor_id or str(neighbor_id) in parent_ids:
                continue
            if str(source_neighbor.get("document_id")) != str(doc_id):
                continue
            try:
                neighbor_index = int(source_neighbor.get("chunk_index"))
            except (TypeError, ValueError):
                continue
            distance = abs(neighbor_index - parent_index)
            if distance == 0 or distance > requested_radius:
                continue
            same_section = str(source_neighbor.get("section_id") or "") == str(
                section_id or ""
            )
            forward_heading_continuation = (
                is_heading_anchor
                and neighbor_index > parent_index
                and distance <= heading_max_additions
                and (
                    page_number is None
                    or str(source_neighbor.get("page_number")) == str(page_number)
                    or (
                        str(source_neighbor.get("page_number")).isdigit()
                        and str(page_number).isdigit()
                        and int(source_neighbor["page_number"]) == int(page_number) + 1
                    )
                )
            )
            if not same_section and not forward_heading_continuation:
                continue
            neighbor_semantic_segment = semantic_segment_id(source_neighbor)
            if (
                not forward_heading_continuation
                and parent_semantic_segment
                and neighbor_semantic_segment
                and parent_semantic_segment != neighbor_semantic_segment
            ):
                continue
            if not is_meaningful_neighbor_chunk(source_neighbor):
                continue

            candidate = dict(source_neighbor)
            candidate["_parent_rank"] = parent["_parent_rank"]
            candidate["_is_neighbor"] = True
            candidate["_is_context_group_member"] = False
            candidate["_neighbor_of"] = str(parent_id)
            candidate["_neighbor_distance"] = distance
            candidate["_neighbor_side"] = (
                "before" if neighbor_index < parent_index else "after"
            )
            candidate["_section_transition"] = not same_section
            candidate["_heading_continuation"] = forward_heading_continuation
            candidate["_same_page"] = page_number is None or str(
                candidate.get("page_number")
            ) == str(page_number)
            previous = candidates_by_id.get(str(neighbor_id))
            candidate_key = (
                candidate["_parent_rank"],
                int(not candidate["_same_page"]),
                distance,
                neighbor_index,
            )
            if previous is None:
                candidates_by_id[str(neighbor_id)] = candidate
            else:
                previous_key = (
                    previous["_parent_rank"],
                    int(not previous["_same_page"]),
                    previous["_neighbor_distance"],
                    int(previous["chunk_index"]),
                )
                if candidate_key < previous_key:
                    candidates_by_id[str(neighbor_id)] = candidate

    ordered_candidates = sorted(
        candidates_by_id.values(),
        key=lambda item: (
            item["_parent_rank"],
            int(not item["_same_page"]),
            item["_neighbor_distance"],
            int(item["chunk_index"]),
        ),
    )
    if not ordered_candidates:
        return parents

    provisional_parent_limit = max(1, safe_total - max_additions)
    retained_parents = parents[:provisional_parent_limit]
    retained_parent_ids = {
        str(parent["id"]) for parent in retained_parents if parent.get("id")
    }
    additions: list[dict] = []
    normal_addition_count = 0
    for candidate in ordered_candidates:
        if candidate["_neighbor_of"] not in retained_parent_ids:
            continue
        if not candidate.get("_heading_continuation"):
            if normal_addition_count >= normal_max_additions:
                continue
            normal_addition_count += 1
        additions.append(candidate)
        if len(additions) >= max_additions:
            break

    # If fewer usable neighbors exist, backfill the unused slots with the next
    # strongest reranked parents instead of wasting context capacity.
    final_parent_limit = max(1, safe_total - len(additions))
    retained_parents = parents[:final_parent_limit]
    additions_by_parent: dict[str, list[dict]] = {}
    for addition in additions:
        additions_by_parent.setdefault(addition["_neighbor_of"], []).append(addition)

    result: list[dict] = []
    seen_ids: set[str] = set()
    seen_content: set[str] = set()

    def append_unique(chunk: dict) -> None:
        chunk_id = str(chunk.get("id") or "")
        fingerprint = " ".join(str(chunk.get("content") or "").split()).casefold()
        if (chunk_id and chunk_id in seen_ids) or (
            fingerprint and fingerprint in seen_content
        ):
            return
        if chunk_id:
            seen_ids.add(chunk_id)
        if fingerprint:
            seen_content.add(fingerprint)
        result.append(chunk)

    for parent in retained_parents:
        related = additions_by_parent.get(str(parent.get("id")), [])
        before = sorted(
            (item for item in related if item["_neighbor_side"] == "before"),
            key=lambda item: int(item["chunk_index"]),
        )
        after = sorted(
            (item for item in related if item["_neighbor_side"] == "after"),
            key=lambda item: int(item["chunk_index"]),
        )
        for item in before:
            append_unique(item)
        append_unique(parent)
        for item in after:
            append_unique(item)

    for parent in parents[final_parent_limit:]:
        if len(result) >= safe_total:
            break
        append_unique(parent)

    return result[:safe_total]


def _expand_with_parents(
    chunks,
    *,
    max_total_chunks=24,
    max_parent_expansions=4,
    min_child_ratio=0.4,
):
    """Adaptively replace related child hits with validated parent context."""

    try:
        safe_total = max(0, int(max_total_chunks))
        safe_expansions = max(0, min(8, int(max_parent_expansions)))
        safe_ratio = min(1.0, max(0.0, float(min_child_ratio)))
    except (TypeError, ValueError):
        return list(chunks or [])
    if not chunks or safe_total == 0 or safe_expansions == 0:
        return list(chunks or [])[:safe_total]

    child_ids = [
        str(chunk["id"])
        for chunk in chunks
        if chunk.get("id") and chunk.get("parent_chunk_id")
    ]
    if not child_ids:
        return list(chunks)[:safe_total]
    try:
        response = oracle.rpc(
            "get_parent_chunks_for_children",
            {"p_chunk_ids": child_ids},
        ).execute()
        parent_rows = response.data or []
    except Exception as exc:
        logger.debug("parent_expansion_failed", error=str(exc))
        return list(chunks)[:safe_total]

    source_by_id = {str(chunk["id"]): chunk for chunk in chunks if chunk.get("id")}
    parent_groups: dict[str, dict] = {}
    for row in parent_rows:
        child_id = str(row.get("_retrieved_child_id") or "")
        source = source_by_id.get(child_id)
        parent_id = str(row.get("id") or "")
        original = json_mapping(row.get("original_content"))
        declared_child_ids = list(
            dict.fromkeys(
                str(value) for value in original.get("child_chunk_ids") or [] if value
            )
        )
        if (
            not source
            or not parent_id
            or str(source.get("parent_chunk_id") or "") != parent_id
            or str(source.get("document_id") or "") != str(row.get("document_id") or "")
            or not is_parent_chunk_record(row)
            or (declared_child_ids and child_id not in declared_child_ids)
        ):
            continue
        group = parent_groups.setdefault(
            parent_id,
            {
                "parent": row,
                "hit_ids": [],
                "declared_ids": declared_child_ids,
            },
        )
        if child_id not in group["hit_ids"]:
            group["hit_ids"].append(child_id)

    parents_by_child: dict[str, dict] = {}
    parent_match_stats: dict[str, tuple[int, int, float]] = {}
    for parent_id, group in parent_groups.items():
        parent = group["parent"]
        original = json_mapping(parent.get("original_content"))
        declared_ids = group["declared_ids"]
        try:
            declared_count = int(original.get("child_count") or 0)
        except (TypeError, ValueError):
            declared_count = 0
        total_children = len(declared_ids) or declared_count
        hit_ids = group["hit_ids"]
        if total_children < 2 or len(hit_ids) > total_children:
            continue
        match_ratio = len(hit_ids) / total_children
        if match_ratio + 1e-12 < safe_ratio:
            continue
        parent_match_stats[parent_id] = (
            len(hit_ids),
            total_children,
            match_ratio,
        )
        for child_id in hit_ids:
            parents_by_child[child_id] = parent

    result: list[dict] = []
    parent_positions: dict[str, int] = {}
    expansion_count = 0
    for source in chunks:
        child_id = str(source.get("id") or "")
        parent = parents_by_child.get(child_id)
        if parent is None or (
            str(parent.get("id") or "") not in parent_positions
            and expansion_count >= safe_expansions
        ):
            result.append(source)
            continue

        parent_id = str(parent["id"])
        existing_position = parent_positions.get(parent_id)
        if existing_position is not None:
            existing = result[existing_position]
            retrieved_ids = existing.setdefault("_retrieved_child_ids", [])
            if child_id and child_id not in retrieved_ids:
                retrieved_ids.append(child_id)
            continue

        candidate = dict(parent)
        candidate["_is_parent_context"] = True
        candidate["_retrieved_child_id"] = child_id
        candidate["_retrieved_child_ids"] = [child_id] if child_id else []
        candidate["_retrieval_rank"] = source.get("_retrieval_rank")
        candidate["_parent_rank"] = source.get(
            "_parent_rank", source.get("_retrieval_rank")
        )
        candidate["_is_neighbor"] = False
        candidate["_is_context_group_member"] = False
        candidate["_expanded_from_neighbor"] = bool(source.get("_is_neighbor"))
        candidate["_expanded_from_context_group"] = bool(
            source.get("_is_context_group_member")
        )
        hit_count, child_count, match_ratio = parent_match_stats[parent_id]
        candidate["_parent_hit_count"] = hit_count
        candidate["_parent_child_count"] = child_count
        candidate["_parent_match_ratio"] = match_ratio
        for score_key in (
            "similarity",
            "score",
            "_vector_score",
            "_bm25_score",
            "_rrf_score",
            "_reranker_score",
            "_quality_score",
            "_quality_multiplier",
            "_quality_base_score",
            "_source_priority",
            "_source_priority_multiplier",
            "_priority_adjusted_score",
            "_oracle_text_score",
            "_retrieval_backend",
            "_fusion_paths",
        ):
            if score_key in source:
                candidate[score_key] = source[score_key]
        parent_positions[parent_id] = len(result)
        result.append(candidate)
        expansion_count += 1

    return result[:safe_total]


def _expand_with_context_groups(chunks, max_total_chunks=24):
    """Reserve bounded context slots for explicit multimodal relationships."""
    if not appConfig.get("context_group_expansion_enabled", True):
        return chunks

    if not chunks:
        return chunks

    chunk_ids = [c.get("id") for c in chunks if c.get("id")]
    if not chunk_ids:
        return chunks

    try:
        rpc_res = oracle.rpc(
            "get_context_group_members_for_chunks",
            {"p_chunk_ids": chunk_ids},
        ).execute()
        members = rpc_res.data or []
    except Exception as exc:
        logger.debug("context_group_expansion_failed", error=str(exc))
        return chunks

    original_ids = {chunk.get("id") for chunk in chunks if chunk.get("id")}
    rank_map = {
        chunk.get("id"): index for index, chunk in enumerate(chunks) if chunk.get("id")
    }
    min_score = appConfig.get("context_group_min_link_score", 0.65)
    max_expansions = min(
        appConfig.get("context_group_max_expansion_chunks", 3),
        max(0, max_total_chunks - 1),
    )

    best_members: dict[str, dict] = {}
    for member in members:
        if member.get("is_enabled") is False or member.get("is_enabled") == 0:
            continue
        member_id = member.get("id")
        if not member_id or member_id in original_ids:
            continue
        score = float(member.get("_relation_score") or 0.0)
        if score < min_score:
            continue
        query_id = member.get("_original_query_chunk_id")
        parent_rank = rank_map.get(query_id, len(chunks))
        candidate = dict(member)
        candidate["_parent_rank"] = parent_rank
        candidate["_is_neighbor"] = False
        candidate["_is_context_group_member"] = True
        previous = best_members.get(str(member_id))
        if previous is None or (
            parent_rank,
            -score,
        ) < (
            previous["_parent_rank"],
            -float(previous.get("_relation_score") or 0.0),
        ):
            best_members[str(member_id)] = candidate

    additions = sorted(
        best_members.values(),
        key=lambda item: (
            item["_parent_rank"],
            -float(item.get("_relation_score") or 0.0),
            int(item.get("chunk_index") or 0),
        ),
    )[:max_expansions]
    if not additions:
        return chunks[:max_total_chunks]

    # Reranking usually fills the whole final budget. Reserve explicit support
    # slots by retiring only the lowest-ranked base chunks.
    base_limit = max(1, max_total_chunks - len(additions))
    base_chunks = list(chunks[:base_limit])
    additions_by_rank: dict[int, list[dict]] = {}
    for addition in additions:
        additions_by_rank.setdefault(addition["_parent_rank"], []).append(addition)

    result: list[dict] = []
    seen_ids: set[str] = set()
    for rank, chunk in enumerate(base_chunks):
        chunk_id = chunk.get("id")
        if chunk_id:
            seen_ids.add(str(chunk_id))
        result.append(chunk)
        for addition in additions_by_rank.get(rank, []):
            addition_id = str(addition.get("id"))
            if addition_id not in seen_ids:
                seen_ids.add(addition_id)
                result.append(addition)

    # A related member may belong to a base chunk just outside the retained
    # prefix; keep it only if budget remains, then backfill original results.
    for addition in additions:
        addition_id = str(addition.get("id"))
        if len(result) < max_total_chunks and addition_id not in seen_ids:
            seen_ids.add(addition_id)
            result.append(addition)
    for chunk in chunks[base_limit:]:
        chunk_id = str(chunk.get("id"))
        if len(result) >= max_total_chunks:
            break
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            result.append(chunk)

    return result[:max_total_chunks]


_LOCAL_SEARCH_UNSET = object()


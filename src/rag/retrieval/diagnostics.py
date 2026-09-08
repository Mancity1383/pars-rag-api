"""Static diagnostics metadata for retrieval playground traces."""

STAGE_DIAGNOSTICS = {
    "normalization": {
        "component": "Query preprocessor",
        "code_file": "src/utils/persian_normalizer.py",
        "checks": [
            "Normalize Persian and Arabic characters",
            "Normalize digits and whitespace",
            "Preserve identifiers and query intent",
        ],
    },
    "text_to_sql": {
        "component": "Structured-query router",
        "code_file": "src/rag/retrieval/text_to_sql/router.py",
        "checks": [
            "Detect tabular or analytical intent",
            "Match query to catalogued spreadsheet sources",
            "Validate deterministic SQL eligibility",
        ],
    },
    "relational_executed": {
        "component": "Text-to-SQL executor",
        "code_file": "src/rag/retrieval/text_to_sql/executor.py",
        "checks": [
            "Enforce read-only SQL policy",
            "Execute bounded Oracle query",
            "Attach row-level provenance",
        ],
    },
    "query_expansion": {
        "component": "Multi-query generator",
        "code_file": "src/rag/retrieval/query_expansion.py",
        "checks": [
            "Generate semantic query variants",
            "Keep the original query as highest priority",
            "Limit expansion count",
        ],
    },
    "cross_language_expansion": {
        "component": "Conditional multilingual query translator",
        "code_file": "src/rag/retrieval/query_expansion.py",
        "checks": [
            "Detect query language",
            "Translate only on configured language mismatch",
            "Preserve original query, identifiers, numbers and constraints",
        ],
    },
    "retrieval": {
        "component": "Hybrid Oracle/application search engine",
        "code_file": "src/rag/retrieval/oracle_search.py",
        "checks": [
            "Generate bounded active-generation candidates in Oracle",
            "Keep exact-vector mode available when ANN is unsuitable",
            "Rerank Oracle Text candidates with Persian-aware BM25",
            "Fall back to independent local ranking on backend failure",
            "Fuse rankings with configured weights",
        ],
    },
    "retrieval_completed": {
        "component": "Candidate collector",
        "code_file": "src/rag/retrieval/fusion.py",
        "checks": [
            "Merge retrieval result lists",
            "Remove invalid candidates",
            "Apply candidate-count limit",
        ],
    },
    "metadata_filter": {
        "component": "Typed retrieval metadata filter",
        "code_file": "src/rag/retrieval/metadata.py",
        "checks": [
            "Filter documents before loading vectors",
            "Filter language, content type and TOC path",
            "Exclude disabled chunks",
        ],
    },
    "source_priority": {
        "component": "Bounded source-priority scorer",
        "code_file": "src/rag/retrieval/metadata.py",
        "checks": [
            "Apply at most a 15 percent multiplicative adjustment",
            "Never create relevance for a zero-score chunk",
            "Preserve relevance scores for inspection",
        ],
    },
    "reranking": {
        "component": "Cross-encoder reranker",
        "code_file": "src/rag/retrieval/reranker.py",
        "checks": [
            "Score query-to-chunk relevance",
            "Normalize reranker scores",
            "Keep highest-confidence chunks",
        ],
    },
    "quality_filter": {
        "component": "Retrieval quality gate",
        "code_file": "src/rag/retrieval/quality.py",
        "checks": [
            "Detect duplicate and near-duplicate chunks",
            "Penalize noisy or low-information content",
            "Limit excessive chunks from one source",
        ],
    },
    "neighbor_expansion": {
        "component": "Section-neighbor expander",
        "code_file": "src/rag/retrieval/index.py",
        "checks": [
            "Find adjacent chunks in the same section",
            "Preserve parent retrieval rank",
            "Respect context-size budget",
        ],
    },
    "parent_expansion": {
        "component": "Parent-child context resolver",
        "code_file": "src/rag/retrieval/index.py",
        "checks": [
            "Resolve stored parents only from retrieved child IDs",
            "Require a configured matched-child ratio before expansion",
            "Deduplicate children that share one parent",
            "Keep parents outside vector and lexical candidate ranking",
            "Respect the final token budget after expansion",
        ],
    },
    "context_group_expansion": {
        "component": "Multimodal context linker",
        "code_file": "src/rag/retrieval/index.py",
        "checks": [
            "Resolve image/table and explanatory-text relationships",
            "Enforce active document generation",
            "Apply relation-score and final-context budgets",
        ],
    },
    "context_building": {
        "component": "Grounded-context builder",
        "code_file": "src/rag/retrieval/context_builder.py",
        "checks": [
            "Deduplicate text and table payloads",
            "Resolve document names and source locations",
            "Build exact citation excerpts",
        ],
    },
}


_PLAYGROUND_SETTING_KEYS = {
    "rag_strategy",
    "chunks_per_search",
    "final_context_size",
    "similarity_threshold",
    "number_of_queries",
    "vector_weight",
    "keyword_weight",
    "cross_language_enabled",
    "cross_language_targets",
    "source_priority_enabled",
    "metadata_filters",
    "vector_backend",
    "keyword_backend",
}


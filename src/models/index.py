from enum import Enum
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


def _required_text(value: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValueError("Value must contain non-whitespace text")
    return normalized


class ProjectCreate(BaseModel):
    name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="The name of the project",
    )
    description: Optional[str] = Field(
        None,
        max_length=4000,
        description="Project description",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _required_text(value)


class ChatCreate(BaseModel):
    title: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="The title of the chat",
    )
    project_id: str = Field(
        ...,
        min_length=1,
        max_length=36,
        description="The ID of the project",
    )

    @field_validator("title", "project_id")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        return _required_text(value)


class ProjectSettings(BaseModel):
    embedding_model: str = Field(
        ..., min_length=1, max_length=255, description="The embedding model to use"
    )
    rag_strategy: Literal[
        "vector", "basic", "hybrid", "multi-query-vector", "multi-query-hybrid"
    ] = Field(..., description="The RAG strategy to use")
    chunks_per_search: int = Field(
        ..., ge=1, le=200, description="The number of chunks per search"
    )
    final_context_size: int = Field(..., ge=1, le=40, description="The final context size")
    similarity_threshold: float = Field(
        ..., ge=-1.0, le=1.0, description="The similarity threshold"
    )
    number_of_queries: int = Field(..., ge=1, le=10, description="The number of queries")
    reranking_enabled: Literal[True] = Field(
        default=True,
        description="Reranking is a required retrieval stage and cannot be disabled",
    )
    reranking_model: str = Field(
        ..., min_length=1, max_length=255, description="The reranking model to use"
    )
    vector_weight: float = Field(..., ge=0.0, le=1.0, description="The vector weight")
    keyword_weight: float = Field(..., ge=0.0, le=1.0, description="The keyword weight")
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    cross_language_enabled: bool = False
    cross_language_targets: list[Literal["fa", "en"]] = Field(default_factory=list)
    source_priority_enabled: bool = True
    auto_enrichment_enabled: bool = False
    auto_question_count: int = Field(default=3, ge=0, le=5)
    auto_keyword_count: int = Field(default=12, ge=0, le=30)
    toc_hierarchy_enabled: bool = True
    history_query_rewrite_enabled: bool = False
    history_query_rewrite_max_messages: int = Field(default=6, ge=1, le=20)
    image_ocr_mode: Literal[
        "auto", "best-quality", "paddle", "tesseract", "disabled"
    ] = "auto"

    @field_validator("embedding_model", "reranking_model")
    @classmethod
    def validate_model_names(cls, value: str) -> str:
        return _required_text(value)

    @model_validator(mode="after")
    def validate_fusion_weights(self):
        if (
            self.rag_strategy in {"basic", "hybrid", "multi-query-hybrid"}
            and self.vector_weight + self.keyword_weight <= 0
        ):
            raise ValueError("At least one retrieval weight must be greater than zero")
        return self


class MetadataFilters(BaseModel):
    document_ids: list[str] = Field(default_factory=list, max_length=100)
    file_types: list[str] = Field(default_factory=list, max_length=30)
    source_types: list[str] = Field(default_factory=list, max_length=10)
    languages: list[Literal["fa", "en", "mixed", "unknown"]] = Field(
        default_factory=list
    )
    content_types: list[str] = Field(default_factory=list, max_length=20)
    tags: list[str] = Field(default_factory=list, max_length=50)
    section_prefix: Optional[str] = Field(default=None, max_length=500)
    created_from: Optional[str] = None
    created_to: Optional[str] = None


class RetrievalConfigOverride(BaseModel):
    name: str = Field(default="Configuration", min_length=1, max_length=80)
    rag_strategy: Literal[
        "vector", "basic", "hybrid", "multi-query-vector", "multi-query-hybrid"
    ] = "hybrid"
    chunks_per_search: int = Field(default=30, ge=1, le=200)
    final_context_size: int = Field(default=8, ge=1, le=40)
    similarity_threshold: float = Field(default=0.3, ge=-1.0, le=1.0)
    number_of_queries: int = Field(default=3, ge=1, le=10)
    reranking_enabled: Literal[True] = True
    vector_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    cross_language_enabled: bool = False
    cross_language_targets: list[Literal["fa", "en"]] = Field(default_factory=list)
    source_priority_enabled: bool = True
    metadata_filters: MetadataFilters = Field(default_factory=MetadataFilters)
    vector_backend: Literal["local", "oracle_exact", "oracle_hnsw"] | None = None
    keyword_backend: Literal["local_bm25", "oracle_text_hybrid"] | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _required_text(value)

    @model_validator(mode="after")
    def validate_fusion_weights(self):
        if self.rag_strategy in {"basic", "hybrid", "multi-query-hybrid"}:
            if self.vector_weight + self.keyword_weight <= 0:
                raise ValueError(
                    "At least one retrieval weight must be greater than zero"
                )
        return self


class RetrievalPlaygroundRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    configurations: list[RetrievalConfigOverride] = Field(min_length=1, max_length=3)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        return _required_text(value)


class ChunkUpdateRequest(BaseModel):
    content: Optional[str] = Field(default=None, min_length=1, max_length=200000)
    is_enabled: Optional[bool] = None
    auto_metadata: Optional[dict[str, Any]] = None
    reason: Optional[str] = Field(default=None, max_length=500)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else _required_text(value)

    @model_validator(mode="after")
    def validate_update_payload(self):
        if (
            self.content is None
            and self.is_enabled is None
            and not self.auto_metadata
        ):
            raise ValueError("At least one chunk field must be updated")
        return self


class DocumentRetrievalMetadataUpdate(BaseModel):
    source_priority: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    auto_metadata: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def validate_update_payload(self):
        if self.source_priority is None and not self.auto_metadata:
            raise ValueError("At least one document metadata field must be updated")
        return self



class ProcessingStatus(str, Enum):
    UPLOADING = "uploading"
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    PARTITIONING = "partitioning"
    CHUNKING = "chunking"
    SUMMARISING = "summarising"
    VECTORIZATION = "vectorization"
    COMPLETED = "completed"
    FAILED = "failed"


class UrlRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, description="The URL to process")

    @field_validator("url")
    @classmethod
    def validate_url_text(cls, value: str) -> str:
        return _required_text(value)


class MessageCreate(BaseModel):
    content: str = Field(
        ...,
        min_length=1,
        max_length=20_000,
        description="The content of the message",
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        return _required_text(value)


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class QueryVariations(BaseModel):
    queries: List[str] = Field(..., description="The variations of the query")

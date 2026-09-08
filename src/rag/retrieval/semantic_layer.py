"""Typed semantic metrics and approved source relationships."""

from __future__ import annotations

import json
import os
import threading
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator


class MetricAggregation(str, Enum):
    SUM = "sum"
    COUNT = "count"
    COUNT_DISTINCT = "count_distinct"
    AVG = "avg"
    MIN = "min"
    MAX = "max"


class Additivity(str, Enum):
    ADDITIVE = "additive"
    SEMI_ADDITIVE = "semi_additive"
    NON_ADDITIVE = "non_additive"


class FanoutPolicy(str, Enum):
    SAFE = "safe"
    REQUIRE_PREAGGREGATION = "require_preaggregation"
    REQUIRE_DISTINCT_KEY = "require_distinct_key"
    FORBIDDEN = "forbidden"


class RelationshipStatus(str, Enum):
    APPROVED = "approved"
    PROVISIONAL = "provisional"
    REJECTED = "rejected"


class RelationshipOrigin(str, Enum):
    ADMIN_DEFINED = "admin_defined"
    PROFILE_INFERRED = "profile_inferred"
    USER_CONFIRMED = "user_confirmed"


class _StrictSemanticModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SemanticFilter(_StrictSemanticModel):
    dimension_id: str = Field(min_length=1, max_length=200)
    operator: Literal[
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "between",
        "in",
        "not_in",
        "contains",
        "is_null",
        "not_null",
    ]
    value: Any = None
    security_critical: bool = False


class SemanticMetric(_StrictSemanticModel):
    id: str = Field(min_length=1, max_length=200)
    label: str = Field(min_length=1, max_length=200)
    source_id: str = Field(min_length=1, max_length=200)
    column_id: str = Field(min_length=1, max_length=200)
    aggregate: MetricAggregation
    default_filters: list[SemanticFilter] = Field(default_factory=list)
    grain: str = Field(min_length=1, max_length=200)
    unit: str | None = Field(default=None, max_length=100)
    additivity: Additivity = Additivity.ADDITIVE
    non_additive_dimensions: list[str] = Field(default_factory=list)
    allowed_dimension_ids: list[str] = Field(default_factory=list)
    tenant_id: str | None = None
    project_id: str | None = None
    version: int = Field(default=1, ge=1)


class SemanticRelationship(_StrictSemanticModel):
    id: str = Field(min_length=1, max_length=200)
    left_source_id: str = Field(min_length=1, max_length=200)
    right_source_id: str = Field(min_length=1, max_length=200)
    left_key_ids: list[str] = Field(min_length=1)
    right_key_ids: list[str] = Field(min_length=1)
    cardinality: Literal["1:1", "1:N", "N:1", "N:N"]
    status: RelationshipStatus
    origin: RelationshipOrigin = RelationshipOrigin.ADMIN_DEFINED
    left_grain: str = Field(min_length=1, max_length=200)
    right_grain: str = Field(min_length=1, max_length=200)
    fanout_policy: FanoutPolicy
    required_preaggregation_metric_ids: list[str] = Field(default_factory=list)
    tenant_id: str | None = None
    project_id: str | None = None
    version: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_relationship(self) -> "SemanticRelationship":
        if self.left_source_id == self.right_source_id:
            raise ValueError("Relationship sources must be different")
        if len(self.left_key_ids) != len(self.right_key_ids):
            raise ValueError("left_key_ids and right_key_ids must have equal length")
        if len(set(self.left_key_ids)) != len(self.left_key_ids):
            raise ValueError("Duplicate left join keys are forbidden")
        if len(set(self.right_key_ids)) != len(self.right_key_ids):
            raise ValueError("Duplicate right join keys are forbidden")
        if self.cardinality == "N:N" and self.fanout_policy == FanoutPolicy.SAFE:
            raise ValueError("N:N relationships cannot use fanout_policy='safe'")
        return self


class SemanticLayerRegistry(BaseModel):
    """Process-local registry with safe mutation methods and compatibility dicts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    metrics: dict[str, SemanticMetric] = Field(default_factory=dict)
    relationships: dict[str, SemanticRelationship] = Field(default_factory=dict)
    version: str = "v1"
    _lock: threading.RLock = PrivateAttr(default_factory=threading.RLock)

    def register_metric(self, metric: SemanticMetric, *, replace: bool = False) -> None:
        with self._lock:
            if not replace and metric.id in self.metrics:
                raise ValueError(f"Metric already exists: {metric.id}")
            self.metrics[metric.id] = metric

    def register_relationship(
        self,
        relationship: SemanticRelationship,
        *,
        replace: bool = False,
    ) -> None:
        with self._lock:
            if not replace and relationship.id in self.relationships:
                raise ValueError(f"Relationship already exists: {relationship.id}")
            self.relationships[relationship.id] = relationship

    def get_metric(
        self,
        metric_id: str,
        *,
        tenant_id: str | None = None,
        project_id: str | None = None,
    ) -> SemanticMetric | None:
        with self._lock:
            metric = self.metrics.get(metric_id)
            if metric is None:
                return None
            if tenant_id is not None and metric.tenant_id not in {None, tenant_id}:
                return None
            if project_id is not None and metric.project_id not in {None, project_id}:
                return None
            return metric

    def get_relationship(
        self,
        relationship_id: str,
        *,
        tenant_id: str | None = None,
        project_id: str | None = None,
    ) -> SemanticRelationship | None:
        with self._lock:
            relationship = self.relationships.get(relationship_id)
            if relationship is None:
                return None
            if tenant_id is not None and relationship.tenant_id not in {
                None,
                tenant_id,
            }:
                return None
            if project_id is not None and relationship.project_id not in {
                None,
                project_id,
            }:
                return None
            return relationship

    def clear(self) -> None:
        with self._lock:
            self.metrics.clear()
            self.relationships.clear()

    def save_to_json(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            payload = {
                "schema_version": 1,
                "registry_version": self.version,
                "metrics": [
                    metric.model_dump(mode="json") for metric in self.metrics.values()
                ],
                "relationships": [
                    rel.model_dump(mode="json") for rel in self.relationships.values()
                ],
            }

        temp_path = target.with_suffix(target.suffix + ".tmp")
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temp_path, target)

    @classmethod
    def load_from_json(cls, path: str) -> SemanticLayerRegistry:
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Registry file not found: {path}")

        payload = json.loads(target.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError(
                f"Unsupported semantic registry schema version: {payload.get('schema_version')}"
            )

        registry = cls(version=payload.get("registry_version", "v1"))

        for raw_metric in payload.get("metrics", []):
            registry.register_metric(SemanticMetric.model_validate(raw_metric))

        for raw_rel in payload.get("relationships", []):
            registry.register_relationship(SemanticRelationship.model_validate(raw_rel))

        return registry


GLOBAL_SEMANTIC_REGISTRY = SemanticLayerRegistry()

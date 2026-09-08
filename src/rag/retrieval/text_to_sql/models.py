"""Typed domain contracts for the spreadsheet Text-to-SQL pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TextToSQLError(ValueError):
    """Base exception carrying a stable machine-readable error code."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "UNKNOWN_ERROR",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.retryable = retryable


class TextToSQLCompilationError(TextToSQLError):
    def __init__(
        self,
        message: str,
        *,
        error_code: str = "COMPILATION_ERROR",
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            retryable=retryable,
        )


class TextToSQLValidationError(TextToSQLError):
    def __init__(
        self,
        message: str,
        *,
        error_code: str = "VALIDATION_ERROR",
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            retryable=retryable,
        )


class TextToSQLExecutionError(TextToSQLError):
    def __init__(
        self,
        message: str,
        *,
        error_code: str = "EXECUTION_ERROR",
        retryable: bool = False,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            retryable=retryable,
        )


class TextToSQLClarificationError(ValueError):
    """Raised when the system must ask rather than guess."""

    def __init__(
        self,
        message: str,
        *,
        choices: list[str] | None = None,
        reason: str = "ambiguous_request",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.choices = choices or []
        self.reason = reason


class _StrictPlanModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class SQLFilterPlan(_StrictPlanModel):
    column: str = Field(min_length=1, max_length=200)
    operator: Literal[
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "contains",
        "not_contains",
        "starts_with",
        "ends_with",
        "in",
        "not_in",
        "between",
        "is_null",
        "not_null",
        "is_not_null",  # backwards-compatible alias
    ] = "eq"
    value: str | int | float | None = None
    second_value: str | int | float | None = None
    values: list[str | int | float] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def validate_operands(self) -> "SQLFilterPlan":
        if self.operator == "is_not_null":
            self.operator = "not_null"
        if self.operator in {"is_null", "not_null"}:
            if self.value is not None or self.second_value is not None or self.values:
                raise ValueError(f"{self.operator} does not accept operands")
        elif self.operator in {"in", "not_in"}:
            if not self.values:
                raise ValueError(f"{self.operator} requires values")
            if self.value is not None or self.second_value is not None:
                raise ValueError(f"{self.operator} accepts only values")
        elif self.operator == "between":
            if self.value is None or self.second_value is None:
                raise ValueError("between requires value and second_value")
        elif self.value is None:
            raise ValueError(f"{self.operator} requires value")
        return self


class SQLFilterGroupPlan(_StrictPlanModel):
    logic: Literal["and", "or"] = "and"
    filters: list[SQLFilterPlan] = Field(min_length=1, max_length=20)


class SQLComputedFieldPlan(_StrictPlanModel):
    alias: str = Field(min_length=1, max_length=100)
    operation: Literal[
        "absolute_difference",
        "difference",
        "subtract",
        "addition",
        "add",
        "ratio",
        "percentage_change",
        "percent_change",
        "multiply",
        "divide",
    ]
    left_column: str = Field(min_length=1, max_length=200)
    right_column: str = Field(min_length=1, max_length=200)


class SemanticMetricRef(_StrictPlanModel):
    metric_id: str = Field(min_length=1, max_length=200)


class AdHocMetricDef(_StrictPlanModel):
    operation: Literal[
        "sum",
        "count",
        "count_distinct",
        "avg",
        "min",
        "max",
    ]
    column: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def validate_column(self) -> "AdHocMetricDef":
        if self.operation == "count" and self.column is not None:
            raise ValueError("count means row count and does not accept a column")
        if self.operation != "count" and not self.column:
            raise ValueError(f"{self.operation} requires a column")
        return self


class SQLMetricPlan(_StrictPlanModel):
    semantic: SemanticMetricRef | None = None
    ad_hoc: AdHocMetricDef | None = None
    alias: str = Field(default="result", min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_kind(self) -> "SQLMetricPlan":
        if bool(self.semantic) == bool(self.ad_hoc):
            raise ValueError("metric must contain exactly one of semantic or ad_hoc")
        return self


class SQLOrderPlan(_StrictPlanModel):
    column: str = Field(min_length=1, max_length=200)
    direction: Literal["asc", "desc"] = "asc"


class SQLHavingPlan(_StrictPlanModel):
    metric_alias: str = Field(min_length=1, max_length=100)
    operator: Literal["gt", "gte", "lt", "lte", "eq", "neq", "between"]
    value: int | float
    second_value: int | float | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_metric_name(cls, data: Any) -> Any:
        if isinstance(data, dict) and "metric" in data and "metric_alias" not in data:
            data = dict(data)
            data["metric_alias"] = data.pop("metric")
        return data

    @model_validator(mode="after")
    def validate_between(self) -> "SQLHavingPlan":
        if self.operator == "between" and self.second_value is None:
            raise ValueError("between requires second_value")
        return self


class SQLJoinPlan(_StrictPlanModel):
    relationship_id: str = Field(min_length=1, max_length=200)
    join_type: Literal["inner", "left"] = "inner"


class TextToSQLPlan(_StrictPlanModel):
    applicability: Literal[
        "applicable",
        "not_applicable",
        "needs_clarification",
    ] = "applicable"
    intent: Literal[
        "lookup",
        "list",
        "raw_rows",
        "aggregate",
        "comparison",
        "schema_only",
    ] = "list"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    clarification_required: bool = False
    clarification_question: str | None = Field(default=None, max_length=500)
    source_keys: list[str] = Field(default_factory=list, max_length=20)
    combine_sources: bool = False
    select_columns: list[str] = Field(default_factory=list, max_length=50)
    distinct: bool = False
    filters: list[SQLFilterPlan] = Field(default_factory=list, max_length=30)
    filter_groups: list[SQLFilterGroupPlan] = Field(default_factory=list, max_length=10)
    filter_logic: Literal["and", "or"] = "and"
    computed_fields: list[SQLComputedFieldPlan] = Field(
        default_factory=list, max_length=20
    )
    metrics: list[SQLMetricPlan] = Field(default_factory=list, max_length=20)
    group_by: list[str] = Field(default_factory=list, max_length=20)
    having: list[SQLHavingPlan] = Field(default_factory=list, max_length=20)
    having_logic: Literal["and", "or"] = "and"
    order_by: list[SQLOrderPlan] = Field(default_factory=list, max_length=20)
    joins: list[SQLJoinPlan] = Field(default_factory=list, max_length=1)
    limit: int = Field(default=100, ge=1, le=5000)


class ColumnRole(str, Enum):
    UNKNOWN = "unknown"
    IDENTIFIER = "identifier"
    DIMENSION = "dimension"
    MEASURE = "measure"
    DATE = "date"
    BOOLEAN = "boolean"


@dataclass
class SchemaColumn:
    """Profiled schema column without domain-specific name assumptions."""

    normalized: str
    name: str
    value_count: int = 0
    numeric_count: int = 0
    date_count: int = 0
    samples: list[str] = field(default_factory=list)
    percent_count: int = 0
    distinct_count: int = 0
    total_rows: int = 0
    semantic_role: ColumnRole | str = ColumnRole.UNKNOWN

    @property
    def numeric_ratio(self) -> float:
        return self.numeric_count / max(1, self.value_count)

    @property
    def date_ratio(self) -> float:
        return self.date_count / max(1, self.value_count)

    @property
    def percent_ratio(self) -> float:
        return self.percent_count / max(1, self.value_count)

    @property
    def uniqueness_ratio(self) -> float:
        return self.distinct_count / max(1, self.value_count)

    @property
    def null_ratio(self) -> float:
        if self.total_rows <= 0:
            return 0.0
        return min(
            1.0,
            max(0.0, (self.total_rows - self.value_count) / self.total_rows),
        )

    @property
    def is_identifier(self) -> bool:
        role = ColumnRole(self.semantic_role)
        if role == ColumnRole.IDENTIFIER:
            return True
        if role in {ColumnRole.MEASURE, ColumnRole.DATE, ColumnRole.BOOLEAN}:
            return False

        # Conservative fallback: only exact generic identifier tokens or
        # leading-zero numeric-looking samples. Uniqueness alone is not enough.
        tokens = {
            token.casefold() for token in self.normalized.replace("_", " ").split()
        }
        generic_identifier_tokens = {
            "id",
            "identifier",
            "code",
            "serial",
            "uuid",
            "number",
            "no",
            "شناسه",
            "کد",
            "سریال",
            "شماره",
        }
        if tokens & generic_identifier_tokens:
            return True
        non_empty = [str(value).strip() for value in self.samples if str(value).strip()]
        return bool(non_empty) and all(
            sample.isdigit() and len(sample) > 1 and sample.startswith("0")
            for sample in non_empty
        )

    @property
    def is_numeric(self) -> bool:
        role = ColumnRole(self.semantic_role)
        if role == ColumnRole.MEASURE:
            return True
        if role in {ColumnRole.IDENTIFIER, ColumnRole.DATE, ColumnRole.BOOLEAN}:
            return False
        return (
            not self.is_identifier
            and self.numeric_count > 0
            and self.numeric_ratio >= 0.8
        )

    @property
    def is_date(self) -> bool:
        role = ColumnRole(self.semantic_role)
        if role == ColumnRole.DATE:
            return True
        if role in {ColumnRole.IDENTIFIER, ColumnRole.MEASURE, ColumnRole.BOOLEAN}:
            return False
        return self.date_count > 0 and self.date_ratio >= 0.8

    @property
    def dominant_type(self) -> Literal["number", "percentage", "date", "text"]:
        if self.is_numeric and self.percent_ratio >= 0.8:
            return "percentage"
        if self.is_numeric:
            return "number"
        if self.is_date:
            return "date"
        return "text"


@dataclass
class SpreadsheetSource:
    key: str
    document_id: str
    filename: str
    sheet_name: str
    table_id: str
    columns: set[str]
    profiles: dict[str, SchemaColumn] = field(default_factory=dict)


@dataclass
class CompiledQuery:
    sql: str
    binds: dict[str, Any]
    select_aliases: list[str]
    is_aggregate: bool
    output_labels: dict[str, str] = field(default_factory=dict)
    requested_limit: int = 100
    total_result_rows: int | None = None
    result_truncated: bool = False
    matched_source_rows: int = 0
    join_cardinality: str | None = None
    provenance_sql: str | None = None
    provenance_count_sql: str | None = None
    count_sql: str | None = None

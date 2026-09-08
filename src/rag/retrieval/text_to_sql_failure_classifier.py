from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TextToSQLFailureReason(str, Enum):
    UNKNOWN_SOURCE = "unknown_source"
    UNKNOWN_COLUMN = "unknown_column"
    AMBIGUOUS_COLUMN = "ambiguous_column"
    AMBIGUOUS_SOURCE = "ambiguous_source"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    INVALID_AGGREGATION = "invalid_aggregation"
    INVALID_TYPE_OPERATION = "invalid_type_operation"
    UNSAFE_JOIN = "unsafe_join"
    MANY_TO_MANY_JOIN = "many_to_many_join"
    COLUMN_COLLISION = "column_collision"
    INVALID_PLAN = "invalid_plan"
    ORACLE_COMPILATION_ERROR = "oracle_compilation_error"
    ORACLE_EXECUTION_ERROR = "oracle_execution_error"
    SUSPICIOUS_EMPTY_RESULT = "suspicious_empty_result"
    INVALID_RESULT_SHAPE = "invalid_result_shape"
    LOW_CONFIDENCE = "low_confidence"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"


@dataclass(frozen=True)
class FailureDisposition:
    repairable: bool
    retryable: bool
    requires_clarification: bool
    infrastructure_failure: bool
    reason: TextToSQLFailureReason
    message: str


def classify_text_to_sql_failure(error: Exception | str | None) -> FailureDisposition:
    """Classify errors into actionable routing dispositions."""
    if error is None:
        return FailureDisposition(
            repairable=False,
            retryable=False,
            requires_clarification=False,
            infrastructure_failure=False,
            reason=TextToSQLFailureReason.INVALID_PLAN,
            message="No error provided",
        )

    raw_msg = str(error)
    msg_upper = raw_msg.upper()

    # 1. Infrastructure & Security Errors (STRICTLY NON-REPAIRABLE)
    if any(
        code in msg_upper
        for code in (
            "ORA-01031",  # Insufficient privileges
            "ORA-00028",  # Session killed
            "ORA-03113",  # End-of-file on communication channel
            "ORA-03114",  # Not connected to Oracle
            "ORA-12541",  # TNS: no listener
            "ORA-12560",  # TNS: protocol adapter error
            "CONNECTION ERROR",
            "CONNECTERROR",
            "TIMEOUT",
            "TIMED OUT",
            "CANCELLED",
            "POOL EXHAUSTION",
            "DEADLOCK",
        )
    ):
        return FailureDisposition(
            repairable=False,
            retryable=False,
            requires_clarification=False,
            infrastructure_failure=True,
            reason=TextToSQLFailureReason.INFRASTRUCTURE_FAILURE,
            message=f"Infrastructure failure: {raw_msg}",
        )

    # 2. Ambiguity & Safety Clarification Errors (NON-REPAIRABLE BY LLM GUESSING)
    if "MANY-TO-MANY" in msg_upper or "MANY_TO_MANY" in msg_upper:
        return FailureDisposition(
            repairable=False,
            retryable=False,
            requires_clarification=True,
            infrastructure_failure=False,
            reason=TextToSQLFailureReason.MANY_TO_MANY_JOIN,
            message="Many-to-many join detected; clarification required.",
        )

    if (
        "AMBIGUOUS SPREADSHEET COLUMN" in msg_upper
        or "AMBIGUOUS JOINED COLUMN" in msg_upper
        or "COLUMN_COLLISION" in msg_upper
    ):
        return FailureDisposition(
            repairable=False,
            retryable=False,
            requires_clarification=True,
            infrastructure_failure=False,
            reason=TextToSQLFailureReason.AMBIGUOUS_COLUMN,
            message="Ambiguous column matching multiple candidates.",
        )

    if (
        "AMBIGUOUS CROSS-SOURCE AGGREGATE" in msg_upper
        or "AMBIGUOUS_SOURCES" in msg_upper
    ):
        return FailureDisposition(
            repairable=False,
            retryable=False,
            requires_clarification=True,
            infrastructure_failure=False,
            reason=TextToSQLFailureReason.AMBIGUOUS_SOURCE,
            message="Ambiguous cross-source query matching multiple sources.",
        )

    # 3. Repairable Semantic & Validation Errors
    if "UNKNOWN SPREADSHEET COLUMN" in msg_upper:
        return FailureDisposition(
            repairable=True,
            retryable=False,
            requires_clarification=False,
            infrastructure_failure=False,
            reason=TextToSQLFailureReason.UNKNOWN_COLUMN,
            message=raw_msg,
        )

    if "REQUIRES A PREDOMINANTLY NUMERIC COLUMN" in msg_upper or "TYPE" in msg_upper:
        return FailureDisposition(
            repairable=True,
            retryable=False,
            requires_clarification=False,
            infrastructure_failure=False,
            reason=TextToSQLFailureReason.INVALID_TYPE_OPERATION,
            message=raw_msg,
        )

    if "AGGREGATE" in msg_upper or "GROUP_BY" in msg_upper or "HAVING" in msg_upper:
        return FailureDisposition(
            repairable=True,
            retryable=False,
            requires_clarification=False,
            infrastructure_failure=False,
            reason=TextToSQLFailureReason.INVALID_AGGREGATION,
            message=raw_msg,
        )

    # Default fallback for general validation/plan errors
    return FailureDisposition(
        repairable=True,
        retryable=False,
        requires_clarification=False,
        infrastructure_failure=False,
        reason=TextToSQLFailureReason.INVALID_PLAN,
        message=raw_msg,
    )

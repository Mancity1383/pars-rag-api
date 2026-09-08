"""Explainable, deterministic classification for extracted visual elements."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from src.utils.document_structure import is_figure_caption, normalize_marker_text
from src.utils.text_patterns import ALPHA_WORD_PATTERN

VisualType = Literal[
    "chart",
    "flowchart",
    "diagram",
    "formula",
    "screenshot",
    "scanned_text",
    "image",
    "unknown",
]


@dataclass(frozen=True, slots=True)
class VisualDecision:
    """A visual label together with calibrated rule confidence and evidence."""

    label: VisualType
    confidence: float
    reasons: tuple[str, ...]
    scores: tuple[tuple[VisualType, float], ...] = ()


_MIN_SPECIFIC_SCORE = 0.55
_AMBIGUITY_MARGIN = 0.12
_LABEL_PRIORITY: tuple[VisualType, ...] = (
    "screenshot",
    "flowchart",
    "formula",
    "chart",
    "diagram",
    "scanned_text",
)

_SCREENSHOT = re.compile(
    r"\b(?:screenshot|screen\s*capture|user\s+interface|dialog\s+box)\b"
    r"|تصویر\s*صفحه|نماگرفت|رابط\s+کاربری|پنجره(?:\s+نرم.?افزار)?"
)
_FLOWCHART = re.compile(
    r"\b(?:flow\s*chart|workflow\s+diagram|process\s+flow)\b"
    r"|فلوچارت|نمودار\s+(?:جریان|گردش\s*کار|فرایند|فرآیند)"
)
_PROCESS_TERMS = re.compile(
    r"\b(?:start|end|decision|process|input|output)\b"
    r"|شروع|پایان|تصمیم|مرحله|ورودی|خروجی"
)
_FORMULA = re.compile(r"\b(?:equation|formula)\b|معادله|فرمول")
_FORMULA_SYMBOLS = re.compile(r"(?:[=≈≠≤≥∑∫√]|\b[a-zA-Z]\s*[+\-*/^]\s*[a-zA-Z0-9])")
_CHART = re.compile(
    r"\b(?:chart|plot|histogram|scatter\s*plot|bar\s+graph|line\s+graph|"
    r"legend|[xy][ -]?axis)\b|نمودار|محور|راهنمای\s+نمودار"
)
_DIAGRAM = re.compile(
    r"\b(?:diagram|schematic|architecture\s+overview)\b"
    r"|دیاگرام|دیگرام|شماتیک|طرح\s+معماری"
)
_ARROW = re.compile(r"(?:→|⇒|⟶|➜|->|=>)")


def _add_signal(
    scores: dict[VisualType, float],
    reasons: dict[VisualType, list[str]],
    label: VisualType,
    weight: float,
    reason: str,
) -> None:
    """Accumulate independent evidence without allowing scores above one."""
    current = scores.get(label, 0.0)
    scores[label] = 1.0 - ((1.0 - current) * (1.0 - weight))
    reasons.setdefault(label, []).append(reason)


def _add_keyword_signals(
    combined: str,
    scores: dict[VisualType, float],
    reasons: dict[VisualType, list[str]],
) -> None:
    rules = (
        ("screenshot", _SCREENSHOT, 0.95, "screenshot_terms"),
        ("flowchart", _FLOWCHART, 0.94, "flowchart_terms"),
        ("formula", _FORMULA, 0.92, "formula_terms"),
        ("chart", _CHART, 0.82, "chart_terms"),
        ("diagram", _DIAGRAM, 0.80, "diagram_terms"),
    )
    for label, pattern, weight, reason in rules:
        if pattern.search(combined):
            _add_signal(scores, reasons, label, weight, reason)


def _add_visible_text_signals(
    visible_text: str,
    normalized_text: str,
    scores: dict[VisualType, float],
    reasons: dict[VisualType, list[str]],
) -> None:
    arrow_count = len(_ARROW.findall(visible_text))
    if arrow_count >= 2:
        _add_signal(scores, reasons, "flowchart", 0.72, "multiple_arrows")
    if arrow_count and _PROCESS_TERMS.search(normalized_text):
        _add_signal(scores, reasons, "flowchart", 0.48, "process_terms_with_arrow")

    formula_symbols = len(_FORMULA_SYMBOLS.findall(visible_text))
    if formula_symbols >= 2:
        _add_signal(scores, reasons, "formula", 0.62, "multiple_formula_symbols")

    stripped = visible_text.strip()
    if len(stripped) < 300:
        return

    words = ALPHA_WORD_PATTERN.findall(stripped)
    whitespace_count = sum(char.isspace() for char in stripped)
    alphanumeric_count = sum(char.isalnum() for char in stripped)
    alphanumeric_ratio = alphanumeric_count / max(len(stripped), 1)
    if len(words) >= 40:
        _add_signal(scores, reasons, "scanned_text", 0.82, "dense_ocr_text")
    elif whitespace_count == 0 and alphanumeric_ratio >= 0.70:
        # Some OCR engines collapse an entire scanned block into one token.
        _add_signal(scores, reasons, "scanned_text", 0.68, "collapsed_ocr_text")


def _select_decision(
    scores: dict[VisualType, float],
    reasons: dict[VisualType, list[str]],
    *,
    has_evidence: bool,
) -> VisualDecision:
    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], _LABEL_PRIORITY.index(item[0])),
    )
    score_snapshot = tuple((label, round(score, 3)) for label, score in ranked)
    if not ranked or ranked[0][1] < _MIN_SPECIFIC_SCORE:
        if has_evidence:
            return VisualDecision(
                "image", 0.35, ("insufficient_specific_evidence",), score_snapshot
            )
        return VisualDecision("unknown", 0.0, ("no_evidence",), score_snapshot)

    label, top_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top_score - runner_up
    confidence = top_score
    decision_reasons = list(reasons[label])
    if runner_up and margin < _AMBIGUITY_MARGIN:
        confidence = max(_MIN_SPECIFIC_SCORE, top_score - 0.15)
        decision_reasons.append("competing_visual_signals")

    return VisualDecision(
        label,
        round(min(confidence, 0.99), 3),
        tuple(decision_reasons),
        score_snapshot,
    )


def classify_visual_type(evidence: str, visible_text: str = "") -> VisualDecision:
    """Classify text-grounded visual evidence and explain the decision.

    This classifier intentionally does not claim to inspect image pixels.  Its
    confidence therefore describes rule evidence, not visual-model certainty.
    """
    evidence_norm = normalize_marker_text(evidence)
    text_norm = normalize_marker_text(visible_text)
    combined = " ".join(part for part in (evidence_norm, text_norm) if part)
    if not combined:
        return VisualDecision("unknown", 0.0, ("no_evidence",))

    scores: dict[VisualType, float] = {}
    reasons: dict[VisualType, list[str]] = {}
    _add_keyword_signals(combined, scores, reasons)
    _add_visible_text_signals(visible_text, text_norm, scores, reasons)

    if is_figure_caption(evidence):
        _add_signal(scores, reasons, "diagram", 0.58, "figure_caption")

    return _select_decision(scores, reasons, has_evidence=True)


def detect_visual_type(evidence: str, visible_text: str = "") -> VisualType:
    """Compatibility API returning only the selected visual label."""
    return classify_visual_type(evidence, visible_text).label

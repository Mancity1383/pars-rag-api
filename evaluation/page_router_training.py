"""Training utilities for the ParsIngest page-level parser router.

Input rows are document-grouped page observations.  Each row contains the
cheap feature dictionary produced by ``extract_page_features`` and measured
outcomes for candidate parsers.  Splits are always grouped by document ID;
randomly splitting pages from the same PDF would give an unrealistically easy
validation result.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.rag.ingestion.page_router import (
    ADAPTIVE_PARSER,
    ARTIFACT_SCHEMA_VERSION,
    DOCLING_PARSER,
    FEATURE_NAMES,
    PageRouter,
    feature_vector,
    page_utility,
)

DEFAULT_PARSERS = (ADAPTIVE_PARSER, DOCLING_PARSER)
DEFAULT_COSTS = {ADAPTIVE_PARSER: 1.0, DOCLING_PARSER: 6.0}


@dataclass(frozen=True)
class TrainingMatrix:
    rows: tuple[dict[str, Any], ...]
    x: np.ndarray
    groups: np.ndarray
    targets: dict[str, np.ndarray]
    baseline: np.ndarray


def _outcome_utility(outcome: Mapping[str, Any]) -> float:
    """Prefer human/reference utility; use the automatic proxy for bootstrapping."""
    for key in ("gold_utility", "utility"):
        value = outcome.get(key)
        if value is not None:
            return max(0.0, min(1.0, float(value)))
    return page_utility(
        float(outcome.get("text_quality", 0.0) or 0.0),
        float(outcome.get("structure_quality", 0.0) or 0.0),
    )


def build_training_matrix(
    rows: Iterable[Mapping[str, Any]],
    parsers: Sequence[str] = DEFAULT_PARSERS,
) -> TrainingMatrix:
    valid_rows: list[dict[str, Any]] = []
    vectors: list[list[float]] = []
    groups: list[str] = []
    targets = {parser: [] for parser in parsers}
    baseline: list[float] = []

    for raw in rows:
        row = dict(raw)
        document_id = str(row.get("document_id") or "").strip()
        features = row.get("features")
        outcomes = row.get("outcomes")
        if not document_id or not isinstance(features, Mapping):
            continue
        if not isinstance(outcomes, Mapping):
            continue
        if any(not isinstance(outcomes.get(parser), Mapping) for parser in parsers):
            continue
        valid_rows.append(row)
        vectors.append(feature_vector(features))
        groups.append(document_id)
        baseline.append(PageRouter.baseline_utility(features))
        for parser in parsers:
            targets[parser].append(_outcome_utility(outcomes[parser]))

    if len(valid_rows) < 12:
        raise ValueError(
            "At least 12 complete page rows are required to train the router"
        )
    if len(set(groups)) < 2:
        raise ValueError(
            "At least two documents are required for leakage-safe grouped validation"
        )
    return TrainingMatrix(
        rows=tuple(valid_rows),
        x=np.asarray(vectors, dtype=np.float64),
        groups=np.asarray(groups, dtype=object),
        targets={
            parser: np.asarray(values, dtype=np.float64)
            for parser, values in targets.items()
        },
        baseline=np.asarray(baseline, dtype=np.float64),
    )


def _estimator(family: str, random_state: int, sample_count: int):
    if family == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor

        return ExtraTreesRegressor(
            n_estimators=160,
            min_samples_leaf=2,
            max_features=0.85,
            n_jobs=-1,
            random_state=random_state,
        )
    if family == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=180,
            max_leaf_nodes=15,
            l2_regularization=0.05,
            random_state=random_state,
        )
    if family == "mlp":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 24),
                activation="relu",
                alpha=0.002,
                learning_rate_init=0.001,
                max_iter=450,
                early_stopping=sample_count >= 40,
                validation_fraction=0.15,
                random_state=random_state,
            ),
        )
    raise ValueError(f"Unsupported model family: {family}")


def _routing_metrics(
    matrix: TrainingMatrix,
    predicted: Mapping[str, np.ndarray],
    parsers: Sequence[str],
    parser_costs: Mapping[str, float],
    cost_weight: float,
) -> dict[str, float]:
    absolute_errors = []
    regret = []
    correct = 0
    for index in range(len(matrix.rows)):
        choices = ("primary", *parsers)
        true_utility = {"primary": float(matrix.baseline[index])}
        predicted_utility = {"primary": float(matrix.baseline[index])}
        costs = {"primary": 0.0}
        for parser in parsers:
            actual = float(matrix.targets[parser][index])
            estimate = float(np.clip(predicted[parser][index], 0.0, 1.0))
            true_utility[parser] = actual
            predicted_utility[parser] = estimate
            costs[parser] = float(parser_costs.get(parser, 1.0))
            absolute_errors.append(abs(actual - estimate))

        oracle = max(
            choices,
            key=lambda choice: true_utility[choice]
            - cost_weight * costs[choice],
        )
        selected = max(
            choices,
            key=lambda choice: predicted_utility[choice]
            - cost_weight * costs[choice],
        )
        oracle_score = true_utility[oracle] - cost_weight * costs[oracle]
        selected_score = true_utility[selected] - cost_weight * costs[selected]
        regret.append(max(0.0, oracle_score - selected_score))
        correct += int(selected == oracle)

    return {
        "mae": round(float(np.mean(absolute_errors)), 6),
        "routing_regret": round(float(np.mean(regret)), 6),
        "oracle_decision_accuracy": round(correct / len(matrix.rows), 6),
    }


def cross_validate_family(
    matrix: TrainingMatrix,
    family: str,
    *,
    parsers: Sequence[str],
    parser_costs: Mapping[str, float],
    cost_weight: float,
    random_state: int,
) -> dict[str, Any]:
    from sklearn.model_selection import GroupKFold

    split_count = min(5, len(set(matrix.groups.tolist())))
    splitter = GroupKFold(n_splits=split_count)
    predictions = {
        parser: np.full(len(matrix.rows), np.nan, dtype=np.float64)
        for parser in parsers
    }
    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(matrix.x, groups=matrix.groups),
        start=1,
    ):
        for parser in parsers:
            model = _estimator(
                family,
                random_state + fold,
                len(train_indices),
            )
            model.fit(matrix.x[train_indices], matrix.targets[parser][train_indices])
            predictions[parser][test_indices] = model.predict(matrix.x[test_indices])

    if any(np.isnan(values).any() for values in predictions.values()):
        raise RuntimeError("Grouped cross-validation did not predict every row")
    metrics = _routing_metrics(
        matrix,
        predictions,
        parsers,
        parser_costs,
        cost_weight,
    )
    return {
        "family": family,
        "folds": split_count,
        **metrics,
    }


def train_router(
    rows: Iterable[Mapping[str, Any]],
    *,
    parsers: Sequence[str] = DEFAULT_PARSERS,
    parser_costs: Mapping[str, float] | None = None,
    families: Sequence[str] = (
        "extra_trees",
        "hist_gradient_boosting",
        "mlp",
    ),
    cost_weight: float = 0.025,
    random_state: int = 41,
) -> dict[str, Any]:
    """Select a model family by grouped routing regret, then fit all rows."""
    parser_costs = {**DEFAULT_COSTS, **dict(parser_costs or {})}
    matrix = build_training_matrix(rows, parsers)
    family_metrics = [
        cross_validate_family(
            matrix,
            family,
            parsers=parsers,
            parser_costs=parser_costs,
            cost_weight=cost_weight,
            random_state=random_state,
        )
        for family in families
    ]
    best = min(
        family_metrics,
        key=lambda item: (
            item["routing_regret"],
            item["mae"],
            -item["oracle_decision_accuracy"],
        ),
    )
    models = {}
    for parser in parsers:
        model = _estimator(best["family"], random_state, len(matrix.rows))
        model.fit(matrix.x, matrix.targets[parser])
        models[parser] = model

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "model_family": best["family"],
        "models": models,
        "parsers": list(parsers),
        "parser_costs": {parser: float(parser_costs[parser]) for parser in parsers},
        "cost_weight": float(cost_weight),
        "training_rows": len(matrix.rows),
        "training_documents": len(set(matrix.groups.tolist())),
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "cross_validation": family_metrics,
        "selection_metric": "grouped mean routing regret; MAE tie-break",
        "target_note": (
            "gold_utility when supplied; otherwise a bootstrapping proxy of "
            "0.65*text_quality + 0.35*structure_quality"
        ),
    }


"""Formal uniqueness gate for deterministic plan candidates."""

from __future__ import annotations

import json
from collections.abc import Iterable

from z3 import Int, Or, Solver, sat

from src.rag.retrieval.text_to_sql.models import TextToSQLPlan


def _plan_fingerprint(plan: TextToSQLPlan) -> str:
    return json.dumps(plan.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)


def select_unique_plan(
    candidates: Iterable[TextToSQLPlan | None],
) -> TextToSQLPlan | None:
    """Accept a candidate iff the candidate set has exactly one semantic model."""
    unique = {_plan_fingerprint(plan): plan for plan in candidates if plan is not None}
    plans = [unique[key] for key in sorted(unique)]
    if not plans:
        return None

    choice = Int("deterministic_plan_choice")
    solver = Solver()
    solver.add(Or(*(choice == index for index in range(len(plans)))))
    if solver.check() != sat:
        return None
    model = solver.model()
    selected_index = model[choice].as_long()
    solver.add(choice != selected_index)
    if solver.check() == sat:
        return None
    return plans[selected_index]

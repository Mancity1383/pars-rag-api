"""Small dependency-free runtime metrics registry for API observability."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from threading import Lock
from time import time
from typing import Any


class MetricsRegistry:
    def __init__(self) -> None:
        self.started_at = time()
        self._lock = Lock()
        self._requests = Counter()
        self._durations: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=500)
        )
        self._active = 0
        self._rag = Counter()

    def request_started(self) -> None:
        with self._lock:
            self._active += 1

    def request_finished(
        self, method: str, route: str, status: int, duration: float
    ) -> None:
        key = f"{method} {route}"
        with self._lock:
            self._active = max(0, self._active - 1)
            self._requests[(key, str(status))] += 1
            self._durations[key].append(duration)

    def rag_finished(self, success: bool, duration: float, citations: int = 0) -> None:
        with self._lock:
            self._rag["runs"] += 1
            self._rag["success" if success else "failed"] += 1
            self._rag["citations"] += citations
            self._durations["rag_pipeline"].append(duration)

    def query_rewrite_finished(self, outcome: str, duration: float) -> None:
        """Record contextual-query rewrite outcomes without storing query text."""
        safe_outcome = (
            outcome if outcome in {"applied", "fallback", "disabled"} else "fallback"
        )
        with self._lock:
            self._rag["query_rewrite_runs"] += 1
            self._rag[f"query_rewrite_{safe_outcome}"] += 1
            self._durations["contextual_query_rewrite"].append(max(0.0, duration))

    @staticmethod
    def _summary(values: deque[float]) -> dict[str, float | int]:
        samples = sorted(values)
        if not samples:
            return {"count": 0, "avg_ms": 0, "p95_ms": 0, "max_ms": 0}
        p95_index = min(len(samples) - 1, int(len(samples) * 0.95))
        return {
            "count": len(samples),
            "avg_ms": round(sum(samples) * 1000 / len(samples), 2),
            "p95_ms": round(samples[p95_index] * 1000, 2),
            "max_ms": round(samples[-1] * 1000, 2),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            requests = [
                {"route": route, "status": status, "count": count}
                for (route, status), count in sorted(self._requests.items())
            ]
            return {
                "uptime_seconds": round(time() - self.started_at, 2),
                "active_requests": self._active,
                "requests": requests,
                "latency": {
                    key: self._summary(value) for key, value in self._durations.items()
                },
                "rag": dict(self._rag),
            }


metrics = MetricsRegistry()

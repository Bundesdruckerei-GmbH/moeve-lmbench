"""Truncation and output budget of the answers, for every task."""

import math
from typing import Any

from lmbench.metrics.abstract import Metric
from lmbench.metrics.aggregate import AggregationType, NanPolicy
from lmbench.models.data_models import LLMOutput
from lmbench.per_item import ItemStatus
from lmbench.task import Task


def is_truncated(output: Any) -> bool:
    """True if the answer stopped at its output budget."""
    return isinstance(output, LLMOutput) and output.truncated


class OutputBudget(Metric):
    """Share of truncated answers, and the output budget and tokens the answers used.

    `num_predict` and `completion_tokens` are left out for answers that don't record them (e.g. from cache_v2).
    """

    name = "output_budget"
    tasks = list(Task)
    aggregations = [AggregationType.MEAN, AggregationType.MEDIAN]
    nan_policy = NanPolicy.OMIT

    def __init__(self) -> None:
        """Initialize the metric."""
        self._statuses: dict[str, list[str | None]] = {}

    def description(self) -> str:
        """Returns a human-readable description of the metric."""
        return (
            "Share of answers cut off at the output budget (truncated), plus the output budget and generated tokens "
            "per answer."
        )

    def evaluate(self, model_output: list[str], labels: list[str]) -> dict[str, Any]:  # noqa: ARG002
        """Read truncation, budget and token count from the answers."""
        outputs = [o if isinstance(o, LLMOutput) else None for o in model_output]
        scores: dict[str, Any] = {
            "truncated": [float(is_truncated(o)) for o in model_output],
            "finish_reason": [(o.finish_reason or "") if o is not None else "" for o in outputs],
        }
        self._statuses = {"truncated": [ItemStatus.OK.value] * len(outputs)}
        for key in ("num_predict", "completion_tokens"):
            values = [getattr(o, key) if o is not None else None for o in outputs]
            if all(v is None for v in values):
                continue
            scores[key] = [math.nan if v is None else float(v) for v in values]
            self._statuses[key] = [None if v is None else ItemStatus.OK.value for v in values]
        return scores

    def item_statuses(self) -> dict[str, list[str | None]] | None:
        """Rows without a recorded budget or token count are left out, not counted as failures."""
        return self._statuses

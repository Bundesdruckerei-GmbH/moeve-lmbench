from unittest.mock import MagicMock

import pytest

from lmbench.evaluation import EvaluationRunner
from lmbench.models.abstract import CONFIG, LLM
from lmbench.models.data_models import LLMMessage, LLMOutput, LLMRole
from lmbench.models.exceptions import ContextSizeException


class BudgetLLM(LLM):
    """Fake LLM: input token count is fixed, the answer is truncated unless the budget reaches `needed`."""

    @staticmethod
    def name() -> str:
        return "budget"

    def __init__(self, model: str, input_tokens: int = 100, needed: int = 300, **kwargs):
        super().__init__(model=model, **kwargs)
        self.tokenizer = MagicMock()
        self.tokenizer.num_tokens = MagicMock(return_value=input_tokens)
        self.needed = needed
        self.budgets: list[int] = []

    def _invoke(self, messages: list[LLMMessage], num_predict: int) -> LLMOutput:  # noqa: ARG002
        self.budgets.append(num_predict)
        truncated = num_predict < self.needed
        return LLMOutput(
            "" if truncated else "answer",
            finish_reason="length" if truncated else "stop",
            truncated=truncated,
            completion_tokens=num_predict if truncated else self.needed,
        )


@pytest.fixture(autouse=True)
def tmp_cache_folder(tmp_path, monkeypatch):
    monkeypatch.setattr("lmbench.models.abstract.CACHE_FOLDER", tmp_path)
    monkeypatch.setattr(
        "lmbench.models.abstract.CONFIG",
        CONFIG.__class__(
            **{**CONFIG.model_dump(), "cache_file": "cache_v3.sqlite", "fallback_cache_file": "cache_v2.sqlite"}
        ),
    )
    return tmp_path


def _dataset(n_items: int = 1) -> MagicMock:
    dataset = MagicMock()
    dataset.num_shrinkable = 1
    dataset.llm_input_at_index = MagicMock(
        side_effect=lambda idx, shrink_factor=None: [LLMMessage(role=LLMRole.USER, content=f"item {idx}")]  # noqa: ARG005
    )
    dataset.generation_indices = MagicMock(return_value=None)
    dataset.__len__.return_value = n_items
    return dataset


def _step(llm: LLM, dataset: MagicMock) -> list:
    return EvaluationRunner(llm=llm, dataset=dataset)._compute_generations(
        list(range(len(dataset))), num_threads=1, use_cache=True
    )


def test_default_budget_is_num_predict_without_counting_tokens():
    llm = BudgetLLM("m", ctx_size=1000, num_predict=200)
    assert llm.base_num_predict == 200
    assert llm.output_budget([]) == 200
    llm.tokenizer.num_tokens.assert_not_called()


def test_budget_above_base_is_capped_by_free_context():
    llm = BudgetLLM("m", input_tokens=700, ctx_size=1000, num_predict=800, base_num_predict=200)
    assert llm.output_budget([]) == 300
    llm.tokenizer.num_tokens.return_value = 100
    assert llm.output_budget([]) == 800


def test_budget_never_drops_below_base():
    llm = BudgetLLM("m", input_tokens=950, ctx_size=1000, num_predict=800, base_num_predict=200)
    assert llm.output_budget([]) == 200


def test_inputs_are_shrunk_against_the_base():
    llm = BudgetLLM("m", input_tokens=400, ctx_size=1000, num_predict=800, base_num_predict=200)
    assert llm.check_tokens([]) == 0.5


def test_base_above_num_predict_is_rejected():
    with pytest.raises(ValueError):
        BudgetLLM("m", num_predict=100, base_num_predict=200)


def test_escalation_regenerates_only_truncated_items_with_identical_inputs():
    dataset = _dataset(2)
    first = BudgetLLM("m", ctx_size=10000, num_predict=200, needed=300)
    result = _step(first, dataset)
    assert [r.truncated for r in result] == [True, True]
    assert first.budgets == [200, 200]
    inputs_first = [c.args for c in dataset.llm_input_at_index.call_args_list]

    dataset.llm_input_at_index.reset_mock()
    second = BudgetLLM("m", ctx_size=10000, num_predict=400, base_num_predict=200, needed=300)
    result = _step(second, dataset)
    assert result == ["answer", "answer"]
    assert second.budgets == [400, 400]
    assert [c.args for c in dataset.llm_input_at_index.call_args_list] == inputs_first

    third = BudgetLLM("m", ctx_size=10000, num_predict=800, base_num_predict=200, needed=300)
    assert _step(third, dataset) == ["answer", "answer"]
    assert third.budgets == []


def test_rerun_regenerates_an_item_only_while_its_free_context_allows_a_larger_budget():
    dataset = _dataset(1)
    first = BudgetLLM("m", input_tokens=750, ctx_size=1000, num_predict=200, needed=500)
    assert _step(first, dataset)[0].truncated

    second = BudgetLLM("m", input_tokens=750, ctx_size=1000, num_predict=400, base_num_predict=200, needed=500)
    [out] = _step(second, dataset)
    assert second.budgets == [250]
    assert out.truncated

    third = BudgetLLM("m", input_tokens=750, ctx_size=1000, num_predict=800, base_num_predict=200, needed=500)
    [out] = _step(third, dataset)
    assert third.budgets == []
    assert out.truncated


def test_context_error_above_base_stops_the_run():
    dataset = _dataset(1)
    llm = BudgetLLM("m", ctx_size=10000, num_predict=800, base_num_predict=200, needed=100)

    def reject(messages, num_predict):  # noqa: ARG001
        raise ContextSizeException(shrink_factor=0.9, message="max_tokens 800 > 200")

    llm._invoke = reject
    with pytest.raises(RuntimeError, match="rejected output budget 800"):
        _step(llm, dataset)
    assert all("shrink_factor" not in c.kwargs for c in dataset.llm_input_at_index.call_args_list)


def test_context_error_at_base_keeps_shrinking_the_input():
    dataset = _dataset(1)
    llm = BudgetLLM("m", ctx_size=10000, num_predict=200, needed=100)
    original = llm._invoke
    calls = {"n": 0}

    def reject_first(messages, num_predict):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ContextSizeException(shrink_factor=0.5, message="too long")
        return original(messages, num_predict)

    llm._invoke = reject_first
    assert _step(llm, dataset) == ["answer"]
    assert [c.kwargs.get("shrink_factor") for c in dataset.llm_input_at_index.call_args_list][-1] == [0.49]


def test_base_num_predict_is_a_model_arg():
    llm = BudgetLLM.from_arg_string("m", "num_predict=16384,base_num_predict=8192")
    assert llm.num_predict == 16384
    assert llm.base_num_predict == 8192

import threading

import pytest

from lmbench.models.abstract import CONFIG, LLM
from lmbench.models.data_models import LLMMessage, LLMOutput, LLMRole


class DummyLLM(LLM):
    """A fake LLM that just counts how often `_invoke` is called."""

    @staticmethod
    def name() -> str:
        return "dummy"

    def __init__(self, model: str, **kwargs):
        # ensure we use a temp cache file
        super().__init__(model=model, **kwargs)
        self.calls = 0

    def _invoke(self, messages: list[LLMMessage], num_predict: int) -> LLMOutput:  # noqa: ARG002
        self.calls += 1
        # return an LLMOutput with both reasoning and original
        return LLMOutput(
            "generated-text",
            reasoning_output="thinking…",
            original_output="<think>thinking…</think>generated-text",
        )


@pytest.fixture(autouse=True)
def tmp_cache_folder(tmp_path, monkeypatch):
    """Force all DummyLLM instances to use a fresh sqlite file in tmp_path."""
    monkeypatch.setattr("lmbench.models.abstract.CACHE_FOLDER", tmp_path)
    # also override the file name if needed
    monkeypatch.setattr(
        "lmbench.models.abstract.CONFIG",
        CONFIG.__class__(
            **{**CONFIG.model_dump(), "cache_file": "cache_v3.sqlite", "fallback_cache_file": "cache_v2.sqlite"}
        ),
    )
    return tmp_path


def make_message() -> list[LLMMessage]:
    return [LLMMessage(role=LLMRole.USER, content="hello")]


def test_cached_invoke_caches_llmoutput():
    llm = DummyLLM("any")
    msgs = make_message()

    # first call: should invoke once and return an LLMOutput
    out1 = llm.cached_invoke(msgs)
    assert isinstance(out1, LLMOutput)
    assert out1.original_output == "<think>thinking…</think>generated-text"
    assert out1.reasoning_output == "thinking…"
    assert out1 == "generated-text"
    assert llm.calls == 1

    # second call: should hit cache, same type, no extra invoke
    out2 = llm.cached_invoke(msgs)
    assert isinstance(out2, LLMOutput)
    assert out2.original_output == out1.original_output
    assert out2.reasoning_output == out1.reasoning_output
    assert out2 == "generated-text"
    assert llm.calls == 1  # still one invoke_

    # ensure persistence across new instance
    _lock2 = threading.Lock()
    llm2 = DummyLLM("any")
    # the hash is the same, so it will pick up the prior entry
    out3 = llm2.cached_invoke(msgs)
    assert isinstance(out3, LLMOutput)
    assert out3.original_output == out1.original_output
    assert out3.reasoning_output == out1.reasoning_output
    assert out3 == "generated-text"
    assert llm2.calls == 0  # because from cache


class DummyStrLLM(LLM):
    """Fake LLM that returns plain text: no reasoning, no finish reason."""

    @staticmethod
    def name() -> str:
        return "dummy_str"

    def __init__(self, model: str, **kwargs):
        super().__init__(model=model, **kwargs)
        self.calls = 0

    def _invoke(self, messages: list[LLMMessage], num_predict: int) -> LLMOutput:  # noqa: ARG002
        self.calls += 1
        return LLMOutput("plain-text")


def test_cached_invoke_caches_str_return():
    llm = DummyStrLLM("any")
    msgs = make_message()

    # first call
    out1 = llm.cached_invoke(msgs)
    assert isinstance(out1, str)
    assert out1 == "plain-text"
    assert llm.calls == 1

    # second call should still return str and not invoke again
    out2 = llm.cached_invoke(msgs)
    assert isinstance(out2, str)
    assert out2 == "plain-text"
    assert llm.calls == 1

    # new instance hits the same cache, so no new invoke
    llm2 = DummyStrLLM("any")
    out3 = llm2.cached_invoke(msgs)
    assert isinstance(out3, str)
    assert out3 == "plain-text"
    assert llm2.calls == 0


class DummyThinkTagLLM(LLM):
    """Fake LLM that returns <think>-tagged text with generation info, parsed by a reasoning parser."""

    @staticmethod
    def name() -> str:
        return "dummy_think"

    def _invoke(self, messages: list[LLMMessage], num_predict: int) -> LLMOutput:  # noqa: ARG002
        return LLMOutput(
            "<think>r</think>answer",
            finish_reason="length",
            truncated=True,
            num_predict=num_predict,
            completion_tokens=9,
        )


def test_reasoning_parser_keeps_generation_info():
    llm = DummyThinkTagLLM("any", reasoning_parser="deepseek_r1")
    out = llm.invoke(make_message(), num_predict=42)
    assert out == "answer"
    assert out.reasoning_output == "r"
    assert out.truncated
    assert out.finish_reason == "length"
    assert out.num_predict == 42
    assert out.completion_tokens == 9


def test_output_without_generation_info_gets_budget():
    llm = DummyStrLLM("any", num_predict=77)
    out = llm.invoke(make_message())
    assert isinstance(out, LLMOutput)
    assert out.num_predict == 77
    assert not out.truncated
    assert llm.finish_reasons == {"unknown": 1}


class DummyBudgetLLM(LLM):
    """Fake LLM that truncates unless the budget is at least `enough`."""

    enough = 200

    @staticmethod
    def name() -> str:
        return "dummy_budget"

    def __init__(self, model: str, **kwargs):
        super().__init__(model=model, **kwargs)
        self.budgets: list[int] = []

    def _invoke(self, messages: list[LLMMessage], num_predict: int) -> LLMOutput:  # noqa: ARG002
        self.budgets.append(num_predict)
        truncated = num_predict < self.enough
        return LLMOutput(
            "" if truncated else "answer",
            finish_reason="length" if truncated else "stop",
            truncated=truncated,
            num_predict=num_predict,
            completion_tokens=num_predict if truncated else 50,
        )


def test_truncated_entry_is_regenerated_at_a_larger_budget_only():
    llm = DummyBudgetLLM("any", num_predict=100)
    first = llm.cached_invoke(make_message())
    assert first.truncated
    assert llm.budgets == [100]

    again = llm.cached_invoke(make_message())
    assert again.truncated
    assert llm.budgets == [100]

    second = llm.cached_invoke(make_message(), num_predict=400)
    assert second == "answer"
    assert not second.truncated
    assert llm.budgets == [100, 400]

    hit = llm.cached_invoke(make_message(), num_predict=800)
    assert hit == "answer"
    assert hit.num_predict == 400
    assert llm.budgets == [100, 400]


def test_legacy_string_entry_is_a_cache_hit():
    llm = DummyBudgetLLM("any", num_predict=100)
    llm.cache.set(llm.cache_key(make_message()), "<think>r</think>old")
    out = llm.cached_invoke(make_message(), num_predict=400)
    assert out == "old"
    assert out.reasoning_output == "r"
    assert not out.truncated
    assert llm.budgets == []


def test_v2_entries_escalate_only_if_empty_and_v2_stays_untouched(tmp_cache_folder):
    from sqlitedict import SqliteDict

    msgs_empty = [LLMMessage(role=LLMRole.USER, content="empty")]
    msgs_answered = [LLMMessage(role=LLMRole.USER, content="answered")]
    v2 = tmp_cache_folder / "cache_v2.sqlite"
    with SqliteDict(str(v2), autocommit=True) as db:
        db[LLM.cache_key(msgs_empty)] = "<think>ran out</think>"
        db[LLM.cache_key(msgs_answered)] = "old answer"
    before = v2.read_bytes()

    same_budget = DummyBudgetLLM("any", num_predict=100)
    assert same_budget.cached_invoke(msgs_empty) == ""
    assert same_budget.cached_invoke(msgs_answered) == "old answer"
    assert same_budget.budgets == []

    escalating = DummyBudgetLLM("any", num_predict=400, base_num_predict=100)
    assert escalating.cached_invoke(msgs_empty, num_predict=400) == "answer"
    assert escalating.cached_invoke(msgs_answered, num_predict=400) == "old answer"
    assert escalating.budgets == [400]

    later = DummyBudgetLLM("any", num_predict=800, base_num_predict=100)
    assert later.cached_invoke(msgs_empty, num_predict=800) == "answer"
    assert later.budgets == []
    assert v2.read_bytes() == before

from lmbench.models.cache_entry import CacheEntry
from lmbench.models.data_models import LLMOutput


def test_legacy_string_is_a_finished_entry_without_budget():
    entry = CacheEntry.from_stored("<think>r</think>answer", 8192)
    assert entry.output == "<think>r</think>answer"
    assert not entry.truncated
    assert entry.num_predict is None
    assert not entry.needs_regeneration(32768)

    output = entry.to_llm_output()
    assert output == "answer"
    assert output.reasoning_output == "r"


def test_round_trip_keeps_generation_info():
    output = LLMOutput(
        "",
        reasoning_output="r",
        original_output="<think>r</think>",
        finish_reason="length",
        truncated=True,
        num_predict=8192,
        completion_tokens=8192,
    )
    entry = CacheEntry.from_stored(CacheEntry.from_output(output).to_stored(), 8192)
    assert entry == CacheEntry(
        output="<think>r</think>",
        finish_reason="length",
        truncated=True,
        num_predict=8192,
        completion_tokens=8192,
    )
    restored = entry.to_llm_output()
    assert restored == ""
    assert restored.reasoning_output == "r"
    assert restored.truncated
    assert restored.num_predict == 8192


def test_needs_regeneration_only_if_truncated_at_a_smaller_budget():
    truncated = CacheEntry(output="", truncated=True, num_predict=8192)
    assert truncated.needs_regeneration(16384)
    assert not truncated.needs_regeneration(8192)
    assert not CacheEntry(output="x", num_predict=8192).needs_regeneration(16384)


def test_empty_legacy_answer_is_truncated_at_the_base():
    for raw in ["", "<think>ran out while reasoning</think>", "  "]:
        entry = CacheEntry.from_stored(raw, 8192)
        assert entry.truncated
        assert entry.num_predict == 8192
        assert entry.needs_regeneration(16384)
        assert not entry.needs_regeneration(8192)

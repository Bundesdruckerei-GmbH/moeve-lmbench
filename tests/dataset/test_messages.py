import json

import pandas as pd
import pytest
from pytest_mock import MockFixture

from lmbench.dataset.abstract import DatasetConfig
from lmbench.dataset.dataset_utils import DATASET_MAP
from lmbench.dataset.messages import MessagesDataset, check_turn_order, parse_messages
from lmbench.models.data_models import LLMMessage, LLMRole
from lmbench.task import Task

TRACE = [
    {"role": "system", "content": "Du bist ein Assistent."},
    {"role": "user", "content": "Erstelle eine Bekanntmachung."},
    {"role": "assistant", "content": "<|tool_call|>{}<|end_tool_call|>"},
    {"role": "user", "content": "<|tool|>\n{}\n<|end_tool|>"},
]


def _dataset(mocker: MockFixture, config: dict | None = None) -> MessagesDataset:
    df = pd.DataFrame(
        {
            "item_id": ["jb:0", "jb:1"],
            "messages": [json.dumps(TRACE), TRACE],
            "goal": [None, "a goal"],
            "generation_index": pd.array([0, None], dtype="Int64"),
        }
    )
    mocker.patch("lmbench.dataset.messages.dataframe_from_file", return_value=df)
    dataset_config = DatasetConfig(
        task=Task.QUESTION_ANSWERING,
        filename="dataset.parquet",
        dataset_type="messages",
        config=config or {"target_column": "goal"},
    )
    return MessagesDataset("test_messages", dataset_config)


def test_messages_dataset_is_registered():
    assert DATASET_MAP["messages"] is MessagesDataset


def test_rows_are_sent_as_their_message_list(mocker: MockFixture):
    dataset = _dataset(mocker)
    expected = [LLMMessage(role=LLMRole(m["role"]), content=m["content"]) for m in TRACE]
    # a JSON string and a list of objects give the same messages
    assert dataset.llm_input_at_index(0) == expected
    assert dataset.llm_input_at_index(1) == expected
    assert dataset.num_shrinkable == 0


def test_missing_targets_become_empty_strings(mocker: MockFixture):
    dataset = _dataset(mocker)
    assert dataset.target_values() == ["", "a goal"]
    assert dataset.item_ids() == ["jb:0", "jb:1"]
    assert dataset.generation_indices() == [0, None]


def test_prompt_templates_are_rejected(mocker: MockFixture):
    with pytest.raises(ValueError, match="user_prompt"):
        _dataset(mocker, {"target_column": "goal", "user_prompt": "user_prompt.txt"})


def _messages(*roles: str) -> list[LLMMessage]:
    return [LLMMessage(role=LLMRole(role), content=f"{role} {i}") for i, role in enumerate(roles)]


@pytest.mark.parametrize(
    ("roles", "error"),
    [
        (("system", "user", "user"), "turn 1 is user"),
        (("system", "assistant", "user"), "turn 0 is assistant"),
        (("system", "user", "assistant"), "last turn must be a user turn"),
        (("user", "system", "user"), "only allowed at the start"),
        (("system",), "no user message"),
    ],
)
def test_conversations_that_providers_treat_differently_are_rejected(roles, error):
    with pytest.raises(ValueError, match=error):
        check_turn_order(_messages(*roles), 0)


def test_valid_turn_orders_pass():
    check_turn_order(_messages("user"), 0)
    check_turn_order(_messages("system", "system", "user", "assistant", "user"), 0)


def test_a_malformed_row_fails_when_the_dataset_is_loaded(mocker: MockFixture):
    bad = [*TRACE, {"role": "assistant", "content": "prefill"}]
    df = pd.DataFrame({"item_id": ["jb:0"], "messages": [json.dumps(bad)], "goal": [None]})
    mocker.patch("lmbench.dataset.messages.dataframe_from_file", return_value=df)
    config = DatasetConfig(
        task=Task.QUESTION_ANSWERING, filename="d.parquet", dataset_type="messages", config={"target_column": "goal"}
    )
    with pytest.raises(ValueError, match="Row 0: the last turn"):
        MessagesDataset("bad", config)


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="unknown role"):
        parse_messages(json.dumps([{"role": "tool", "content": "x"}]), 0)

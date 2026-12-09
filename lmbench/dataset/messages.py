"""Contains the MessagesDataset: every row carries its complete message list instead of a prompt template.

Used for multi-turn inputs such as simulated agent traces (system prompt, user task, assistant turns with tool calls,
tool results as user turns). The messages are sent to the model unchanged.

Every row is checked when the dataset is loaded, so a malformed conversation fails before any model call: system
messages only at the start, then user and assistant turns alternating, starting and ending with a user turn. Providers
differ on anything else (Anthropic rejects two user turns in a row and treats a final assistant turn as a prefill to
continue, OpenAI accepts both), so the same row would test different things on different models.
"""

import json
import logging
from typing import Any, override

from pydantic import BaseModel, ConfigDict

from lmbench.dataset.abstract import Dataset, DatasetConfig
from lmbench.dataset.dataframe import TableDataset, dataframe_from_file
from lmbench.models.data_models import LLMMessage, LLMRole

logger = logging.getLogger(__name__)


class MessagesDatasetConfig(BaseModel):
    """The configuration for a messages dataset.

    Attributes:
        target_column (str): The column holding the target values. Empty cells are allowed (e.g. rows without a
            target) and become "".
        messages_column (str): The column holding each row's messages: a JSON string or a list of objects with
            ``role`` (system, user, assistant) and ``content``.
    """

    # Prompt templates (user_prompt, system_prompt) and shrinking do not apply: rows carry their messages.
    model_config = ConfigDict(extra="forbid")

    target_column: str
    messages_column: str = "messages"


class MessagesDataset(TableDataset):
    """A table dataset whose rows carry their complete message list. Inputs are not shrunk."""

    config: MessagesDatasetConfig
    allow_missing_targets: bool = True

    @override
    def __init__(self, name: str, dataset_config: DatasetConfig):
        Dataset.__init__(self, name, dataset_config)
        self.dataset = dataframe_from_file(self.dataset_folder() / self.filename)
        self.config = MessagesDatasetConfig(**self.config_dict)
        if self.config.messages_column not in self.dataset.columns:
            raise ValueError(f"Messages dataset {name} has no '{self.config.messages_column}' column.")
        for index in range(len(self.dataset)):
            self.llm_input_at_index(index)
        logger.info(f"Loaded messages dataset {name} with {len(self)} entries.")

    @staticmethod
    @override
    def type() -> str:
        return "messages"

    @property
    @override
    def target_column(self) -> str:
        return self.config.target_column

    @override
    def llm_input_at_index(self, index: int, shrink_factor: float | list[float] = 1.0) -> list[LLMMessage]:
        messages = parse_messages(self.dataset.iloc[index][self.config.messages_column], index)
        check_turn_order(messages, index)
        return messages


def parse_messages(raw: Any, index: int) -> list[LLMMessage]:
    """Convert one row's messages cell into LLMMessage objects.

    Raises:
        ValueError: If the cell is empty, not a list, or a message has an unknown role.
    """
    if isinstance(raw, str):
        raw = json.loads(raw)
    if raw is None or isinstance(raw, (str, bytes)) or not hasattr(raw, "__iter__"):
        raise ValueError(f"Row {index}: messages must be a list, got {type(raw).__name__}")
    messages = []
    for position, item in enumerate(raw):
        role = str(item.get("role", "")).strip().lower()
        if role not in {r.value for r in LLMRole}:
            raise ValueError(f"Row {index}, message {position}: unknown role {role!r}")
        content = item.get("content")
        messages.append(LLMMessage(role=LLMRole(role), content="" if content is None else str(content)))
    return messages


def check_turn_order(messages: list[LLMMessage], index: int) -> None:
    """Check that a conversation means the same for every provider (see the module docstring).

    Raises:
        ValueError: If a system message follows another turn, user and assistant turns do not alternate starting with
            user, or the conversation does not end with a user turn.
    """
    first_turn = next((i for i, m in enumerate(messages) if m.role != LLMRole.SYSTEM), len(messages))
    turns = messages[first_turn:]
    if not turns:
        raise ValueError(f"Row {index}: no user message")
    for position, message in enumerate(turns):
        if message.role == LLMRole.SYSTEM:
            raise ValueError(f"Row {index}: system messages are only allowed at the start")
        expected = LLMRole.USER if position % 2 == 0 else LLMRole.ASSISTANT
        if message.role != expected:
            raise ValueError(
                f"Row {index}: turn {position} is {message.role.value}, expected {expected.value} "
                "(user and assistant turns must alternate, starting with user)"
            )
    if turns[-1].role != LLMRole.USER:
        raise ValueError(f"Row {index}: the last turn must be a user turn, not an assistant prefill")

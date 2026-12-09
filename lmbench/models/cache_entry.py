"""Cache entries that know the output budget they were generated with and whether they were truncated."""

from dataclasses import asdict, dataclass
from typing import Any

from lmbench.models.data_models import LLMOutput


@dataclass(frozen=True)
class CacheEntry:
    """One cached model answer.

    Legacy entries (cache_v2) are plain strings. An empty answer counts as truncated at the caller's
    `base_num_predict`, so a larger `num_predict` regenerates it; any other answer is finished and has no budget.

    Attributes:
        output (str): The raw model output incl. reasoning (`LLMOutput.original_output`).
        finish_reason (str | None): Why generation stopped, as reported by the provider.
        truncated (bool): True if generation stopped at the output budget.
        num_predict (int | None): The output budget the answer was generated with.
        completion_tokens (int | None): Generated tokens of this answer.
    """

    output: str
    finish_reason: str | None = None
    truncated: bool = False
    num_predict: int | None = None
    completion_tokens: int | None = None

    @classmethod
    def from_stored(cls, value: Any, base_num_predict: int) -> "CacheEntry":
        """Read a stored cache value, either a legacy string or a dict written by `to_stored`."""
        if isinstance(value, str):
            if str(LLMOutput.from_string(value)).strip():
                return cls(output=value)
            return cls(output=value, truncated=True, num_predict=base_num_predict)
        return cls(**value)

    @classmethod
    def from_output(cls, output: LLMOutput) -> "CacheEntry":
        """Build an entry from a fresh model answer."""
        return cls(
            output=output.original_output,
            finish_reason=output.finish_reason,
            truncated=output.truncated,
            num_predict=output.num_predict,
            completion_tokens=output.completion_tokens,
        )

    def to_stored(self) -> dict[str, Any]:
        """The value written to the cache."""
        return asdict(self)

    def needs_regeneration(self, num_predict: int) -> bool:
        """True if the answer was truncated at a smaller budget than `num_predict`."""
        return self.truncated and self.num_predict is not None and self.num_predict < num_predict

    def to_llm_output(self) -> LLMOutput:
        """Parse the cached output and attach the generation info."""
        parsed = LLMOutput.from_string(self.output)
        output = parsed if isinstance(parsed, LLMOutput) else LLMOutput(parsed)
        output.finish_reason = self.finish_reason
        output.truncated = self.truncated
        output.num_predict = self.num_predict
        output.completion_tokens = self.completion_tokens
        return output

"""Contains an abstract LLM class that can be used as a base class for LLMs."""

import hashlib
import logging
import threading
from abc import ABC
from collections import Counter
from typing import TYPE_CHECKING, Any

from ecologits.utils.range_value import RangeValue
from tenacity import before_sleep_log, retry, retry_if_not_exception_type, stop_after_attempt, wait_random_exponential

from lmbench import utils
from lmbench.config.config import CACHE_FOLDER, CONFIG
from lmbench.models.cache_entry import CacheEntry
from lmbench.models.cache_manager import CacheManager
from lmbench.models.data_models import LLMMessage, LLMOutput
from lmbench.models.exceptions import ContentFilterException, ContextSizeException
from lmbench.reasoning_parser import REASONING_PARSER_MAP, ReasoningParser
from lmbench.tokenizer import TOKENIZER_MAP

if TYPE_CHECKING:
    from lmbench.tokenizer.abstract import Tokenizer

logger = logging.getLogger(__name__)


def convert_to_param_range(parameter: int | float | str) -> int | float | RangeValue:
    """Helper function to convert a model parameter into the correct format for active or total parameters.

    As for some models the exact number of parameters is not known, the sustainability evaluation has to work with
    approximations in the form of parameter ranges. If the total and active parameter count is known (e.g., 7b), then
    it can be set as an integer or float (e.g., 7.0). If it is a range, the model parameter can be given as a string
    `[min]-[max]` (e.g., 5-20). This function parses the range given in this format and transforms it into a RangeValue
    that can be read by ecologits (the library used for the sustainability evaluation).

    Args:
        parameter (int | float | str): Number of parameters in billions as an int or a float, or a range of parameters
            in billions (e.g., 5-20).

    Returns:
        int | float | RangeValue: Correct format for the use in the sustainability evaluation
    """
    if isinstance(parameter, str):
        range_split = parameter.split("-")
        assert len(range_split) == 2, "Parameter range value has to be of format [min]-[max]."
        return RangeValue(min=float(range_split[0]), max=float(range_split[1]))
    return parameter


class LLM(ABC):
    """An abstract LLM that does not implement any tasks.

    This class can be used as a base class for LLMs.
    """

    arg_string: str | None = None
    model: str
    tokenizer: "Tokenizer"
    ctx_size: int = 4096  # Default context size if nothing is set
    num_predict: int = 2048  # Default number of max tokens to generate
    base_num_predict: int  # Output budget inputs are shrunk against; defaults to num_predict
    cache: CacheManager
    reasoning_parser: ReasoningParser | None = None
    total_parameters: float | int | RangeValue = 0  # In billion
    active_parameters: float | int | RangeValue = 0  # In billion
    temperature: float | None = None
    cache_hit_counter: int = 0
    finish_reasons: Counter[str]

    @staticmethod
    def name() -> str:
        """Returns the name of the LLM provider."""
        raise NotImplementedError()

    def __init__(self, model: str, **kwargs: Any):
        """Initialize abstract LLM with a model name and any named arguments and store them in the instance.

        Args:
            model (str): The name of the model that should be used.
            kwargs (dict[str, Any]): Additional keyword arguments to pass to the model.
        """
        self.model = model

        if "arg_string" in kwargs:
            self.arg_string = kwargs.pop("arg_string")

        if "ctx_size" in kwargs:
            self.ctx_size = kwargs.pop("ctx_size")

        if "num_predict" in kwargs:
            self.num_predict = kwargs.pop("num_predict")

        self.base_num_predict = self.num_predict
        if "base_num_predict" in kwargs:
            self.base_num_predict = kwargs.pop("base_num_predict")
        if self.base_num_predict > self.num_predict:
            raise ValueError(
                f"base_num_predict ({self.base_num_predict}) must not exceed num_predict ({self.num_predict})"
            )

        if "total_parameters" in kwargs:
            self.total_parameters = convert_to_param_range(kwargs.pop("total_parameters"))

        if "active_parameters" in kwargs:
            self.active_parameters = convert_to_param_range(kwargs.pop("active_parameters"))
        else:
            self.active_parameters = self.total_parameters

        if "temperature" in kwargs:
            self.temperature = kwargs.pop("temperature")

        self._kwargs: dict[str, Any] = kwargs

        if "tokenizer" in kwargs:
            tokenizer_name = kwargs.pop("tokenizer")
        else:
            tokenizer_name = "simple"

        tkn_cls = TOKENIZER_MAP[tokenizer_name]
        self.tokenizer = tkn_cls(self)

        if "reasoning_parser" in kwargs:
            reasoning_parser_name = kwargs.pop("reasoning_parser")
            self.reasoning_parser = REASONING_PARSER_MAP[reasoning_parser_name]()

        self.lock = threading.Lock()
        self.finish_reasons = Counter()
        fallback = CACHE_FOLDER / CONFIG.fallback_cache_file if CONFIG.fallback_cache_file else None
        self.cache = CacheManager(CACHE_FOLDER / CONFIG.cache_file, self.lock, self.model, fallback_path=fallback)

    @classmethod
    def from_arg_string(
        cls,
        model: str,
        arg_string: str,
        **extra_kwargs: bool | str | int | float,
    ) -> "LLM":
        """
        Creates an instance of the LLM class using the given argument string and additional parameters.

        Args:
            model (str): The name of the model that should be used.
            arg_string (str): A string containing arguments in the format key1=value1,key2=value2.
            **extra_kwargs (bool | str | int | float): Additional keyword arguments forwarded to the LLM constructor.

        Returns:
            LLM: Instance of the LLM class.
        """
        params = utils.simple_parse_args_string(arg_string)
        params.update(extra_kwargs)
        return cls(model=model, arg_string=arg_string, **params)

    def hash(self) -> str:
        """Returns a hash that is unique for the general model but is stable over different runs."""
        hashobj = hashlib.sha256()
        hashobj.update(self.name().encode("utf-8"))
        hashobj.update(self.model.encode("utf-8"))
        return hashobj.hexdigest()

    @staticmethod
    def cache_key(messages: list[LLMMessage], cache_key_suffix: str | None = None) -> str:
        """The cache key of a call: md5 of the messages, plus the suffix if given."""
        key = str(messages) if cache_key_suffix is None else f"{messages}|{cache_key_suffix}"
        return hashlib.md5(key.encode("utf-8")).hexdigest()

    def cached_invoke(
        self, messages: list[LLMMessage], cache_key_suffix: str | None = None, num_predict: int | None = None
    ) -> LLMOutput:
        """Invoke the LLM with a list of messages using a cache if available.

        A cached answer that was truncated at a smaller budget than this call's is regenerated and replaced.

        Args:
            messages (list[LLMMessage]): The messages that are given to the llm. This is usually an instruction in form
                of a system message and some context as a user message.
            cache_key_suffix (str | None): Tells apart calls with the same messages that must not share an answer,
                such as repeated samples of one item. None keeps the plain message key.
            num_predict (int | None): Output budget for this call. None uses the model's `num_predict`.

        Returns:
            LLMOutput: The output of the LLM with its generation info.
        """
        budget = num_predict if num_predict is not None else self.num_predict
        msg_hash = self.cache_key(messages, cache_key_suffix)
        cached = self.cache.get(msg_hash)
        entry = CacheEntry.from_stored(cached, self.base_num_predict) if cached is not None else None
        if entry is not None and not entry.needs_regeneration(budget):
            logger.debug(f"Cache hit with message hash {msg_hash}")
            self.cache_hit_counter += 1
            return entry.to_llm_output()

        if entry is not None:
            logger.debug(f"Regenerating {msg_hash}, truncated at {entry.num_predict} < {budget}")
        result = self.invoke(messages=messages, num_predict=budget)
        self.cache.set(msg_hash, CacheEntry.from_output(result).to_stored())
        return result

    def clear_cache(self):
        """Clear the cache for this LLM configuration."""
        self.cache.clear()

    @retry(
        before_sleep=before_sleep_log(logger, logging.INFO),
        retry=retry_if_not_exception_type((ContextSizeException, ContentFilterException)),
        stop=stop_after_attempt(CONFIG.retry.stop_after_attempt),
        wait=wait_random_exponential(min=CONFIG.retry.min_wait, max=CONFIG.retry.max_wait),
    )
    def invoke(self, messages: list[LLMMessage], num_predict: int | None = None) -> LLMOutput:
        """The invoke method executes the LLM with a list of messages that can have specific roles.

        Args:
            messages (list[LLMMessage]): The messages that are given to the llm. This is usually an instruction in form
                of a system message and some context as a user message.
            num_predict (int | None): Output budget for this call. None uses the model's `num_predict`.

        Raises:
            ContextSizeException: Raised when the context size of the model is exceeded.

        Returns:
            LLMOutput: The output of the LLM with finish reason, truncation and budget set.
        """
        budget = num_predict if num_predict is not None else self.num_predict
        raw = self._invoke(messages=messages, num_predict=budget)
        raw.num_predict = budget

        model_output = raw
        if self.reasoning_parser is not None:
            parsed = self.reasoning_parser.extract_reasoning_content(raw)
            model_output = (parsed if isinstance(parsed, LLMOutput) else LLMOutput(parsed)).with_generation_info(raw)

        if model_output.reasoning_output is not None:
            logger.debug(
                f"Reasoning output detected - {len(model_output)} ouput, "
                f"{len(model_output.reasoning_output or '')} reasoning"
            )

        with self.lock:
            self.finish_reasons[model_output.finish_reason or "unknown"] += 1

        return model_output

    def _invoke(self, messages: list[LLMMessage], num_predict: int) -> LLMOutput:
        """The invoke method executes the LLM with a list of messages that can have specific roles.
        This method should be overriden.

        Args:
            messages (list[LLMMessage]): The messages that are given to the llm. This is usually an instruction in form
                of a system message and some context as a user message.
            num_predict (int): The maximum number of tokens to generate in this call.

        Raises:
            ContextSizeException: Raised when the context size of the model is exceeded.

        Returns:
            LLMOutput: The output of the LLM with finish reason, truncation and token count, as far as the provider
                reports them.
        """
        raise NotImplementedError()

    def check_tokens(self, messages: list[LLMMessage]) -> float:
        """Checks the number of tokens generate by a list of LLMMessages and returns the size relative to the
        input budget, `ctx_size - base_num_predict`. The return value represents how much of the input budget is
        filled by the message.

        Values less than or equal to one represent that the message fits into the input budget, while messages with
        values larger than one do not fit.

        The return value can be used to scale down the message length in a way that the resulting message fits into the
        input budget of the model.

        Args:
            messages (list[LLMMessage]): The messages that will be given to the llm.

        Returns:
            float: How much of the input budget of the llm is filled by the message.
        """
        n_tokens = self.tokenizer.num_tokens(messages)
        return n_tokens / (self.ctx_size - self.base_num_predict)

    def free_context(self, messages: list[LLMMessage]) -> int:
        """Tokens of the context window left for the output after the messages."""
        return self.ctx_size - self.tokenizer.num_tokens(messages)

    def output_budget(self, messages: list[LLMMessage]) -> int:
        """Output budget for a call: `num_predict`, capped by the free context if it exceeds `base_num_predict`.

        Inputs are shrunk against `base_num_predict`, so up to that budget always fits, as before.

        Args:
            messages (list[LLMMessage]): The messages that will be given to the llm.

        Returns:
            int: The output budget for this call.
        """
        if self.num_predict <= self.base_num_predict:
            return self.num_predict
        return max(self.base_num_predict, min(self.num_predict, self.free_context(messages)))

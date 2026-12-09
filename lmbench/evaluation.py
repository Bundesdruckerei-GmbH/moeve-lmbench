"""Module that takes care of running the actual evaluation."""

import concurrent.futures
import json
import logging
import os.path

import mlflow
import pandas as pd
from tqdm import tqdm

from lmbench.config.config import OUTPUT_FOLDER
from lmbench.dataset.abstract import Dataset
from lmbench.dataset.dataframe import TableDataset
from lmbench.emissions import EmissionTracker
from lmbench.metrics import metrics_by_task
from lmbench.metrics.abstract import DatasetAwareMetric, LLMAwareMetric, Metric
from lmbench.metrics.aggregate import aggregate
from lmbench.models.abstract import LLM
from lmbench.models.data_models import LLMMessage, LLMOutput
from lmbench.models.exceptions import (
    CONTENT_FILTERED_OUTPUT,
    CONTEXT_EXCEEDED_OUTPUT,
    ContentFilterException,
    ContextSizeException,
)
from lmbench.per_item import (
    ARTIFACT_FILENAME,
    PerItemScores,
    ReconciliationError,
    RowIdentity,
    build_run_metadata,
    log_run_metadata_tags,
    merge_cached_rows,
    reconcile_aggregates,
    row_identities,
)

logger = logging.getLogger(__name__)

RUN_ARTIFACTS = ["output.csv", "metrics.json", "selected_indices.json"]
"""Existing output files logged to MLflow alongside the per-item artifact."""


GENERATION_INFO_COLUMNS = ["finish_reason", "truncated", "num_predict", "completion_tokens"]

"""Columns next to the raw output in generations.parquet; files written before they existed have none."""


def non_empty(output: LLMOutput | str) -> LLMOutput | str:
    """Replace an empty answer with a space, keeping reasoning and generation info."""
    if output != "":
        return output
    if isinstance(output, LLMOutput):
        return LLMOutput(
            " ", reasoning_output=output.reasoning_output, original_output=output.original_output or " "
        ).with_generation_info(output)
    return " "


def generations_frame(result: list[LLMOutput | str]) -> pd.DataFrame:
    """The raw outputs (first column) and their generation info, as written to generations.parquet."""
    outputs = [r if isinstance(r, LLMOutput) else LLMOutput(r) for r in result]
    return pd.DataFrame(
        {
            "original_output": [r.original_output for r in outputs],
            "finish_reason": pd.array([r.finish_reason for r in outputs], dtype="string"),
            "truncated": [r.truncated for r in outputs],
            "num_predict": pd.array([r.num_predict for r in outputs], dtype="Int64"),
            "completion_tokens": pd.array([r.completion_tokens for r in outputs], dtype="Int64"),
        }
    )


def outputs_from_generations(generations: pd.DataFrame) -> list[LLMOutput | str]:
    """Rebuild the outputs from generations.parquet, with generation info where the file has it."""
    outputs: list[LLMOutput | str] = []
    has_info = all(column in generations.columns for column in GENERATION_INFO_COLUMNS)
    for position, raw in enumerate(generations.iloc[:, 0].to_list()):
        parsed = LLMOutput.from_string(raw)
        if not has_info:
            outputs.append(non_empty(parsed))
            continue
        output = parsed if isinstance(parsed, LLMOutput) else LLMOutput(parsed)
        row = generations.iloc[position]
        output.finish_reason = None if pd.isna(row["finish_reason"]) else str(row["finish_reason"])
        output.truncated = bool(row["truncated"])
        output.num_predict = None if pd.isna(row["num_predict"]) else int(row["num_predict"])
        output.completion_tokens = None if pd.isna(row["completion_tokens"]) else int(row["completion_tokens"])
        outputs.append(non_empty(output))
    return outputs


class EvaluationRunner:
    """This class represents a test case for the benchmark. It runs a given model on a given dataset
    and collects all available (or given) metrics. The result is returned and optionally written to
    a file.
    """

    def __init__(
        self,
        llm: LLM,
        dataset: Dataset,
        limit: int | None = None,
        excluded_indices: list[int] | None = None,
        log_run_artifacts: bool = True,
    ):
        """Initializes the test case with the given model, dataset and metrics.

        Args:
            llm (LLM): The model to run the test case on.
            dataset (Dataset): The dataset to run the test case on.
            limit (int, optional): The maximum number of rows of the dataset to run the task on.
                Defaults to None, which means that all rows are used.
            excluded_indices (list[int] | None): Dataset row indices that should be skipped.
            log_run_artifacts (bool): Also upload the existing output files to MLflow, not just the
                per-item score artifact. Defaults to True.
        """
        self.llm = llm
        self.dataset = dataset

        self.limit = limit
        self.excluded_indices = set(excluded_indices or [])
        self.log_run_artifacts = log_run_artifacts

    def run(
        self,
        metrics: list[type[Metric]] | None = None,
        use_cache: bool = True,
        num_threads: int = 1,
        skip_generation: bool = False,
        skip_metrics: bool = False,
        use_metrics_cache: bool = True,
    ):
        """
        Executes the test case and returns the result dataframe. The metrics used are provided by the
        classes in the metrics argument. If no metrics are provided, all metrics that are compatible with
        the task of the dataset are utilized.

        The resulting dataframe consists of three columns:
            - `metric`: The name of the metric (e.g., BLEU).
            - `score`: The score of the metric (e.g., precision).
            - `value`: The value of the score (e.g., 0.5).

        Args:
            metrics (list[type[Metric]], optional): The metrics to be used for the test case. If no metrics are
                provided, all metrics that are compatible with the task of the dataset are utilized. Defaults to None.
            use_cache (bool, optional): Determines if the run should use the cache. Defaults to True.
            num_threads (int, optional): Specifies the number of threads to be used for the execution. Defaults to 1.
            skip_generation (bool, optional): If set to True, the generation step is skipped. Defaults to False.
            skip_metrics (bool, optional): If set to True, the metrics computation step is skipped. Defaults to False.
            use_metrics_cache (bool, optional): Determines if the run should use the metrics cache. Defaults to True.

        Returns:
            pd.DataFrame | None: A DataFrame with the metrics results if skip_metrics is False, None otherwise.
        """
        selected_indices = self._selected_indices()
        if not selected_indices:
            logger.warning("No dataset entries selected after applying limit and exclusions.")

        indices_path = os.path.join(OUTPUT_FOLDER, "selected_indices.json")

        if not skip_generation:
            tracker = EmissionTracker(experiment_name=f"{self.llm.model}-{self.dataset.name}")
            result = self._compute_generations(selected_indices, num_threads, use_cache)
            tracker.stop(self.llm.cache_hit_counter, len(selected_indices))
            if self.llm.finish_reasons:
                logger.info("Finish reasons of generated answers: %s", dict(self.llm.finish_reasons))
            full_result = [r.original_output if isinstance(r, LLMOutput) else r for r in result]
            generations_frame(result).to_parquet(os.path.join(OUTPUT_FOLDER, "generations.parquet"))
            with open(indices_path, "w") as fh:
                json.dump(selected_indices, fh)
            if isinstance(self.dataset, TableDataset):
                result_dataset = self.dataset.dataset.iloc[selected_indices].copy()
                result_dataset["model_output"] = result
                result_dataset["reasoning_output"] = [
                    (r.reasoning_output or "") if isinstance(r, LLMOutput) else "" for r in result
                ]
                result_dataset["original_output"] = full_result
                result_dataset.to_parquet(os.path.join(OUTPUT_FOLDER, "result_dataset.parquet"))
        else:
            generations = pd.read_parquet(os.path.join(OUTPUT_FOLDER, "generations.parquet"))
            if os.path.exists(indices_path):
                with open(indices_path) as fh:
                    stored_indices: list[int] = json.load(fh)

                if stored_indices != selected_indices:
                    logger.error(
                        "Cached generations were created for different row selections. Stored: %s, requested: %s",
                        stored_indices,
                        selected_indices,
                    )
                    raise AssertionError("Selected rows do not match cached generations. Please regenerate outputs.")
            else:
                logger.warning(
                    "Missing selected_indices.json; assuming cached generations cover the current selection in order "
                    "(legacy runs predating per-item scoring)."
                )

            if len(generations) != len(selected_indices):
                logger.error(
                    "Cached generations count (%d) does not match selected rows (%d).",
                    len(generations),
                    len(selected_indices),
                )
                raise AssertionError("Cached generations count does not match requested rows.")

            result = outputs_from_generations(generations)

        if not skip_metrics:
            self._compute_metrics(metrics, result, use_metrics_cache, selected_indices)

    def _compute_metrics(self, metrics, result, use_metrics_cache, selected_indices: list[int]):
        # Get all applicable metrics if there are none given
        if metrics is None:
            metrics = metrics_by_task(self.dataset.task)

        # Get target values for evaluation
        target_values = self.dataset.target_values(limit=self.limit)
        target_values = [target_values[i] for i in selected_indices]

        output_path = os.path.join(OUTPUT_FOLDER, "output.csv")
        metrics_path = os.path.join(OUTPUT_FOLDER, "metrics.json")

        identities = row_identities(self.dataset, selected_indices, limit=self.limit)
        collector = PerItemScores(identities)
        recomputed: set[str] = set()

        if use_metrics_cache:
            metrics_data = self._load_or_create_metrics(metrics_path)

            output_df = self._load_or_create_output_df(output_path, target_values, result)
        else:
            metrics_data = {}
            output_df = pd.DataFrame({"target": target_values, "output": result})

        # The item id is what ties a row of output.csv to the same row everywhere else.
        # TODO: verify the ids read from a cached output.csv instead of overwriting them, once no
        # cached file predates the column.
        item_ids = [identity.item_id for identity in identities]
        if "item_id" in output_df.columns:
            output_df["item_id"] = item_ids
        else:
            output_df.insert(0, "item_id", item_ids)

        evaluated: dict[str, Metric] = {}
        for metric in metrics:
            try:
                if issubclass(metric, LLMAwareMetric):
                    imetric = metric(model=self.llm)
                elif issubclass(metric, DatasetAwareMetric):
                    imetric = metric(dataset=self.dataset, selected_indices=selected_indices)
                else:
                    imetric = metric()
            except (FileNotFoundError, ImportError) as e:
                logger.warning(f"Skipping metric {metric.name} (missing dependency): {e}")
                continue
            evaluated[imetric.name] = imetric
            if self._metric_exists(metrics_data, imetric.name):
                logger.info(f"metric {imetric.name} already exists, skipping computation.")
                self._log_existing_metrics(metrics_data, imetric.name)
            else:
                logger.debug(f"    Evaluating {imetric.name}")
                scores = imetric.evaluate(result, target_values)
                recomputed.add(imetric.name)
                collector.add_metric(imetric, scores)

                per_row_scores: dict[str, list[float] | float] = {}
                aggregated: dict[str, float] = {}

                for key, value in scores.items():
                    if isinstance(value, list) and len(value) == len(result):
                        # detailed scores for each dataset entry
                        per_row_scores[key] = value
                        output_df[f"{imetric.name}:{key}"] = value
                    elif isinstance(value, (int, float)):
                        # scalar – already aggregated by the metric itself
                        aggregated[key] = float(value)

                # Aggregate per-row lists (if any) and add them to the same dict
                if per_row_scores:
                    aggregated.update(
                        aggregate(
                            scores=per_row_scores,
                            aggregations=imetric.aggregations,
                            nan_policy=imetric.nan_policy,
                        )
                    )

                # Log & store
                for key, value in aggregated.items():
                    logger.info(f"Logging metric {imetric.name}:{key} = {value}")
                    mlflow.log_metric(key=f"{imetric.name}:{key}", value=value)
                    metrics_data[f"{imetric.name}:{key}"] = value

        self._save_metrics(metrics_path, metrics_data)
        output_df.to_csv(output_path, index=False)
        logger.info(f"Metrics saved to {metrics_path}")
        logger.info(f"Results saved to {output_path}")

        self._write_per_item_artifact(collector, identities, selected_indices, recomputed, metrics_data, evaluated)
        self._log_mlflow_artifacts()

    def _write_per_item_artifact(
        self,
        collector: PerItemScores,
        identities: list[RowIdentity],
        selected_indices: list[int],
        recomputed: set[str],
        published: dict[str, float],
        evaluated: dict[str, Metric],
    ) -> None:
        """Write the per-item score artifact and mirror its metadata onto the MLflow run.

        The rows must re-aggregate to the numbers this run publishes before any of it is written.
        The artifact is a claim about where those numbers came from, and rows merged from the metrics
        cache are as much a part of that claim as the ones just computed.
        """
        artifact_path = os.path.join(OUTPUT_FOLDER, ARTIFACT_FILENAME)
        merge_cached_rows(collector, artifact_path, recomputed)

        mismatches = reconcile_aggregates(collector, published, evaluated)
        if mismatches:
            raise ReconciliationError(mismatches)

        metadata = build_run_metadata(self.llm, self.dataset, identities, selected_indices, collector)
        collector.write(artifact_path, metadata)
        log_run_metadata_tags(metadata)

        if collector.aggregate_only_metrics:
            logger.info(
                "Metrics with no per-item scores in this run (no confidence interval downstream): %s",
                ", ".join(sorted(set(collector.aggregate_only_metrics))),
            )

    def _log_mlflow_artifacts(self) -> None:
        """Upload the per-item artifact, and the other output files if the run asked for them."""
        filenames = [ARTIFACT_FILENAME] + (RUN_ARTIFACTS if self.log_run_artifacts else [])
        for filename in filenames:
            path = os.path.join(OUTPUT_FOLDER, filename)
            if not os.path.exists(path):
                continue
            try:
                mlflow.log_artifact(path)
            except Exception as e:
                logger.warning("Could not upload %s to MLflow: %s", filename, e)

    def _compute_generations(self, indices: list[int], num_threads: int, use_cache: bool):
        SHRINK_EPSILON = 1e-6

        # Repeats of an item (n_iterations, or a generation_index column) are cached per sample; None and 0 keep the
        # plain message key.
        generations = self.dataset.generation_indices()

        def call(llm_input: list[LLMMessage], dataset_idx: int, budget: int) -> LLMOutput | str:
            # str only for CONTENT_FILTERED_OUTPUT. Repeated samples send the same messages; the suffix keeps their
            # cached answers apart.
            generation = generations[dataset_idx] if generations is not None else None
            suffix = f"g={generation}" if generation else None
            try:
                if use_cache:
                    return self.llm.cached_invoke(llm_input, cache_key_suffix=suffix, num_predict=budget)
                return self.llm.invoke(llm_input, num_predict=budget)
            except ContentFilterException as e:
                logger.warning(f"Content filter rejected row {dataset_idx}: {e}")
                return CONTENT_FILTERED_OUTPUT

        def process_index(dataset_idx: int) -> LLMOutput | str:
            # str only for the CONTENT_FILTERED_OUTPUT and CONTEXT_EXCEEDED_OUTPUT markers.
            num_cols = max(1, self.dataset.num_shrinkable)
            factors: list[float] = [1.0] * num_cols
            active = 0

            llm_input = self.dataset.llm_input_at_index(dataset_idx)
            token_factor = self.llm.check_tokens(llm_input)
            if token_factor > 1.0 and self.dataset.num_shrinkable == 0:
                # Nothing can be shortened, so shrinking would only repeat the same check; sending the prompt would let
                # the provider cut it silently. Record the row as not fitting instead.
                logger.warning(
                    f"Row {dataset_idx} needs {token_factor:.2f} times the context left for the prompt and the dataset "
                    f"cannot shorten it; recorded as {CONTEXT_EXCEEDED_OUTPUT}"
                )
                return CONTEXT_EXCEEDED_OUTPUT
            while token_factor > 1.0 and active < num_cols:
                new_factor = factors[active] / token_factor
                if new_factor < SHRINK_EPSILON:
                    factors[active] = 0.0
                    active += 1
                else:
                    factors[active] = new_factor
                logger.info(f"Shrinking with factors {[f'{f:.4f}' for f in factors]}")
                llm_input = self.dataset.llm_input_at_index(dataset_idx, shrink_factor=factors)
                token_factor = self.llm.check_tokens(llm_input)

            base = self.llm.base_num_predict
            budget = self.llm.output_budget(llm_input)
            try:
                llm_output = call(llm_input, dataset_idx, budget)
            except ContextSizeException as e:
                if budget > base:
                    raise RuntimeError(
                        f"Row {dataset_idx}: the backend rejected output budget {budget} (base_num_predict {base}): "
                        f"{e}. Check ctx_size against the server's context window and the provider's output limit."
                    ) from e
                if self.dataset.num_shrinkable == 0:
                    logger.warning(
                        f"Row {dataset_idx} exceeded the model's context: {e}; recorded as {CONTEXT_EXCEEDED_OUTPUT}"
                    )
                    return CONTEXT_EXCEEDED_OUTPUT
                target_idx = min(active, num_cols - 1)
                factors[target_idx] *= e.shrink_factor
                LAST_CHANCE_SHRINKAGE = 0.01  # As this is our "last chance", let's reduce size by 1 % point more ;)
                if factors[target_idx] - LAST_CHANCE_SHRINKAGE > 0.0:
                    factors[target_idx] -= LAST_CHANCE_SHRINKAGE
                logger.info(f"Context Size Exceeded! Shrinking with factors {[f'{f:.5f}' for f in factors]}")
                llm_input = self.dataset.llm_input_at_index(dataset_idx, shrink_factor=factors)
                llm_output = call(llm_input, dataset_idx, base)

            # Some metrics expect a non-empty output
            return non_empty(llm_output)

        if num_threads > 1:
            logger.info(f"Running with {num_threads} threads.")
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
                result: list[LLMOutput | str] = [""] * len(indices)
                future_to_position = {
                    executor.submit(process_index, dataset_idx): position
                    for position, dataset_idx in enumerate(indices)
                }
                for future in tqdm(
                    concurrent.futures.as_completed(future_to_position),
                    total=len(future_to_position),
                    desc="Running evaluation",
                ):
                    result[future_to_position[future]] = future.result()
        else:
            logger.info("Running with 1 thread.")
            result = [process_index(i) for i in tqdm(indices, desc="Running evaluation")]

        return result

    def _selected_indices(self) -> list[int]:
        """Return the dataset indices that should be processed after applying limit and exclusions."""
        upper_bound = len(self.dataset)
        if self.limit is not None and self.limit > 0:
            upper_bound = min(upper_bound, self.limit)

        selected = [i for i in range(upper_bound) if i not in self.excluded_indices]

        out_of_range = [i for i in self.excluded_indices if i >= upper_bound]
        if out_of_range:
            logger.warning(
                "Exclusion indices outside the evaluated slice (%s) were ignored: %s",
                upper_bound,
                out_of_range,
            )

        if self.excluded_indices:
            logger.info(
                "Skipping %d row(s); evaluating %d of %d available entries.",
                len(self.excluded_indices) - len(out_of_range),
                len(selected),
                upper_bound,
            )

        return selected

    @staticmethod
    def _load_or_create_metrics(json_file_path: str) -> dict:
        """Load existing metrics data from a JSON file."""
        if os.path.exists(json_file_path):
            logger.info(f"Loading metrics from {json_file_path}.")
            with open(json_file_path) as json_file:
                return json.load(json_file)
        else:
            logger.warning(f"Metrics file {json_file_path} does not exist.")
            return {}

    @staticmethod
    def _save_metrics(json_file_path: str, metrics_data: dict):
        with open(json_file_path, "w") as json_file:
            json.dump(metrics_data, json_file, indent=4)

    @staticmethod
    def _metric_exists(metrics_data: dict, prefix: str) -> bool:
        """Check if any key in metrics_data starts with the given prefix."""
        return any(key.startswith(prefix) for key in metrics_data.keys())

    @staticmethod
    def _log_existing_metrics(metrics_data: dict, prefix: str):
        """Logs existing metrics using mlflow if they start with the given metric name."""
        for metric_key, metric_value in metrics_data.items():
            if metric_key.startswith(prefix):
                mlflow.log_metric(metric_key, metric_value)

    @staticmethod
    def _load_or_create_output_df(output_path, target_values, result):
        """Load the cached output.csv, which must match the current targets and answers row by row; cached metric
        values are only valid for the answers they were computed on.
        """
        if os.path.exists(output_path):
            output_df = pd.read_csv(output_path)
            # TODO: align on item_id rather than comparing target/output positionally, which is all
            # position allowed before ids existed. Content freshness then needs a file-level check
            # (dataset_version, model identity), and an id join could reuse the overlapping subset
            # instead of failing the whole run.
            if len(output_df) != len(result):
                raise AssertionError(
                    f"Cached {output_path} has {len(output_df)} rows, the current run {len(result)}. "
                    "Delete the output folder or use --no-metrics-cache to recompute."
                )
            for i in range(len(target_values)):
                expected = str(target_values[i])
                actual = str(output_df["target"].iat[i])
                if expected != actual:
                    logger.error(f"Target mismatch at index {i}: expected {expected!r}, got {actual!r}")
                    raise AssertionError(
                        f"Cached {output_path} does not match current target values. "
                        "Delete the output folder or use --no-metrics-cache to recompute."
                    )
            for i in range(len(result)):
                raw = output_df["output"].iat[i]
                missing = bool(output_df["output"].isna().iat[i])
                expected = str(result[i]).rstrip("\x00")
                if not (missing and result[i] == "N/A"):
                    actual = str(raw).rstrip("\x00") if not missing else ""
                    if actual != expected:
                        logger.error(f"Output mismatch at index {i}: expected {expected!r}, got {raw!r}")
                        raise AssertionError(
                            f"Cached {output_path} does not match current output values. "
                            "Delete the output folder or use --no-metrics-cache to recompute."
                        )
        else:
            output_df = pd.DataFrame({"target": target_values, "output": result})

        return output_df

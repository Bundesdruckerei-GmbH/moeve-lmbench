import json
import math
import os
from unittest.mock import patch

import pandas as pd

from lmbench.evaluation import EvaluationRunner, generations_frame
from lmbench.metrics import metrics_by_task
from lmbench.metrics.output_budget import OutputBudget
from lmbench.models.data_models import LLMOutput
from lmbench.task import Task
from tests.test_evaluation import _mock_llm, _stamped_dataset


def _outputs() -> list:
    return [
        LLMOutput("ok", finish_reason="stop", num_predict=8192, completion_tokens=100),
        LLMOutput(" ", finish_reason="length", truncated=True, num_predict=16384, completion_tokens=16384),
        LLMOutput(" ", truncated=True, num_predict=8192),
        "filtered",
    ]


def test_registered_for_every_task():
    assert all(OutputBudget in metrics_by_task(task) for task in Task)


def test_rates_budgets_and_finish_reasons():
    metric = OutputBudget()
    scores = metric.evaluate(_outputs(), [""] * 4)
    assert scores["truncated"] == [0.0, 1.0, 1.0, 0.0]
    assert scores["finish_reason"] == ["stop", "length", "", ""]
    assert scores["num_predict"][:3] == [8192.0, 16384.0, 8192.0]
    assert math.isnan(scores["num_predict"][3])
    assert math.isnan(scores["completion_tokens"][2])
    statuses = metric.item_statuses()
    assert statuses is not None
    assert statuses["num_predict"] == ["ok", "ok", "ok", None]
    assert statuses["completion_tokens"] == ["ok", "ok", None, None]


def test_answers_without_budget_publish_only_rates():
    scores = OutputBudget().evaluate([LLMOutput("old answer"), "x"], ["", ""])
    assert set(scores) == {"truncated", "finish_reason"}


def test_run_publishes_rates_and_writes_output_csv_columns(tmp_path, mocker):
    dataset = _stamped_dataset(tmp_path, mocker)
    outputs = _outputs()[:3]
    with patch("lmbench.evaluation.OUTPUT_FOLDER", str(tmp_path)), patch("lmbench.evaluation.mlflow"):
        generations_frame(outputs).to_parquet(os.path.join(tmp_path, "generations.parquet"))
        EvaluationRunner(llm=_mock_llm(), dataset=dataset).run(
            [OutputBudget], skip_generation=True, use_metrics_cache=False
        )
        published = json.loads((tmp_path / "metrics.json").read_text())
        output = pd.read_csv(tmp_path / "output.csv")

    assert math.isclose(published["output_budget:truncated:mean"], 2 / 3)
    assert published["output_budget:num_predict:median"] == 8192.0
    assert math.isclose(published["output_budget:completion_tokens:mean"], (100 + 16384) / 2)
    assert output["output_budget:finish_reason"].fillna("").to_list() == ["stop", "length", ""]
    assert output["output_budget:truncated"].to_list() == [0.0, 1.0, 1.0]

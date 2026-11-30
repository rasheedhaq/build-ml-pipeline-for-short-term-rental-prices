from argparse import Namespace
from pathlib import Path
import shlex
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.basic_cleaning import run as cleaning
from src.data_check import test_data as checks
from mlflow.projects._project_spec import load_project


def test_cleaning_preserves_missing_values_and_inclusive_prices():
    data = pd.DataFrame({
        "price": [9, 10, 350, 351, "invalid"],
        "last_review": ["2019-01-01", None, "2019-07-08", None, None],
        "reviews_per_month": [None] * 5,
    })
    cleaned = cleaning.clean_price_and_dates(data, 10, 350)
    assert cleaned.index.tolist() == [1, 2]
    assert pd.api.types.is_datetime64_any_dtype(cleaned["last_review"])
    assert cleaned["last_review"].isna().tolist() == [True, False]
    assert cleaned["reviews_per_month"].isna().all()


@pytest.mark.parametrize("rows", [15_000, 1_000_000])
def test_row_count_rejects_official_exclusive_endpoints(rows):
    with pytest.raises(AssertionError):
        checks.test_row_count(pd.DataFrame(index=range(rows)))
    checks.test_row_count(pd.DataFrame(index=range(15_001)))


@pytest.mark.parametrize("price", [None, 9, 351, "invalid"])
def test_price_range_rejects_invalid_data(price):
    with pytest.raises(AssertionError):
        checks.test_price_range(pd.DataFrame({"price": [10, price, 350]}), 10, 350)


def test_cleaning_downloads_and_uploads_exact_artifact_contract(tmp_path, monkeypatch):
    source = tmp_path / "sample.csv"
    pd.DataFrame({
        "price": [10, 350, 351], "last_review": [None, "2019-07-08", None],
    }).to_csv(source, index=False)
    run = MagicMock()
    run.__enter__.return_value = run
    run.use_artifact.return_value.file.return_value = str(source)
    artifact = MagicMock()
    captured = {}

    def capture_file(filename):
        captured["name"] = Path(filename).name
        captured["data"] = pd.read_csv(filename)

    artifact.add_file.side_effect = capture_file
    monkeypatch.setattr(cleaning.wandb, "init", MagicMock(return_value=run))
    create_artifact = MagicMock(return_value=artifact)
    monkeypatch.setattr(cleaning.wandb, "Artifact", create_artifact)
    cleaning.go(Namespace(
        input_artifact="sample.csv:latest", output_artifact="clean_sample.csv",
        output_type="clean_sample", output_description="Price and date cleaning",
        min_price=10.0, max_price=350.0,
    ))
    run.use_artifact.assert_called_once_with("sample.csv:latest")
    create_artifact.assert_called_once_with(
        "clean_sample.csv", type="clean_sample", description="Price and date cleaning"
    )
    assert captured["name"] == "clean_sample.csv"
    assert captured["data"]["price"].tolist() == [10, 350]
    assert list(captured["data"].columns) == ["price", "last_review"]
    run.log_artifact.assert_called_once_with(artifact)
    run.log_artifact.return_value.wait.assert_called_once()


def test_mlproject_preserves_description_with_spaces():
    project = load_project(str(Path(cleaning.__file__).parent))
    command = project.get_entry_point("main").compute_command({
        "input_artifact": "sample.csv:latest", "output_artifact": "clean_sample.csv",
        "output_type": "clean_sample", "output_description": "Price and date cleaning",
        "min_price": 10, "max_price": 350,
    }, None)
    arguments = shlex.split(command)
    assert arguments[arguments.index("--output_description") + 1] == "Price and date cleaning"

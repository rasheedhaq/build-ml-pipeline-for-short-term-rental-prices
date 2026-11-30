from pathlib import Path
import os
import shlex
import subprocess
import sys
from unittest.mock import MagicMock

from mlflow.exceptions import ExecutionException
from mlflow.projects._project_spec import load_project
from omegaconf import OmegaConf
import pytest

import main


ROOT = Path(__file__).resolve().parents[1]


def config():
    return OmegaConf.load(ROOT / "config.yaml")


def test_all_stages_use_official_contracts_and_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main.hydra.utils, "get_original_cwd", lambda: str(ROOT))
    training_configs = []

    def record_training_config(path, *args, **kwargs):
        if Path(path).name == "train_random_forest":
            training_configs.append(OmegaConf.load(kwargs["parameters"]["rf_config"]))

    runner = MagicMock(side_effect=record_training_config)
    monkeypatch.setattr(main.mlflow, "run", runner)
    settings = config()
    settings.etl.min_price = 25.0
    main.go.__wrapped__(settings)
    calls = runner.call_args_list
    assert [Path(c.args[0]).name for c in calls] == [
        "get_data", "basic_cleaning", "data_check", "train_val_test_split",
        "train_random_forest",
    ]
    assert calls[1].kwargs["parameters"]["min_price"] == 25.0
    assert calls[1].kwargs["parameters"]["input_artifact"] == "sample.csv:latest"
    assert calls[2].kwargs["parameters"]["ref"] == "clean_sample.csv:reference"
    assert calls[3].kwargs["parameters"]["input"] == "clean_sample.csv:latest"
    training = calls[4].kwargs["parameters"]
    assert training["trainval_artifact"] == "trainval_data.csv:latest"
    assert training["output_artifact"] == "random_forest_export"
    assert training_configs[0].n_estimators == settings.modeling.random_forest.n_estimators
    assert not Path(training["rf_config"]).exists()


def test_validation_failure_prevents_split_and_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main.hydra.utils, "get_original_cwd", lambda: str(ROOT))
    called = []

    def runner(path, *args, **kwargs):
        called.append(Path(path).name)
        if Path(path).name == "data_check":
            raise ExecutionException("test_proper_boundaries failed")

    monkeypatch.setattr(main.mlflow, "run", runner)
    with pytest.raises(ExecutionException, match="test_proper_boundaries"):
        main.go.__wrapped__(config())
    assert called == ["get_data", "basic_cleaning", "data_check"]


def test_explicit_test_step_uses_prod_and_held_out_data(monkeypatch):
    monkeypatch.setattr(main.hydra.utils, "get_original_cwd", lambda: str(ROOT))
    runner = MagicMock()
    monkeypatch.setattr(main.mlflow, "run", runner)
    settings = config()
    settings.main.steps = "test_regression_model"
    main.go.__wrapped__(settings)
    assert runner.call_args.kwargs["parameters"] == {
        "mlflow_model": "random_forest_export:prod",
        "test_dataset": "test_data.csv:latest",
    }


def test_unknown_step_fails_explicitly(monkeypatch):
    runner = MagicMock()
    monkeypatch.setattr(main.mlflow, "run", runner)
    settings = config()
    settings.main.steps = "typo"
    with pytest.raises(ValueError, match="Unknown pipeline steps"):
        main.go.__wrapped__(settings)
    runner.assert_not_called()


def test_environment_entity_override_matches_notebook_behavior(monkeypatch):
    monkeypatch.setenv("WANDB_ENTITY", "reviewer-entity")
    monkeypatch.setattr(main.hydra.utils, "get_original_cwd", lambda: str(ROOT))
    monkeypatch.setattr(main.mlflow, "run", MagicMock())
    settings = config()
    settings.main.steps = "data_check"
    main.go.__wrapped__(settings)
    assert os.environ["WANDB_ENTITY"] == "reviewer-entity"


def test_mlproject_accepts_multirun_options_before_step_override():
    command = load_project(str(ROOT)).get_entry_point("main").compute_command({
        "steps": "train_random_forest",
        "hydra_options": "-m modeling.max_tfidf_features=10,15 modeling.random_forest.n_jobs=2",
    }, None)
    parser_script = (
        "from hydra._internal.utils import get_args_parser; "
        "args = get_args_parser().parse_args(); "
        "assert args.multirun; "
        "assert 'modeling.max_tfidf_features=10,15' in args.overrides; "
        "assert len(args.overrides) == 3"
    )
    command = command.replace(
        "python main.py",
        f"{shlex.quote(sys.executable)} -c {shlex.quote(parser_script)}", 1,
    )
    result = subprocess.run(
        command, shell=True, cwd=ROOT,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

from argparse import Namespace
import json
from pathlib import Path
from unittest.mock import MagicMock

import mlflow.sklearn
import numpy as np
import pandas as pd

from src.train_random_forest import run as training


def test_training_exports_reloadable_inference_model_and_logs_mae(tmp_path, monkeypatch):
    rows = 40
    data = pd.DataFrame({
        "room_type": ["Private room", "Entire home/apt"] * (rows // 2),
        "neighbourhood_group": ["Brooklyn", "Manhattan"] * (rows // 2),
        "minimum_nights": [1] * rows,
        "number_of_reviews": [2] * rows,
        "reviews_per_month": [np.nan, 1.0] * (rows // 2),
        "calculated_host_listings_count": [1] * rows,
        "availability_365": [200] * rows,
        "longitude": [-73.9] * rows,
        "latitude": [40.7] * rows,
        "last_review": [None, "2019-07-08"] * (rows // 2),
        "name": [None, "Quiet city apartment"] * (rows // 2),
        "price": [75, 150] * (rows // 2),
    })
    source = tmp_path / "trainval_data.csv"
    data.to_csv(source, index=False)
    rf_config = tmp_path / "rf_config.json"
    rf_config.write_text(json.dumps({"n_estimators": 5, "n_jobs": 1, "max_depth": 3}))
    run = MagicMock()
    run.summary = {}
    run.use_artifact.return_value.file.return_value = str(source)
    monkeypatch.setattr(training.wandb, "init", MagicMock(return_value=run))
    artifact = MagicMock()
    create_artifact = MagicMock(return_value=artifact)
    monkeypatch.setattr(training.wandb, "Artifact", create_artifact)
    monkeypatch.setattr(training.wandb, "Image", lambda image: image)
    captured = {}

    def inspect_export(path):
        assert (Path(path) / "MLmodel").is_file()
        reloaded = mlflow.sklearn.load_model(path)
        predictions = reloaded.predict(pd.read_csv(source).drop(columns="price").iloc[:1])
        assert np.isfinite(predictions).all()
        captured["steps"] = list(reloaded.named_steps)

    artifact.add_dir.side_effect = inspect_export
    training.go(Namespace(
        trainval_artifact="trainval_data.csv:latest", val_size=0.2,
        random_seed=42, stratify_by="none", rf_config=str(rf_config),
        max_tfidf_features=5, output_artifact="random_forest_export",
    ))
    assert captured["steps"] == ["preprocessor", "random_forest"]
    run.use_artifact.assert_called_once_with("trainval_data.csv:latest")
    assert create_artifact.call_args.args == ("random_forest_export",)
    assert create_artifact.call_args.kwargs["type"] == "model_export"
    assert np.isfinite([run.summary["mae"], run.summary["r2"]]).all()
    assert create_artifact.call_args.kwargs["metadata"]["mae"] == run.summary["mae"]
    run.log_artifact.return_value.wait.assert_called_once()
    run.finish.assert_called_once()

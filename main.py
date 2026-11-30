import json

import mlflow
import tempfile
import os
import wandb
import hydra
from omegaconf import DictConfig

_steps = [
    "download",
    "basic_cleaning",
    "data_check",
    "data_split",
    "train_random_forest",
    # NOTE: We do not include this in the steps so it is not run by mistake.
    # You first need to promote a model export to "prod" before you can run this,
    # then you need to run this step explicitly
#    "test_regression_model"
]


# This automatically reads in the configuration
@hydra.main(version_base=None, config_name='config', config_path='.')  # Adding version_base for Python 3.13 compatibility
def go(config: DictConfig):

    # Setup the wandb experiment. All runs will be grouped under this name
    os.environ["WANDB_PROJECT"] = config["main"]["project_name"]
    os.environ["WANDB_RUN_GROUP"] = config["main"]["experiment_name"]
    entity = os.environ.get("WANDB_ENTITY") or config["main"]["entity"]
    if entity:
        os.environ["WANDB_ENTITY"] = entity

    # Steps to execute
    steps_par = config['main']['steps']
    active_steps = steps_par.split(",") if steps_par != "all" else _steps
    unknown = set(active_steps).difference([*_steps, "test_regression_model"])
    if unknown:
        raise ValueError(f"Unknown pipeline steps: {sorted(unknown)}")
    root = hydra.utils.get_original_cwd()
    components = config["main"]["components_repository"]
    if not os.path.isabs(components):
        components = os.path.join(root, components)
    artifacts = config["artifacts"]

    # Move to a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:

        if "download" in active_steps:
            # Download file and load in W&B
            _ = mlflow.run(
                os.path.join(components, "get_data"),
                "main",
                env_manager="conda",
                parameters={
                    "sample": config["etl"]["sample"],
                    "artifact_name": artifacts["raw"]["name"],
                    "artifact_type": artifacts["raw"]["type"],
                    "artifact_description": artifacts["raw"]["description"],
                },
            )

        if "basic_cleaning" in active_steps:
            mlflow.run(
                os.path.join(root, "src", "basic_cleaning"), "main",
                env_manager="conda",
                parameters={
                    "input_artifact": f"{artifacts['raw']['name']}:latest",
                    "output_artifact": artifacts["clean"]["name"],
                    "output_type": artifacts["clean"]["type"],
                    "output_description": artifacts["clean"]["description"],
                    "min_price": config["etl"]["min_price"],
                    "max_price": config["etl"]["max_price"],
                },
            )

        if "data_check" in active_steps:
            mlflow.run(
                os.path.join(root, "src", "data_check"), "main",
                env_manager="conda",
                parameters={
                    "csv": f"{artifacts['clean']['name']}:latest",
                    "ref": f"{artifacts['clean']['name']}:{artifacts['reference_alias']}",
                    "kl_threshold": config["data_check"]["kl_threshold"],
                    "min_price": config["etl"]["min_price"],
                    "max_price": config["etl"]["max_price"],
                },
            )

        if "data_split" in active_steps:
            mlflow.run(
                os.path.join(components, "train_val_test_split"), "main",
                env_manager="conda",
                parameters={
                    "input": f"{artifacts['clean']['name']}:latest",
                    "test_size": config["modeling"]["test_size"],
                    "random_seed": config["modeling"]["random_seed"],
                    "stratify_by": config["modeling"]["stratify_by"],
                },
            )

        if "train_random_forest" in active_steps:

            # NOTE: we need to serialize the random forest configuration into JSON
            rf_config = os.path.join(tmp_dir, "rf_config.json")
            with open(rf_config, "w+") as fp:
                json.dump(dict(config["modeling"]["random_forest"].items()), fp)  # DO NOT TOUCH

            # NOTE: use the rf_config we just created as the rf_config parameter for the train_random_forest
            # step

            mlflow.run(
                os.path.join(root, "src", "train_random_forest"), "main",
                env_manager="conda",
                parameters={
                    "trainval_artifact": artifacts["trainval"],
                    "rf_config": rf_config,
                    "val_size": config["modeling"]["val_size"],
                    "random_seed": config["modeling"]["random_seed"],
                    "stratify_by": config["modeling"]["stratify_by"],
                    "max_tfidf_features": config["modeling"]["max_tfidf_features"],
                    "output_artifact": artifacts["model"],
                },
            )

        if "test_regression_model" in active_steps:

            mlflow.run(
                os.path.join(components, "test_regression_model"), "main",
                env_manager="conda",
                parameters={
                    "mlflow_model": f"{artifacts['model']}:{artifacts['production_alias']}",
                    "test_dataset": artifacts["test"],
                },
            )


if __name__ == "__main__":
    go()

# Submission status: complete

- **GitHub repository (public):** https://github.com/rasheedhaq/build-ml-pipeline-for-short-term-rental-prices
  - Release [1.0.0](https://github.com/rasheedhaq/build-ml-pipeline-for-short-term-rental-prices/releases/tag/1.0.0)
  - Release [1.0.1](https://github.com/rasheedhaq/build-ml-pipeline-for-short-term-rental-prices/releases/tag/1.0.1)
- **W&B project (public):** https://wandb.ai/rashaq/nyc_airbnb

Every link opens without logging in.

| Requirement | Location | Evidence |
|---|---|---|
| Public W&B project `nyc_airbnb` | [project](https://wandb.ai/rashaq/nyc_airbnb) | `evidence/wandb-anonymous-page-check.json`, `evidence/wandb-public-workspace-incognito.png` |
| `sample.csv` (`raw_data`) | [run 86u8bhmw](https://wandb.ai/rashaq/nyc_airbnb/runs/86u8bhmw) | `evidence/wandb-public-inventory.json` |
| EDA notebook at repository root, fetching data from W&B | `EDA.ipynb` | [EDA run at59tobn](https://wandb.ai/rashaq/nyc_airbnb/runs/at59tobn) |
| `clean_sample.csv` (`clean_sample`) with `reference` alias | `src/basic_cleaning/` | [run ni36p8tt](https://wandb.ai/rashaq/nyc_airbnb/runs/ni36p8tt) → v0 `reference` |
| Data checks pass | `src/data_check/` | [run 86k5s0o6](https://wandb.ai/rashaq/nyc_airbnb/runs/86k5s0o6) |
| `trainval_data.csv` / `test_data.csv` | `components/train_val_test_split/` | [run 7iht7rx7](https://wandb.ai/rashaq/nyc_airbnb/runs/7iht7rx7) |
| `random_forest_export` (`model_export`) | `src/train_random_forest/run.py` | [baseline cc4grcqs](https://wandb.ai/rashaq/nyc_airbnb/runs/cc4grcqs) |
| Hyperparameter search | `config.yaml`, README command | 15 grid runs → v1–v15; `evidence/model-comparison.csv` |
| Best model tagged `prod` | `evidence/model-selection.json` | v12 from [kyp2v573](https://wandb.ai/rashaq/nyc_airbnb/runs/kyp2v573), validation MAE 33.804 |
| Test-set evaluation | `evidence/test-evaluation.json` | [erqqcshu](https://wandb.ai/rashaq/nyc_airbnb/runs/erqqcshu): MAE 33.288, R² 0.581 |
| Pipeline lineage | `evidence/lineage.json` | [v12 lineage](https://wandb.ai/rashaq/nyc_airbnb/artifacts/model_export/random_forest_export/v12/lineage) |
| Release 1.0.0 | GitHub release 1.0.0 | Annotated tag `1.0.0` |
| sample2 fails on 1.0.0 | `evidence/sample2-release-1.0.0-failure.log` | [cfh1tlni](https://wandb.ai/rashaq/nyc_airbnb/runs/cfh1tlni): `test_proper_boundaries` failed, exit 1, no split/training |
| Geographic fix, release 1.0.1 | `src/basic_cleaning/run.py` | Annotated tag `1.0.1` (1.0.0 unchanged) |
| sample2 succeeds on 1.0.1 | `evidence/sample2-release-1.0.1-success.log`, `evidence/sample2-release-runs.json` | [2i6t352d](https://wandb.ai/rashaq/nyc_airbnb/runs/2i6t352d) 6 passed → [iqzp9fb8](https://wandb.ai/rashaq/nyc_airbnb/runs/iqzp9fb8) `random_forest_export:v16` |
| Local regression tests | `tests/`, `pytest.ini`, `requirements-test.txt` | 19 tests pass |

`prod` remains on `random_forest_export:v12` and `reference` remains on `clean_sample.csv:v0`.
The sample2 model (`v16`) is new-data evidence and was not promoted.

## Reproduce

```bash
python -m pip install -r requirements-test.txt
MLFLOW_DISABLE_TELEMETRY=true MPLBACKEND=Agg python -m pytest -q
```

To run the live pipeline, authenticate interactively with `wandb login` (never write an API key
into a file), then run `mlflow run .` or one of the release commands in `README.md`.

# Submission status: W&B evidence public; releases pending

The W&B evidence is complete and public. The rubric also requires a public source
repository with releases and a release-linked sample2 failure and recovery. Those items
are still pending; they are described below, not simulated.

## Ready and included

| Requirement | Location | Evidence |
|---|---|---|
| Starter-contract components and orchestration | `main.py`, `MLproject`, `config.yaml`, `src/`, `components/` | Artifact names, types and aliases match the official starter |
| Cleaning, without the geographic correction (intended initial release) | `src/basic_cleaning/` | Price limits 10–350 inclusive; dates parsed |
| Data checks | `src/data_check/test_data.py` | Row-count, price range, column, neighborhood, boundary and KL checks |
| Training and model export | `src/train_random_forest/run.py` | Exports `random_forest_export` |
| EDA at repository root | `EDA.ipynb` | Executed notebook that fetches `sample.csv:latest` from W&B |
| Local regression tests | `tests/`, `pytest.ini`, `requirements-test.txt` | 18 tests pass |
| Model comparison and selection | `evidence/model-comparison.csv`, `evidence/model-selection.json` | 15 grid jobs plus the baseline; lowest validation MAE selected |
| Held-out evaluation | `evidence/test-evaluation.json` | `random_forest_export:v12` (`prod`): test MAE 33.28832112724478, R² 0.580844393246321 |
| Artifact lineage | `evidence/lineage.json`, `evidence/wandb-public-inventory.json` | Producer and consumer runs for every artifact version, read anonymously |
| Public W&B project | `evidence/wandb-anonymous-page-check.json` | Logged-out browser renders the project, Runs, Artifacts, run, artifact and lineage pages |

The W&B project [rashaq/nyc_airbnb](https://wandb.ai/rashaq/nyc_airbnb) is **public**, and a
logged-out visitor can open:

- [Runs](https://wandb.ai/rashaq/nyc_airbnb/table) (23 runs)
- [Artifacts](https://wandb.ai/rashaq/nyc_airbnb/artifacts):
  - `sample.csv:v0`
  - `clean_sample.csv:v0` (`reference`)
  - `trainval_data.csv:v0`
  - `test_data.csv:v0`
  - `random_forest_export:v0`–`v15`, with `prod` on
    [`v12`](https://wandb.ai/rashaq/nyc_airbnb/artifacts/model_export/random_forest_export/v12/lineage)

## Pending items

### 1. Public source repository and releases — not yet created

- **Location:** README "Recovery status" section (URL not filled in yet)
- **Status:** No public repository URL, no annotated `1.0.0` tag and no `1.0.1` tag exist yet.
  The intended destination needs owner confirmation and GitHub authorization before publishing.
- **Resolution:** Push this project, excluding secrets and environments, to a public repository.
  Tag the current code as annotated `1.0.0` and create the GitHub release.

### 2. sample2 failure and recovery — offline evidence only

- **Location:** `tests/test_sample_validation.py`, `src/basic_cleaning/run.py`
- **Status:** Offline tests show sample1 passing. sample2 has 48,895 raw rows and 46,428
  cleaned rows, and it fails `test_proper_boundaries` because one row is outside NYC.
  The required **released** runs have not been performed.
- **Resolution:**
  1. Run the released `1.0.0` against `sample2.csv` and record the real boundary failure.
     Training must not continue.
  2. Add the inclusive filter to `src/basic_cleaning/run.py`: longitude −74.25 to −73.50,
     latitude 40.5 to 41.2. Update the sample2 test to expect a pass.
  3. Release annotated `1.0.1`, without moving `1.0.0`, and rerun it on sample2 so it
     succeeds and produces a new model.

### 3. README / student-note URLs — pending items 1–2

The public W&B URLs are already in the README. Once the repository, both releases and
the sample2 runs exist, add their links.

## Reproduce the validated local work

```bash
python -m pip install -r requirements-test.txt
MLFLOW_DISABLE_TELEMETRY=true MPLBACKEND=Agg python -m pytest -q
```

To run the live pipeline, authenticate in the terminal with `wandb login`. Never place an
API key in a file, then run `mlflow run .` as described in `README.md`.

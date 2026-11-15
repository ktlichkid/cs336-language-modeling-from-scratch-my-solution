# CS336 Scaling Laws — DGX Spark Local Backend

This backend preserves the course training model, six public API routes, and dashboard, replacing cloud training with a single-user PostgreSQL queue and single-GPU FIFO scheduling. Training runs on the local GPU, with results recorded both locally and in your own W&B workspace.

- [Original assignment](cs336_assignment3_scaling.pdf)

## Installation and Initialization

Requirements: Python 3.12+, PostgreSQL, and a working GB10 CUDA/JAX environment.

```bash
uv sync --extra server --extra train --extra data
cp .env.example .env  # Do not overwrite an existing .env file.
```

Configure the database connection, local `A3_API_KEY`, and your own `WANDB_ENTITY` and `WANDB_PROJECT` in `.env`. Set up credentials with `wandb login`; do not commit secrets. On Linux, if a PostgreSQL role matching your OS username is configured for peer authentication, you can use:

```dotenv
DATABASE_URL_DEV=postgresql+psycopg:///cs336_scaling_local
TEST_DATABASE_URL=postgresql+psycopg:///postgres
```

```bash
uv run --no-sync spark-init-user --user local
```

Initialization creates an empty schema or adds the required local execution columns to an existing database, preserving historical tables and artifacts. Stop services and back up the database before upgrading. After installation, use `uv run --no-sync` to avoid removing training dependencies when running commands from another terminal.

## Start a Fresh Budgeted Study

Preserve the existing database and artifacts. Stop API/dispatcher processes, then create a separate database:

```bash
createdb cs336_scaling_study
```

Update your existing `.env` (keep its API key and W&B credentials):

```dotenv
DATABASE_URL_DEV=postgresql+psycopg:///cs336_scaling_study
OUTPUT_DIR=output/study
DATA_MANIFEST=data/local/study/manifest.json
```

Run `uv run --no-sync spark-init-user --user local` before preparing data. Existing databases with historical experiments cannot start a fresh five-phase ledger. Do not reset or delete historical records to bypass limits.

## Data Preparation and Manifest Setup

As in the original assignment, download raw Parquet text from `mlfoundations/dclm-baseline-1.0-parquet`, tokenize it with `NousResearch/Llama-2-7b-hf` using `add_special_tokens=False`, append EOS to each document, and save `uint16` token arrays. Source files use the assignment's seed-67 ordering. Neither the API nor the dispatcher needs to be running:

```bash
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
uv run --no-sync spark-prepare-data \
  --destination data/local/study \
  --train-tokens 2010120192
```

The original script is also available as `uv run --no-sync python scripts/1_download_tokenized_data.py` with the same arguments. Both revisions default to `main`, as in the assignment; no commit lookup is required. The manifest records the resolved commits automatically. To reproduce or extend an existing dataset, pass its recorded versions with the optional `--dataset-revision` and `--tokenizer-revision` flags.

The local adaptation reads documents incrementally and stops at the requested size instead of using Modal to prepare the assignment's full 500B-token corpus. It retains the local document-hash split for validation and the independent final holdout, so its output is not token-for-token identical to the assignment's full document shuffle. Previously prepared manifests remain usable; generate a new directory when adopting the restored source-file ordering.

You can also import the `text` column from local Parquet files using `--source-files /abs/source.parquet ...`. The destination directory must not already exist. Insufficient source data causes a failure rather than automatic repetition. Preparation requires the initialized study database and counts downloads, tokenization, and cleanup against its phase budget.

### Generate the manifest

Run the preparation command above from the project root and wait for it to finish. It generates the token shards and **writes `manifest.json` automatically only after all three splits reach their targets**. No separate manifest command or manual JSON editing is needed. On success, it prints the absolute manifest path.

```text
data/local/study/
├── train-*.npy
├── validation-*.npy
├── final_holdout-*.npy
└── manifest.json
```

For the example command, the targets are 16,777,216 training tokens, 262,144 validation tokens, and 1,048,576 final holdout tokens. Each split also stores one extra next-token label boundary token. The manifest records the resolved source/tokenizer versions, vocabulary, relative shard paths, token counts, and checksums.

The tokenizer files and complete source Parquet shards are downloaded into the Hugging Face cache (`HF_HUB_CACHE`, or `$HF_HOME/hub`; normally `~/.cache/huggingface/hub`). Model weights are not downloaded. The generated token arrays total about 34.5 MiB, but source downloads can be much larger because preparation scans documents until the validation and holdout targets are also filled.

### Configure the backend

Add or update this entry in your existing `.env`:

```dotenv
DATA_MANIFEST=data/local/study/manifest.json
```

An absolute path, such as the one printed by the command, also works. This setting must point to the generated JSON file, not the directory or a Parquet file. Restart the API and dispatcher after changing it. If `DATA_MANIFEST` is already exported in your shell, update that value too; it takes precedence over `.env`.


## Startup and Exploration

Run the following in two terminals, both from the project root:

```bash
# API and dashboard: http://127.0.0.1:8000/dashboard
uv run --no-sync fastapi run cs336_scaling/app.py --host 127.0.0.1
```

```bash
uv run --no-sync dispatcher
# To execute at most one task: uv run --no-sync dispatcher --once
```

Submit configurations through `/docs`, the dashboard, or the [example notebook](client_example.ipynb). Use `configs/spark-small.json` as a small starting point, and benchmark throughput before choosing the token count for a full experiment. Duplicate submissions with the same configuration, data, and execution policy return 409; failed experiment records are retained. `/budget` preserves the reservation and refund semantics for exploration training time.

## Final Training and Independent Evaluation

First save the configuration and predicted loss through `/final_submission`; this only records the prediction. Wait for the ordinary queue to drain, stop the persistent dispatcher, and run:

```bash
uv run --no-sync dispatcher --final --once
```

This command snapshots the current prediction, trains separately, and evaluates an independent holdout set of 2²⁰ tokens without charging the exploration budget. Results are stored in the database experiment context and in `output/local/<experiment_id>/<run_id>/settled.json`. All managed operations record reserved and actual wall time; only exploration and final have cumulative phase caps.

## Verification

Tests create only isolated `cs336_scaling_test_*` databases. The test database role requires CREATEDB privileges:

```bash
TEST_DATABASE_URL=postgresql+psycopg:///postgres \
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' \
  uv run --no-sync pytest -q
RUN_GPU_SMOKE=1 uv run --no-sync pytest tests/test_gpu_smoke.py -q
```

The GPU tests cover exploration and final runs separately, using small models, a real GB10 GPU, and W&B offline mode. Verify online project permissions separately with your own credentials.


## Phase Budgets and Timing

| Phase | End-to-end cap |
|---|---:|
| preparation | No cumulative cap |
| exploration | 8 hours |
| final | 36 hours |

There is no cumulative cap across all phases. Preparation retain timing records without cumulative limits. Their `total_seconds` and `remaining_seconds`, and the aggregate limits, are JSON `null` (unlimited). Queued operations reserve wall time; completed and failed operations settle actual wall time. Each operation belongs to one phase. `/budget` retains the original exploration training-time summary; `/budget?scope=stages` returns the independent phase wall ledger. These constraints are checked separately, not added together.

The Preparation phase was added because it's not clear how fast this model can train on DGX spark, so please use this phase to gain a rough idea of the speed. Don't abuse it.

`POST /submit` defaults to exploration. Pass `?phase=preparation` for calibration or `?phase=robustness` for post-final seed checks. Robustness requires a successful final run. `?phase=contingency&failed_experiment_id=ID&reason=...` retries the same configuration and frozen data from an owned failed experiment. It does not provide additional free exploration. Client helpers accept the same keyword arguments; the dashboard includes phase controls and the wall ledger.

Training reserves `max_runtime_seconds + STARTUP_ALLOWANCE_SECONDS + 10` seconds. The default startup allowance is 600 seconds; requests must leave room for compilation, final holdout evaluation, W&B finish, and cleanup. Thus a final training loop cannot reserve the full 115,200 seconds. The supervisor starts termination ten seconds before the wall reservation expires. Any unavoidable overrun is recorded without clipping and blocks further overspending.

Data preparation runs immediately under the same resource lock, with `--max-wall-seconds 3600` by default (including cleanup). To retry a failed data operation in contingency, use its printed operation ID with `--contingency-from ID` and a new destination, preserving all other data options. A failed final run can be retried with `dispatcher --final --once --contingency-from EXPERIMENT_ID`; this preserves the original prediction snapshot. Startup after an interruption conservatively charges the full reservation; it never resumes workers or silently refunds failed work.

Generate new study data using the command above; existing Hugging Face downloads may be reused from cache. Existing token data and the old database remain preserved, but their unmeasured preparation costs are not imported as zero-cost new work. Calibration, experiment selection, fitting, uncertainty analysis, and report writing remain your responsibility. The example configuration is a smoke-test starting point, not a complete experiment matrix.


## Local REST API Extensions

These are optional query parameters on the assignment's existing routes, not additional URL paths. The six original routes keep their default behavior. Each request requires an `X-API-Key` header matching a user in the API's current database. The examples below assume initialized study tables, prepared data, and an API and dispatcher connected to the same database. All response numbers are illustrative, not measured results.

Common setup, from the project root:

```python
import json
import os
from copy import deepcopy
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv(".env")  # Run from the project root.
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
headers = {"X-API-Key": os.environ["A3_API_KEY"]}
training_config = json.loads(Path("configs/spark-small.json").read_text())
```

### POST /submit — phase selection and failed-run retries

Queue a training experiment in a specific phase. The JSON body remains the original `TrainingConfig`; put the following additions in the URL query (`requests`' `params`), not inside the JSON body.

| Query parameter | Type / default | Meaning |
|---|---|---|
| `phase` | string; `exploration` | One of `preparation`, `exploration`, `robustness`, or `contingency`. `final` is not accepted here. |
| `failed_experiment_id` | optional integer | Required for contingency; identifies an owned failed, non-final training experiment. |
| `reason` | optional string | Required and nonempty for contingency; describes why the original failed experiment is being retried. |

Preparation submits calibration **training**, not downloads or tokenization; use `spark-prepare-data` for data preparation. Robustness requires a completed final run. Contingency requires exactly the failed experiment's training configuration and inherits its frozen data/evaluation context; it is not a way to submit a new model or token count. These three phases have no cumulative budget cap; single-operation timeouts and memory protection still apply. Exploration retains both its training-time budget and its phase wall-time cap.

The response has the original fields:

- `experiment_id`: integer ID of the queued training experiment.
- `budget_summary`: `used_seconds`, `remaining_seconds`, and `total_budget_seconds` for **exploration training**, even when another phase was submitted. It is not the submitted phase's wall ledger; query `/budget?scope=stages` for that.

For a calibration run, with initially empty exploration usage:

```python
response = requests.post(
    f"{API_BASE_URL}/submit",
    headers=headers,
    params={"phase": "preparation"},
    json=training_config,
    timeout=(3, 30),
)
response.raise_for_status()
response.json()
# {'experiment_id': 1,
#  'budget_summary': {'used_seconds': 0.0,
#                     'remaining_seconds': 28800.0,
#                     'total_budget_seconds': 28800.0}}
```

For a seed check **after a successful final run**, choose your intended configuration and change the seed:

```python
robustness_config = deepcopy(training_config)
robustness_config["model_seed"] += 1
response = requests.post(
    f"{API_BASE_URL}/submit", headers=headers,
    params={"phase": "robustness"},
    json=robustness_config, timeout=(3, 30),
)
response.raise_for_status()
robustness_id = response.json()["experiment_id"]
```

For a failed non-final run, fix the cause first, then submit its original configuration:

```python
failed_id = 7  # Replace with your own failed, non-final training experiment ID.
response = requests.get(
    f"{API_BASE_URL}/experiment/{failed_id}", headers=headers, timeout=(3, 30),
)
response.raise_for_status()
failed = response.json()
assert failed["status"]["status_type"] == "failed"
response = requests.post(
    f"{API_BASE_URL}/submit", headers=headers,
    params={"phase": "contingency", "failed_experiment_id": failed_id,
            "reason": "Fixed the failed run's environment; retrying the original configuration."},
    json=failed["training_config"], timeout=(3, 30),
)
response.raise_for_status()
response.json()
```

Errors: `400` for an invalid phase, unmet stage prerequisites, a mismatched retry configuration, insufficient budget, or missing/invalid prepared data; `409` for an existing submission identity; `422` for invalid configuration or parameter types. Missing or invalid keys return `401`. Duplicate failures are not automatically retried.

### GET /experiments — phase filtering

List the authenticated user's experiments in one phase. Query parameter `phase` is a string, defaulting to `exploration`; supported phase names are `preparation`, `exploration`, `final`, `robustness`, and `contingency`. This is a filter, not a request to execute a phase. The current implementation returns an empty list for an unrecognized phase name.

The response remains a JSON array, ordered by queue time and ID. Each entry contains `experiment_id`, `training_config`, and `status`, with the original `queued`, `running`, `completed`, or `failed` status shapes. No matching records return `[]`. A final retry charged to contingency appears under `phase=contingency`.

```python
response = requests.get(
    f"{API_BASE_URL}/experiments", headers=headers,
    params={"phase": "robustness"}, timeout=(3, 30),
)
response.raise_for_status()
response.json()
# []  # No experiments in this phase yet.
# Once submitted: [{'experiment_id': 2, 'training_config': {...},
#                   'status': {'status_type': 'queued', 'queued_at': '...'}}]

# Poll any returned ID using the original detail endpoint:
# requests.get(f"{API_BASE_URL}/experiment/{robustness_id}",
#              headers=headers, timeout=(3, 30)).json()
```

### GET /budget — stage wall-time summary

Query parameter `scope` accepts `exploration` (the default) or `stages`. Omitting it, or using `scope=exploration`, returns the original three-field exploration training budget. Use `scope=stages` for the **database-wide** wall ledger; the backend is designed for one local user per database.

Response fields for `scope=stages`:

| Field | Meaning |
|---|---|
| `phases` | Object containing `preparation`, `exploration`, `final`, `robustness`, and `contingency`. |
| `phases.<phase>.total_seconds` | Cumulative wall limit: 28,800 for exploration, 115,200 for final; `null` for the other phases. |
| `phases.<phase>.used_seconds` | Settled wall time, including failed operations; excludes queued/active reservations. |
| `phases.<phase>.reserved_seconds` | Full wall reservation for queued/running operations awaiting settlement. |
| `phases.<phase>.remaining_seconds` | Limit minus settled time and reservations, floored at zero; `null` when uncapped. |
| top-level `used_seconds`, `reserved_seconds` | Sums of the corresponding values across all phases. |
| top-level `total_seconds`, `remaining_seconds` | Always `null`: there is no all-phase cumulative cap. |

Wall time includes startup, compilation, data handling, training, evaluation, and cleanup. On normal settlement, unused reservations are returned; interrupted operations whose timing cannot be recovered are conservatively charged their reservations. This ledger and the original training budget are independent constraints and must not be added together. `null` means no cumulative cap, not zero remaining time. The operation still has a finite timeout.

```python
response = requests.get(
    f"{API_BASE_URL}/budget", headers=headers,
    params={"scope": "stages"}, timeout=(3, 30),
)
response.raise_for_status()
response.json()
```

Example JSON response before any operations:

```json
{
  "phases": {
    "preparation": {
      "total_seconds": null,
      "used_seconds": 0.0,
      "reserved_seconds": 0.0,
      "remaining_seconds": null
    },
    "exploration": {
      "total_seconds": 28800.0,
      "used_seconds": 0.0,
      "reserved_seconds": 0.0,
      "remaining_seconds": 28800.0
    },
    "final": {
      "total_seconds": 129600.0,
      "used_seconds": 0.0,
      "reserved_seconds": 0.0,
      "remaining_seconds": 129600.0
    },
    "robustness": {
      "total_seconds": null,
      "used_seconds": 0.0,
      "reserved_seconds": 0.0,
      "remaining_seconds": null
    },
    "contingency": {
      "total_seconds": null,
      "used_seconds": 0.0,
      "reserved_seconds": 0.0,
      "remaining_seconds": null
    }
  },
  "total_seconds": null,
  "remaining_seconds": null,
  "used_seconds": 0.0,
  "reserved_seconds": 0.0
}
```

An invalid `scope` returns `400`, as does a legacy database without initialized study accounting. Missing or invalid keys return `401`.

### Existing final-submission API and separate execution

`POST /final_submission` still accepts `training_config` and `predicted_final_loss`, and `GET /final_submission` still retrieves them. Saving a prediction does not start training or charge exploration. Wait for the queue to drain, stop the persistent dispatcher, and execute `dispatcher --final --once`. A failed final run uses `dispatcher --final --once --contingency-from EXPERIMENT_ID`, preserving its original prediction snapshot. These are CLI operations, not REST endpoints. Detailed holdout loss and timing remain in the run's `settled.json`; the experiment-detail API retains its original response fields.

The Python client exposes the same extensions through `submit_experiment(..., phase=..., failed_experiment_id=..., reason=...)`, `list_experiments(phase=...)`, and `get_stage_budgets()`. The REST descriptions above are the wire-level contract.

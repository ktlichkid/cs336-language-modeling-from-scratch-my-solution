import os

import requests
from pydantic import JsonValue, TypeAdapter

from cs336_scaling.schemas import (
    BudgetSummary,
    ExperimentResponse,
    FinalSubmissionRequest,
    FinalSubmissionResponse,
    SubmitResponse,
)
from cs336_scaling.training.training_config import TrainingConfig

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("A3_API_KEY", "")


def _api_headers() -> dict[str, str]:
    if not API_KEY:
        raise ValueError("A3_API_KEY must be set")
    return {"X-API-Key": API_KEY}


def _request_json[T](response: requests.Response, response_type: type[T]) -> T:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"{exc}\n{response.text}") from exc
    return TypeAdapter(response_type).validate_python(
        None if not response.content else response.json()
    )


def get_stage_budgets() -> dict:
    response = requests.get(
        f"{API_BASE_URL}/budget",
        headers=_api_headers(),
        params={"scope": "stages"},
        timeout=(3, 30),
    )
    return _request_json(response, dict)


def get_budget() -> BudgetSummary:
    response = requests.get(
        f"{API_BASE_URL}/budget",
        headers=_api_headers(),
        timeout=(3, 30),
    )
    return _request_json(response, BudgetSummary)


def submit_experiment(
    training_config: TrainingConfig | JsonValue,
    *,
    phase="exploration",
    failed_experiment_id=None,
    reason=None,
) -> SubmitResponse:
    response = requests.post(
        f"{API_BASE_URL}/submit",
        headers=_api_headers(),
        timeout=(3, 30),
        json=TrainingConfig.model_validate(training_config).model_dump(mode="json"),
        params={
            "phase": phase,
            "failed_experiment_id": failed_experiment_id,
            "reason": reason,
        },
    )
    return _request_json(response, SubmitResponse)


def list_experiments(*, phase="exploration") -> list[ExperimentResponse]:
    response = requests.get(
        f"{API_BASE_URL}/experiments",
        params={"phase": phase},
        headers=_api_headers(),
        timeout=(3, 30),
    )
    return _request_json(response, list[ExperimentResponse])


def get_experiment(experiment_id: int) -> ExperimentResponse:
    response = requests.get(
        f"{API_BASE_URL}/experiment/{experiment_id}",
        headers=_api_headers(),
        timeout=(3, 30),
    )
    return _request_json(response, ExperimentResponse)


def save_final_submission(
    training_config: TrainingConfig | JsonValue,
    predicted_final_loss: float,
) -> FinalSubmissionResponse:
    submission = FinalSubmissionRequest(
        training_config=TrainingConfig.model_validate(training_config).model_dump(
            mode="json"
        ),
        predicted_final_loss=predicted_final_loss,
    )
    response = requests.post(
        f"{API_BASE_URL}/final_submission",
        headers=_api_headers(),
        timeout=(3, 30),
        json=submission.model_dump(mode="json"),
    )
    return _request_json(response, FinalSubmissionResponse)


def save_final_submission_json(
    submission: FinalSubmissionRequest | JsonValue,
) -> FinalSubmissionResponse:
    response = requests.post(
        f"{API_BASE_URL}/final_submission",
        headers=_api_headers(),
        timeout=(3, 30),
        json=FinalSubmissionRequest.model_validate(submission).model_dump(mode="json"),
    )
    return _request_json(response, FinalSubmissionResponse)


def get_final_submission() -> FinalSubmissionResponse | None:
    response = requests.get(
        f"{API_BASE_URL}/final_submission",
        headers=_api_headers(),
        timeout=(3, 30),
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"{exc}\n{response.text}") from exc
    return TypeAdapter(FinalSubmissionResponse | None).validate_python(
        None if not response.content else response.json()
    )

import datetime as dt
from typing import Annotated, Literal, TYPE_CHECKING

from pydantic import Field

from cs336_scaling.schemas.base import FrozenForbidExtraModel
from cs336_scaling.training.training_config import TrainingConfig


class QueuedExperimentStatus(FrozenForbidExtraModel):
    queued_at: dt.datetime
    status_type: Literal["queued"] = "queued"


class RunningExperimentStatus(FrozenForbidExtraModel):
    queued_at: dt.datetime
    dispatched_at: dt.datetime
    run_id: str
    val_losses: list[float] = Field(default_factory=list)
    status_type: Literal["running"] = "running"


class CompletedExperimentStatus(FrozenForbidExtraModel):
    queued_at: dt.datetime
    dispatched_at: dt.datetime
    run_id: str
    used_runtime_seconds: float
    val_losses: list[float]
    completed_at: dt.datetime
    status_type: Literal["completed"] = "completed"


class TimeoutReason(FrozenForbidExtraModel):
    partial_val_losses: list[float]
    reason: Literal["timeout"] = "timeout"


class UnexpectedReason(FrozenForbidExtraModel):
    failure: str
    reason: Literal["unexpected"] = "unexpected"


type FailReason = Annotated[
    TimeoutReason | UnexpectedReason,
    Field(discriminator="reason"),
]


class FailedExperimentStatus(FrozenForbidExtraModel):
    queued_at: dt.datetime
    dispatched_at: dt.datetime
    run_id: str
    used_runtime_seconds: float
    reason: FailReason
    failed_at: dt.datetime
    status_type: Literal["failed"] = "failed"


type ExperimentStatus = Annotated[
    QueuedExperimentStatus
    | RunningExperimentStatus
    | CompletedExperimentStatus
    | FailedExperimentStatus,
    Field(discriminator="status_type"),
]

if TYPE_CHECKING:
    from cs336_scaling.db.tables import ExperimentTable


class BudgetSummary(FrozenForbidExtraModel):
    used_seconds: float
    remaining_seconds: float
    total_budget_seconds: float


class SubmitResponse(FrozenForbidExtraModel):
    experiment_id: int
    budget_summary: BudgetSummary


class ExperimentResponse(FrozenForbidExtraModel):
    experiment_id: int
    training_config: TrainingConfig
    status: ExperimentStatus

    @classmethod
    def from_experiment(cls, experiment: "ExperimentTable") -> "ExperimentResponse":
        return cls(
            experiment_id=experiment.id,
            status=experiment.status,
            training_config=experiment.training_config,
        )


class FinalSubmissionRequest(FrozenForbidExtraModel):
    training_config: TrainingConfig
    predicted_final_loss: float = Field(gt=0.0)


class FinalSubmissionResponse(FrozenForbidExtraModel):
    training_config: TrainingConfig
    predicted_final_loss: float
    submitted_at: dt.datetime

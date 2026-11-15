from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from cs336_scaling.auth import CurrentUserDep
from cs336_scaling.budget import compute_user_budget_summary
from cs336_scaling.config import utc_now
from cs336_scaling.db import SessionDep
from cs336_scaling.db.tables import (
    ExperimentTable,
    FinalSubmissionTable,
)
from cs336_scaling.schemas import (
    BudgetSummary,
    ExperimentResponse,
    FinalSubmissionRequest,
    FinalSubmissionResponse,
    SubmitResponse,
)
from cs336_scaling.training.training_config import TrainingConfig

router = APIRouter()


@router.post("/submit", response_model=SubmitResponse)
def submit_experiment(
    training_config: TrainingConfig,
    current_user: CurrentUserDep,
    session: SessionDep,
    phase: str = "exploration",
    failed_experiment_id: int | None = None,
    reason: str | None = None,
) -> SubmitResponse:
    from cs336_scaling.experiment_state import enqueue

    try:
        with session.begin():
            experiment = enqueue(
                session,
                training_config,
                current_user.sunet_id,
                phase,
                failed_experiment_id,
                reason,
            )
            budget_summary = compute_user_budget_summary(session, current_user.sunet_id)
    except (ValueError, OSError) as exc:
        raise HTTPException(
            status_code=getattr(exc, "status", 400), detail=str(exc)
        ) from exc
    return SubmitResponse(experiment_id=experiment.id, budget_summary=budget_summary)


@router.get("/experiments", response_model=list[ExperimentResponse])
def list_experiments(
    current_user: CurrentUserDep,
    session: SessionDep,
    phase: str = "exploration",
) -> list[ExperimentResponse]:
    return [
        ExperimentResponse.from_experiment(experiment)
        for experiment in session.scalars(
            select(ExperimentTable)
            .where(
                ExperimentTable.user_sunet_id == current_user.sunet_id,
                ExperimentTable.phase == phase,
            )
            .order_by(ExperimentTable.queued_at, ExperimentTable.id)
        )
    ]


@router.get("/experiment/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(
    experiment_id: int,
    current_user: CurrentUserDep,
    session: SessionDep,
) -> ExperimentResponse:
    experiment = session.scalar(
        select(ExperimentTable).where(
            ExperimentTable.id == experiment_id,
            ExperimentTable.user_sunet_id == current_user.sunet_id,
        )
    )
    if experiment is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found")
    return ExperimentResponse.from_experiment(experiment)


@router.get("/budget", response_model=BudgetSummary | dict)
def get_budget(
    current_user: CurrentUserDep,
    session: SessionDep,
    scope: str = "exploration",
) -> BudgetSummary | dict:
    if scope == "stages":
        from cs336_scaling.budget import phase_budget_summary

        try:
            return phase_budget_summary(session)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if scope != "exploration":
        raise HTTPException(status_code=400, detail="invalid budget scope")
    return compute_user_budget_summary(
        session=session,
        user_sunet_id=current_user.sunet_id,
    )


@router.get("/final_submission", response_model=FinalSubmissionResponse | None)
def get_final_submission(
    current_user: CurrentUserDep,
    session: SessionDep,
) -> FinalSubmissionResponse | None:
    submission = session.scalar(
        select(FinalSubmissionTable).where(
            FinalSubmissionTable.user_sunet_id == current_user.sunet_id
        )
    )
    if submission is None:
        return None
    return FinalSubmissionResponse(
        training_config=submission.training_config,
        predicted_final_loss=submission.predicted_final_loss,
        submitted_at=submission.submitted_at,
    )


@router.post("/final_submission", response_model=FinalSubmissionResponse)
def save_final_submission(
    submission: FinalSubmissionRequest,
    current_user: CurrentUserDep,
    session: SessionDep,
) -> FinalSubmissionResponse:
    now = utc_now()
    with session.begin():
        from cs336_scaling.budget import lock_budget

        lock_budget(session)
        session.execute(
            insert(FinalSubmissionTable)
            .values(
                user_sunet_id=current_user.sunet_id,
                training_config=submission.training_config,
                predicted_final_loss=submission.predicted_final_loss,
                submitted_at=now,
            )
            .on_conflict_do_update(
                index_elements=[FinalSubmissionTable.user_sunet_id],
                set_={
                    "training_config": submission.training_config,
                    "predicted_final_loss": submission.predicted_final_loss,
                    "submitted_at": now,
                },
            )
        )
    return FinalSubmissionResponse(
        training_config=submission.training_config,
        predicted_final_loss=submission.predicted_final_loss,
        submitted_at=now,
    )

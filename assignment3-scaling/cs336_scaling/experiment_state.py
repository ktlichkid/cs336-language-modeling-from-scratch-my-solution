import datetime as dt
import math
from cs336_scaling.config import utc_now

from cs336_scaling.db.tables import EventLogTable, ExperimentTable
from cs336_scaling.schemas.event import CompleteEvent, DispatchedEvent, FailedEvent
from cs336_scaling.schemas.experiment import (
    CompletedExperimentStatus,
    FailedExperimentStatus,
    FailReason,
    QueuedExperimentStatus,
    RunningExperimentStatus,
    TimeoutReason,
    UnexpectedReason,
)


def mark_experiment_running(
    experiment: ExperimentTable,
    *,
    dispatched_at: dt.datetime,
    run_id: str,
) -> EventLogTable:
    match experiment.status:
        case QueuedExperimentStatus(queued_at=queued_at):
            experiment.status = RunningExperimentStatus(
                queued_at=queued_at,
                dispatched_at=dispatched_at,
                run_id=run_id,
                val_losses=[],
            )
        case _:
            raise ValueError("experiment must be queued before dispatch")

    return EventLogTable(
        experiment_id=experiment.id,
        event_type=DispatchedEvent(run_id=run_id),
        created_at=dispatched_at,
    )


def mark_experiment_completed(
    experiment: ExperimentTable,
    *,
    completed_at: dt.datetime,
    used_runtime_seconds: float,
    val_losses: list[float],
) -> EventLogTable:
    match experiment.status:
        case RunningExperimentStatus(
            queued_at=queued_at,
            dispatched_at=dispatched_at,
            run_id=run_id,
        ):
            experiment.status = CompletedExperimentStatus(
                queued_at=queued_at,
                dispatched_at=dispatched_at,
                run_id=run_id,
                used_runtime_seconds=used_runtime_seconds,
                val_losses=val_losses,
                completed_at=completed_at,
            )
        case _:
            raise ValueError("experiment must be running before completion")

    return EventLogTable(
        experiment_id=experiment.id,
        event_type=CompleteEvent(),
        created_at=completed_at,
    )


def mark_experiment_failed(
    experiment: ExperimentTable,
    *,
    failed_at: dt.datetime,
    used_runtime_seconds: float,
    reason: FailReason,
) -> EventLogTable:
    match experiment.status:
        case RunningExperimentStatus(
            queued_at=queued_at,
            dispatched_at=dispatched_at,
            run_id=run_id,
        ):
            experiment.status = FailedExperimentStatus(
                queued_at=queued_at,
                dispatched_at=dispatched_at,
                run_id=run_id,
                used_runtime_seconds=used_runtime_seconds,
                failed_at=failed_at,
                reason=reason,
            )
        case _:
            raise ValueError("experiment must be running before failure")

    return EventLogTable(
        experiment_id=experiment.id,
        event_type=FailedEvent(reason=reason),
        created_at=failed_at,
    )


def execution_context(config, *, final=False):
    from cs336_scaling.config import settings_from_env
    from cs336_scaling.tokenized_data import TokenData

    settings = settings_from_env()
    if settings.data_manifest is None:
        raise ValueError("DATA_MANIFEST must point to prepared token data")
    data = TokenData(settings.data_manifest)
    data.require("train", config.total_train_tokens)
    data.require("validation", config.n_val_tokens)
    if final:
        data.require("final_holdout", 2**20)
    if data.manifest.vocab_size != config.architecture_config.vocab_size:
        raise ValueError("model vocabulary does not match manifest")
    return {
        "manifest": str(settings.data_manifest.resolve()),
        "manifest_hash": data.manifest.identity,
        "phase": "final" if final else "exploration",
        "attention_backend": "flash_hog",
        "validation_tokens": config.n_val_tokens,
        "final_validation_tokens": 2**20,
        "steps_per_block": settings.train_steps_per_block,
    }


class SubmissionError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def enqueue(
    session, config, user, phase="exploration", failed_experiment_id=None, reason=None
):
    from sqlalchemy import select
    from cs336_scaling.budget import lock_budget, compute_user_budget_summary
    from cs336_scaling.schemas.event import QueueEvent
    from cs336_scaling.stable_hash import stable_json_hash

    lock_budget(session)
    if phase not in {"preparation", "exploration", "robustness", "contingency"}:
        raise SubmissionError("invalid submission phase")
    if phase == "robustness" and not session.scalar(
        select(ExperimentTable.id).where(
            ExperimentTable.context["phase"].astext == "final",
            ExperimentTable.status["status_type"].astext == "completed",
        )
    ):
        raise SubmissionError("robustness requires a completed final run")
    if phase == "contingency":
        source = (
            session.get(ExperimentTable, failed_experiment_id)
            if failed_experiment_id
            else None
        )
        if (
            not source
            or source.user_sunet_id != user
            or source.status.status_type != "failed"
            or not reason
        ):
            raise SubmissionError(
                "contingency requires an owned failed experiment and reason"
            )
        if source.training_config != config or source.context.get("phase") == "final":
            raise SubmissionError(
                "contingency must reuse failed config; final failures use dispatcher --final"
            )
        context = {
            k: v
            for k, v in source.context.items()
            if k not in {"result", "output_dir", "run_id", "experiment_id"}
        }
        context.update(failed_experiment_id=source.id, reason=reason)
    else:
        context = execution_context(config)
        context["phase"] = phase
    identity = stable_json_hash(
        {"config": config.model_dump(mode="json"), "context": context}
    )
    if session.scalar(
        select(ExperimentTable.id).where(
            ExperimentTable.user_sunet_id == user,
            ExperimentTable.training_config_unique_id == identity,
        )
    ):
        raise SubmissionError("experiment already exists for this training config", 409)
    if (
        phase == "exploration"
        and config.max_runtime_seconds
        > compute_user_budget_summary(session, user).remaining_seconds
    ):
        raise SubmissionError("insufficient training budget")
    experiment = ExperimentTable(
        user_sunet_id=user,
        phase=phase,
        training_config=config,
        training_config_unique_id=identity,
        context=context,
        status=QueuedExperimentStatus(queued_at=utc_now()),
    )
    session.add(experiment)
    session.flush()
    from cs336_scaling.budget import reserve_operation
    from cs336_scaling.config import settings_from_env

    reserve_operation(
        session,
        user,
        phase,
        config.max_runtime_seconds + settings_from_env().startup_allowance_seconds + 10,
        experiment_id=experiment.id,
    )
    session.add(
        EventLogTable(
            experiment_id=experiment.id, event_type=QueueEvent(), created_at=utc_now()
        )
    )
    return experiment


def validate_result(experiment, payload):
    if not isinstance(payload, dict) or payload.get("result_type") not in {
        "completed",
        "failed",
    }:
        raise ValueError("invalid result type")
    runtime = payload.get("used_runtime_seconds")
    if (
        not isinstance(runtime, (int, float))
        or not math.isfinite(runtime)
        or runtime < 0
    ):
        raise ValueError("invalid runtime")
    losses = payload.get("val_losses", [])
    if not isinstance(losses, list) or any(
        not isinstance(x, (int, float)) or not math.isfinite(x) for x in losses
    ):
        raise ValueError("invalid validation losses")
    if payload["result_type"] == "completed":
        if len(losses) != experiment.training_config.n_evals:
            raise ValueError("completed run must include all evaluations")
        if experiment.context.get("phase") == "final":
            holdout = payload.get("final_holdout_loss")
            if not isinstance(holdout, (int, float)) or not math.isfinite(holdout):
                raise ValueError("final run requires a finite independent holdout loss")
    return payload


def settle(session, experiment_id, payload, wall_seconds):
    experiment = session.get(ExperimentTable, experiment_id, with_for_update=True)
    if experiment.status.status_type in {"completed", "failed"}:
        return experiment.context["result"]
    validate_result(experiment, payload)
    if payload["result_type"] == "completed":
        event = mark_experiment_completed(
            experiment,
            completed_at=utc_now(),
            used_runtime_seconds=payload["used_runtime_seconds"],
            val_losses=payload["val_losses"],
        )
    else:
        failure = payload.get("failure", "worker failed")
        reason = (
            TimeoutReason(partial_val_losses=payload.get("val_losses", []))
            if failure == "timeout"
            else UnexpectedReason(failure=failure)
        )
        event = mark_experiment_failed(
            experiment,
            failed_at=utc_now(),
            used_runtime_seconds=payload["used_runtime_seconds"],
            reason=reason,
        )
    experiment.wall_used_seconds = max(0.0, wall_seconds)
    result = {**payload, "end_to_end_seconds": experiment.wall_used_seconds}
    experiment.context = {**experiment.context, "result": result}
    from sqlalchemy import select
    from cs336_scaling.db.tables import BudgetOperationTable
    from cs336_scaling.budget import settle_operation

    operation = session.scalar(
        select(BudgetOperationTable).where(
            BudgetOperationTable.experiment_id == experiment_id
        )
    )
    if operation:
        settle_operation(
            session, operation, wall_seconds, failed=payload["result_type"] == "failed"
        )
    session.add(event)
    return result

from sqlalchemy import ColumnElement, Float, case, func, select, text
from sqlalchemy import cast as sa_cast
from sqlalchemy.orm import Session

from cs336_scaling.config import settings_from_env
from cs336_scaling.db.tables import ExperimentTable
from cs336_scaling.schemas import BudgetSummary

FINISHED_EXPERIMENT_STATUSES = ("completed", "failed")
ACTIVE_EXPERIMENT_STATUSES = ("queued", "running")


def lock_budget(session):
    session.execute(text("SELECT pg_advisory_xact_lock(3362026)"))


def _budget_seconds_expression() -> ColumnElement[float]:
    status_type = ExperimentTable.status["status_type"].astext
    max_runtime_seconds = sa_cast(
        ExperimentTable.training_config["max_runtime_seconds"].astext,
        Float,
    )
    used_runtime_seconds = sa_cast(
        ExperimentTable.status["used_runtime_seconds"].astext,
        Float,
    )
    return case(
        (ExperimentTable.context["cancelled_before_dispatch"].astext == "true", 0.0),
        (
            status_type.in_(FINISHED_EXPERIMENT_STATUSES),
            func.least(
                func.greatest(1.0, used_runtime_seconds),
                max_runtime_seconds,
            ),
        ),
        (
            status_type.in_(ACTIVE_EXPERIMENT_STATUSES),
            max_runtime_seconds,
        ),
        else_=0.0,
    )


def compute_user_budget_summary(
    session: Session,
    user_sunet_id: str,
) -> BudgetSummary:
    total_used = session.scalar(
        select(func.coalesce(func.sum(_budget_seconds_expression()), 0.0)).where(
            ExperimentTable.user_sunet_id == user_sunet_id,
            ExperimentTable.phase == "exploration",
        )
    )
    if total_used is None:
        raise RuntimeError("Expected budget usage query to return a numeric total")
    total_budget_seconds = settings_from_env().total_budget_seconds
    return BudgetSummary(
        used_seconds=total_used,
        remaining_seconds=total_budget_seconds - total_used,
        total_budget_seconds=total_budget_seconds,
    )


PHASE_LIMITS = dict(
    preparation=None,
    exploration=28800.0,
    final=129600.0,
    robustness=None,
    contingency=None,
)


def phase_budget_summary(session):
    from cs336_scaling.db.tables import BudgetOperationTable, SchemaVersionTable

    if session.get(SchemaVersionTable, 3) is None:
        raise ValueError(
            "five-phase budgets require a fresh study database; preserve the legacy database"
        )
    rows = list(session.scalars(select(BudgetOperationTable)))
    phases = {}
    for phase, limit in PHASE_LIMITS.items():
        used = sum(r.used_seconds or 0 for r in rows if r.phase == phase)
        reserved = sum(
            r.reserved_seconds
            for r in rows
            if r.phase == phase and r.used_seconds is None
        )
        phases[phase] = dict(
            total_seconds=limit,
            used_seconds=used,
            reserved_seconds=reserved,
            remaining_seconds=None
            if limit is None
            else max(0.0, limit - used - reserved),
        )
    return dict(
        phases=phases,
        total_seconds=None,
        remaining_seconds=None,
        used_seconds=sum(r.used_seconds or 0 for r in rows),
        reserved_seconds=sum(
            r.reserved_seconds for r in rows if r.used_seconds is None
        ),
    )


def reserve_operation(
    session, user, phase, seconds, *, experiment_id=None, kind="train", details=None
):
    import math
    import uuid
    from cs336_scaling.db.tables import BudgetOperationTable

    lock_budget(session)
    summary = phase_budget_summary(session)
    if phase not in PHASE_LIMITS or not math.isfinite(seconds) or seconds <= 10:
        raise ValueError(
            "invalid phase or wall reservation; include more than 10 seconds for cleanup"
        )
    remaining = summary["phases"][phase]["remaining_seconds"]
    if remaining is not None and seconds > remaining:
        raise ValueError(
            f"insufficient {phase} end-to-end budget (includes startup and cleanup)"
        )
    row = BudgetOperationTable(
        id=uuid.uuid4().hex,
        user_sunet_id=user,
        phase=phase,
        kind=kind,
        experiment_id=experiment_id,
        reserved_seconds=seconds,
        details=details or {},
    )
    session.add(row)
    session.flush()
    return row


def settle_operation(session, operation, seconds, *, failed=False, details=None):
    lock_budget(session)
    if operation.used_seconds is None:
        operation.used_seconds = max(0.0, seconds)
        operation.status = "failed" if failed else "completed"
        operation.details = {**operation.details, **(details or {})}

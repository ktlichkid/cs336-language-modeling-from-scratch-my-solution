from dataclasses import dataclass
from sqlalchemy import func, select
from cs336_scaling.db.tables import ExperimentTable


@dataclass(frozen=True)
class DispatchSelection:
    experiments: list[ExperimentTable]
    currently_running_jobs: int


def select_experiments_for_dispatch(session):
    running = (
        session.scalar(
            select(func.count())
            .select_from(ExperimentTable)
            .where(ExperimentTable.status["status_type"].astext == "running")
        )
        or 0
    )
    queued = (
        []
        if running
        else list(
            session.scalars(
                select(ExperimentTable)
                .where(
                    ExperimentTable.status["status_type"].astext == "queued",
                    ExperimentTable.phase.in_(
                        ["preparation", "exploration", "robustness", "contingency"]
                    ),
                )
                .order_by(ExperimentTable.queued_at, ExperimentTable.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
        )
    )
    return DispatchSelection(queued, running)

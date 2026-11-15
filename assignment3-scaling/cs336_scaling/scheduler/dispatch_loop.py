"""Single-GPU FIFO supervisor; only the worker imports GPU libraries."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import uuid

import psutil
from sqlalchemy import select

from cs336_scaling.budget import lock_budget
from cs336_scaling.config import settings_from_env, utc_now
from cs336_scaling.db import get_session_factory, init_db
from cs336_scaling.db.tables import (
    ExperimentTable,
    FinalSubmissionTable,
    BudgetOperationTable,
)
from cs336_scaling.experiment_state import (
    execution_context,
    mark_experiment_running,
    settle,
    validate_result,
)
from cs336_scaling.scheduler.experiment_selector import select_experiments_for_dispatch
from cs336_scaling.schemas.experiment import QueuedExperimentStatus
from cs336_scaling.utils import atomic_json, file_lock


def terminate(process):
    # Clean the entire group even if its leader has already exited.
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def fail_interrupted_runs():
    """Caller holds GPU lock: an old worker cannot still own its inherited lock."""
    with get_session_factory().begin() as session:
        lock_budget(session)
        for operation in session.scalars(
            select(BudgetOperationTable).where(
                BudgetOperationTable.status == "running",
                BudgetOperationTable.experiment_id.is_(None),
            )
        ):
            from cs336_scaling.budget import settle_operation

            settle_operation(
                session, operation, operation.reserved_seconds, failed=True
            )
        for experiment in session.scalars(
            select(ExperimentTable)
            .where(ExperimentTable.status["status_type"].astext == "running")
            .with_for_update()
        ):
            settle(
                session,
                experiment.id,
                {
                    "result_type": "failed",
                    "used_runtime_seconds": experiment.training_config.max_runtime_seconds,
                    "val_losses": [],
                    "failure": "interrupted; reserved training runtime conservatively charged",
                },
                max(
                    experiment.wall_reserved_seconds,
                    experiment.training_config.max_runtime_seconds,
                ),
            )


def dispatch_one(lock_fd, *, final=False, contingency_from=None):
    settings = settings_from_env()
    factory = get_session_factory()
    run_id = uuid.uuid4().hex
    with factory.begin() as session:
        lock_budget(session)
        if final:
            if session.scalar(
                select(ExperimentTable.id)
                .where(
                    ExperimentTable.status["status_type"].astext.in_(
                        ["queued", "running"]
                    )
                )
                .limit(1)
            ):
                raise ValueError("drain the ordinary queue before final training")
            submissions = list(session.scalars(select(FinalSubmissionTable)))
            if len(submissions) != 1:
                raise ValueError("save exactly one local final submission first")
            submission = submissions[0]
            config = submission.training_config
            if contingency_from:
                source = session.get(ExperimentTable, contingency_from)
                if (
                    not source
                    or source.status.status_type != "failed"
                    or source.context.get("phase") != "final"
                ):
                    raise ValueError("contingency source must be a failed final run")
                config = source.training_config
                context = {
                    k: v
                    for k, v in source.context.items()
                    if k not in {"result", "output_dir", "run_id", "experiment_id"}
                }
                context["failed_experiment_id"] = source.id
            else:
                context = execution_context(config, final=True)
                context["prediction"] = {
                    "training_config": config.model_dump(mode="json"),
                    "predicted_final_loss": submission.predicted_final_loss,
                    "submitted_at": submission.submitted_at.isoformat(),
                }
            experiment = ExperimentTable(
                user_sunet_id=submission.user_sunet_id,
                phase="contingency" if contingency_from else "final",
                training_config=config,
                training_config_unique_id=f"final-{run_id}",
                context=context,
                status=QueuedExperimentStatus(queued_at=utc_now()),
            )
            session.add(experiment)
            session.flush()
            from cs336_scaling.budget import reserve_operation

            reserve_operation(
                session,
                experiment.user_sunet_id,
                experiment.phase,
                config.max_runtime_seconds + settings.startup_allowance_seconds + 10,
                experiment_id=experiment.id,
            )
        else:
            selection = select_experiments_for_dispatch(session)
            if not selection.experiments:
                return False
            experiment = selection.experiments[0]
        output = (settings.output_dir / str(experiment.id) / run_id).resolve()
        experiment.context = {
            **experiment.context,
            "run_id": run_id,
            "experiment_id": experiment.id,
            "output_dir": str(output),
            "wandb_mode": os.getenv("WANDB_MODE", "online"),
        }
        session.add(
            mark_experiment_running(experiment, dispatched_at=utc_now(), run_id=run_id)
        )
        task = {
            "context": experiment.context,
            "training_config": experiment.training_config.model_dump(mode="json"),
        }
        runtime = experiment.training_config.max_runtime_seconds
        operation = session.scalar(
            select(BudgetOperationTable).where(
                BudgetOperationTable.experiment_id == experiment.id
            )
        )
        if operation is None:
            raise ValueError("legacy experiment cannot run under fresh study budgets")
        operation.status = "running"
        wall_limit = operation.reserved_seconds
        experiment.wall_reserved_seconds = wall_limit
        eid = experiment.id
    print(f"Dispatch experiment {eid}: {output}", flush=True)
    process = None
    started = time.monotonic()
    failure, peak_used, progress = None, 0.0, {}
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": settings.gpu_device,
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "JAX_COMPILATION_CACHE_DIR": str(settings.cache_dir.resolve() / "jax"),
        "HF_HOME": str(settings.cache_dir.resolve() / "huggingface"),
    }
    try:
        atomic_json(output / "task.json", task)
        with (
            (output / "stdout.log").open("w") as stdout,
            (output / "stderr.log").open("w") as stderr,
        ):
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "cs336_scaling.training.run",
                    "--task",
                    str(output / "task.json"),
                ],
                env=env,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                pass_fds=(lock_fd,),
            )
            last_heartbeat = 0
            while process.poll() is None:
                elapsed = time.monotonic() - started
                memory = psutil.virtual_memory()
                used = (memory.total - memory.available) / 2**30
                peak_used = max(peak_used, used)
                progress = read_json(output / "progress.json", {})
                train_start = progress.get("training_started_monotonic")
                if elapsed >= wall_limit - 10 or (
                    train_start
                    and not progress.get("training_finished")
                    and time.monotonic() - train_start >= runtime
                ):
                    failure = "timeout"
                elif (
                    used >= settings.memory_limit_gib
                    or memory.available / 2**30 < settings.min_available_memory_gib
                ):
                    failure = "memory_limit"
                if failure:
                    break
                if elapsed - last_heartbeat >= settings.heartbeat_interval_seconds:
                    with factory.begin() as session:
                        experiment = session.get(ExperimentTable, eid)
                        experiment.status = experiment.status.model_copy(
                            update={"val_losses": progress.get("val_losses", [])}
                        )
                    last_heartbeat = elapsed
                time.sleep(min(1, settings.dispatch_interval_seconds))
    except BaseException as exc:
        failure = (
            "interrupted"
            if isinstance(exc, KeyboardInterrupt)
            else f"{type(exc).__name__}: {exc}"
        )
    finally:
        worker_stop_observed = time.monotonic()
        if process:
            terminate(process)
    wall = time.monotonic() - started
    progress = read_json(output / "progress.json", progress)
    payload = read_json(output / "result.json")
    if isinstance(payload, dict) and payload.get("failure") == "timeout":
        failure = failure or "timeout"
    # A worker's terminal failed result is authoritative, even with a nonzero
    # exit code. Its training timer was frozen before cleanup.
    worker_reported_failure = (
        isinstance(payload, dict) and payload.get("result_type") == "failed"
    )
    if (
        failure
        or payload is None
        or (process and process.returncode != 0 and not worker_reported_failure)
    ):
        used = progress.get("training_time", 0)
        if progress.get("training_started_monotonic") and not progress.get(
            "training_finished"
        ):
            used = max(
                used, worker_stop_observed - progress["training_started_monotonic"]
            )
        payload = {
            "result_type": "failed",
            "used_runtime_seconds": runtime if failure == "timeout" else used,
            "val_losses": progress.get("val_losses", []),
            "runtime_estimated": failure != "timeout"
            and not progress.get("training_finished", False),
            "cleanup_seconds": progress.get("cleanup_seconds", 0),
            "failure": failure
            or (payload or {}).get("failure", "worker exited without a valid result"),
        }
    with factory.begin() as session:
        experiment = session.get(ExperimentTable, eid)
        try:
            validate_result(experiment, payload)
        except ValueError as exc:
            payload = {
                "result_type": "failed",
                "used_runtime_seconds": runtime,
                "val_losses": [],
                "failure": str(exc),
            }
        payload["memory"] = {
            "system_used_gib": peak_used,
            "target_exceeded": peak_used > settings.memory_target_gib,
        }
        result = settle(session, eid, payload, wall)
    atomic_json(output / "settled.json", result)
    print(f"Experiment {eid}: {result['result_type']} ({wall:.2f}s)", flush=True)
    if failure == "interrupted":
        raise KeyboardInterrupt
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="execute at most one task")
    parser.add_argument(
        "--final",
        action="store_true",
        help="snapshot and run the saved final prediction",
    )
    parser.add_argument("--contingency-from", type=int)
    args = parser.parse_args()
    if args.final and not args.once:
        parser.error("--final requires --once")
    if args.contingency_from and not args.final:
        parser.error("--contingency-from requires --final --once")
    settings = settings_from_env()
    init_db()

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with file_lock(settings.gpu_lock) as lock:
        print("Dispatcher started; waiting for work", flush=True)
        fail_interrupted_runs()
        while True:
            worked = dispatch_one(
                lock.fileno(), final=args.final, contingency_from=args.contingency_from
            )
            if args.once:
                return
            if not worked:
                time.sleep(settings.dispatch_interval_seconds)


if __name__ == "__main__":
    main()

import datetime as dt
import os
import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    database_url: str
    dispatch_interval_seconds: float = 1
    total_budget_seconds: float = 28800
    output_dir: Path = Path("output/local")
    cache_dir: Path = Path(".cache/local")
    data_manifest: Path | None = None
    gpu_device: str = "0"
    train_steps_per_block: int = 16
    memory_target_gib: float = 64
    memory_limit_gib: float = 96
    min_available_memory_gib: float = 16
    heartbeat_interval_seconds: float = 10
    startup_allowance_seconds: float = 600
    gpu_lock: Path = field(
        default_factory=lambda: Path.home() / ".cache/cs336-spark/gpu-0.lock"
    )

    def __post_init__(self):
        if not 0 < self.memory_target_gib <= self.memory_limit_gib:
            raise ValueError("invalid memory thresholds")
        for value in (
            self.train_steps_per_block,
            self.dispatch_interval_seconds,
            self.heartbeat_interval_seconds,
            self.startup_allowance_seconds,
            self.total_budget_seconds,
            self.min_available_memory_gib,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("resource settings must be positive")
        if not self.gpu_device.isdigit():
            raise ValueError("GPU_DEVICE must be one nonnegative device index")
        if self.total_budget_seconds > 28800:
            raise ValueError("exploration budget cannot exceed 8 hours")


@cache
def settings_from_env() -> Settings:
    load_dotenv()
    env = os.environ
    db_env = env.get("DB_ENV", "dev")
    if db_env not in {"dev", "prod"}:
        raise ValueError("DB_ENV must be dev or prod")
    kwargs = {}
    for name in ("output_dir", "cache_dir", "gpu_lock"):
        if name.upper() in env:
            kwargs[name] = Path(env[name.upper()]).expanduser().resolve()
    for name, cast in (
        ("dispatch_interval_seconds", float),
        ("train_steps_per_block", int),
        ("memory_target_gib", float),
        ("memory_limit_gib", float),
        ("min_available_memory_gib", float),
        ("heartbeat_interval_seconds", float),
        ("startup_allowance_seconds", float),
    ):
        if name.upper() in env:
            kwargs[name] = cast(env[name.upper()])
    return Settings(
        database_url=env.get(f"DATABASE_URL_{db_env.upper()}", ""),
        total_budget_seconds=float(env.get("EXPLORATION_BUDGET_SECONDS", "28800")),
        data_manifest=Path(env["DATA_MANIFEST"]).resolve()
        if env.get("DATA_MANIFEST")
        else None,
        gpu_device=env.get("GPU_DEVICE", "0"),
        **kwargs,
    )


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)

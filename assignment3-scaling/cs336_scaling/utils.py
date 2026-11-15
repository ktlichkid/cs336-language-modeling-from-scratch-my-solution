import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path


def atomic_json(path: Path, value, *, durable=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, allow_nan=False, indent=2, default=str)
        f.flush()
        if durable:
            os.fsync(f.fileno())
    tmp.replace(path)
    if not durable:
        return
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


@contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield f


def require_int(num: float) -> int:
    if num != int(num):
        raise ValueError(f"expected an integer, got {num}")
    return int(num)

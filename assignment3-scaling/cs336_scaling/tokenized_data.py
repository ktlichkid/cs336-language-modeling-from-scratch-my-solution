"""Content-verified, bounded local token data. No training or server imports."""

import hashlib
import random
from pathlib import Path

import numpy as np
from pydantic import Field

from cs336_scaling.schemas.base import FrozenForbidExtraModel
from cs336_scaling.stable_hash import stable_json_hash


class Shard(FrozenForbidExtraModel):
    path: str
    tokens: int = Field(gt=0)
    sha256: str


class Manifest(FrozenForbidExtraModel):
    schema_version: int = 1
    source: dict
    tokenizer: dict
    seed: int = 67
    vocab_size: int = Field(gt=0, le=65536)
    eos_token_id: int = Field(ge=0)
    dtype: str = "uint16"
    splits: dict[str, list[Shard]]
    metadata: dict = Field(default_factory=dict)

    @property
    def identity(self):
        return stable_json_hash(self.model_dump(mode="json"))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TokenData:
    def __init__(self, path: Path, verify=True):
        self.path = Path(path).resolve()
        self.manifest = Manifest.model_validate_json(self.path.read_text())
        if self.manifest.schema_version != 1 or self.manifest.dtype != "uint16":
            raise ValueError("unsupported manifest format")
        if self.manifest.eos_token_id >= self.manifest.vocab_size:
            raise ValueError("invalid EOS")
        self.arrays = {}
        self.ends = {}
        for split, shards in self.manifest.splits.items():
            arrays = []
            for shard in shards:
                p = (self.path.parent / shard.path).resolve()
                if not p.is_relative_to(self.path.parent):
                    raise ValueError("shard path escapes dataset directory")
                if verify and sha256_file(p) != shard.sha256:
                    raise ValueError(f"checksum mismatch: {p}")
                a = np.load(p, mmap_mode="r", allow_pickle=False)
                if a.ndim != 1 or a.dtype != np.uint16 or len(a) != shard.tokens:
                    raise ValueError(f"invalid shard: {p}")
                if verify:
                    for i in range(0, len(a), 2**20):
                        if int(a[i : i + 2**20].max()) >= self.manifest.vocab_size:
                            raise ValueError("token ID exceeds vocabulary")
                arrays.append(a)
            self.arrays[split] = arrays
            self.ends[split] = np.cumsum([len(a) for a in arrays])

    def capacity(self, split):
        ends = self.ends.get(split, [])
        return int(ends[-1]) - 1 if len(ends) else -1

    def require(self, split, tokens):
        if self.capacity(split) < tokens:
            raise ValueError(
                f"{split} requires {tokens}+1 source tokens; available {self.capacity(split) + 1}"
            )

    def read(self, split, start, count):
        self.require(split, start + count - 1)
        if start < 0 or count < 1:
            raise ValueError("invalid token range")
        out = np.empty(count, dtype=np.int32)
        ends = self.ends[split]
        pos = 0
        while pos < count:
            index = int(np.searchsorted(ends, start, side="right"))
            base = int(ends[index - 1]) if index else 0
            n = min(count - pos, int(ends[index]) - start)
            out[pos : pos + n] = self.arrays[split][index][
                start - base : start - base + n
            ]
            start += n
            pos += n
        return out

    def batch(self, split, start, sequences, seq_len=512):
        values = self.read(split, start, sequences * seq_len + 1)
        return (
            values[:-1].reshape(sequences, seq_len),
            values[1:].reshape(sequences, seq_len),
        )


def document_split(text):
    normalized = " ".join(text.split())
    value = int(hashlib.sha256(normalized.encode()).hexdigest(), 16) % 1000
    return "validation" if value == 0 else "final_holdout" if value == 1 else "train"


def prepare(
    output,
    documents,
    tokenizer,
    source,
    tokenizer_info,
    targets,
    shard_tokens=2**22,
):
    """Bounded write; new output only. Same document stream yields the same prefixes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    writers, counts, splits, positions = {}, {}, {}, {}
    for split in targets:
        counts[split], positions[split], splits[split] = 0, 0, []
    skipped = 0

    def flush(split):
        writer, path = writers.pop(split)
        size = positions[split]
        writer.flush()
        del writer
        if size < shard_tokens:
            old = np.load(path, mmap_mode="r")
            temp = path.with_suffix(".partial.npy")
            np.save(temp, old[:size])
            del old
            temp.replace(path)
        splits[split].append(
            Shard(path=path.name, tokens=size, sha256=sha256_file(path))
        )
        positions[split] = 0

    for text in documents:
        if not text or not text.strip():
            continue
        if len(text.encode()) > 16 * 1024**2:
            skipped += 1
            continue
        split = document_split(text)
        remaining = targets[split] + 1 - counts[split]
        if remaining <= 0:
            continue
        ids = tokenizer(text) + [tokenizer_info["eos_token_id"]]
        if ids and (min(ids) < 0 or max(ids) >= tokenizer_info["vocab_size"]):
            raise ValueError("token ID exceeds configured vocabulary")
        ids = ids[:remaining]
        offset = 0
        while offset < len(ids):
            if split not in writers:
                path = output / f"{split}-{len(splits[split]):05}.npy"
                writers[split] = (
                    np.lib.format.open_memmap(
                        path, mode="w+", dtype=np.uint16, shape=(shard_tokens,)
                    ),
                    path,
                )
            n = min(shard_tokens - positions[split], len(ids) - offset)
            writers[split][0][positions[split] : positions[split] + n] = ids[
                offset : offset + n
            ]
            positions[split] += n
            counts[split] += n
            offset += n
            if positions[split] == shard_tokens:
                flush(split)
        if all(counts[k] >= targets[k] + 1 for k in targets):
            break
    for split in list(writers):
        flush(split)
    if any(counts[k] < targets[k] + 1 for k in targets):
        raise ValueError(f"insufficient source data: {counts}; targets: {targets}")
    manifest = Manifest(
        source=source,
        tokenizer=tokenizer_info,
        vocab_size=tokenizer_info["vocab_size"],
        eos_token_id=tokenizer_info["eos_token_id"],
        splits=splits,
        metadata={
            "skipped_large_documents": skipped,
            "split_rule": "normalized-content-sha256-mod1000",
            "targets": targets,
            "order": "seed67-source-files-then-rows",
        },
    )
    from cs336_scaling.utils import atomic_json

    atomic_json(output / "manifest.json", manifest.model_dump(mode="json"))
    return output / "manifest.json"


def prepare_data(options):
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    tokenizer_revision = api.model_info(
        options["tokenizer"], revision=options.get("tokenizer_revision", "main")
    ).sha
    tokenizer = AutoTokenizer.from_pretrained(
        options["tokenizer"], revision=tokenizer_revision
    )
    repo = "mlfoundations/dclm-baseline-1.0-parquet"
    files = list(options.get("source_files", []))
    revision = options.get("dataset_revision", "main")
    if not files:
        revision = api.dataset_info(repo, revision=revision).sha
        files = sorted(
            p
            for p in api.list_repo_files(repo, repo_type="dataset", revision=revision)
            if p.endswith(".parquet")
        )
    else:
        files = sorted(str(Path(p).resolve()) for p in files)
    # Match the assignment's ShuffledDCLMShardUrls (sample, not shuffle).
    files = random.Random(67).sample(files, len(files))

    def documents():
        for filename in files:
            path = (
                filename
                if options.get("source_files")
                else hf_hub_download(
                    repo, filename, repo_type="dataset", revision=revision
                )
            )
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=1, columns=["text"]
            ):
                yield from batch.column(0).to_pylist()

    result = prepare(
        Path(options["destination"]),
        documents(),
        lambda text: tokenizer(
            text, add_special_tokens=False, return_attention_mask=False
        )["input_ids"],
        source={
            "dataset": repo if not options.get("source_files") else "local-parquet",
            "revision": revision,
            "files": files,
            "local_checksums": {f: sha256_file(f) for f in files}
            if options.get("source_files")
            else {},
        },
        tokenizer_info={
            "name": options["tokenizer"],
            "revision": tokenizer_revision,
            "eos_token_id": tokenizer.eos_token_id,
            "vocab_size": len(tokenizer),
        },
        targets={
            "train": options["train_tokens"],
            "validation": 2**18,
            "final_holdout": 2**20,
        },
    )
    return result


def prepare_main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--max-wall-seconds", type=float, default=3600)
    p.add_argument("--contingency-from")
    p.add_argument("--train-tokens", type=int, default=2**24)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument(
        "--dataset-revision",
        default="main",
        help="optional dataset version (default: main)",
    )
    p.add_argument("--tokenizer", default="NousResearch/Llama-2-7b-hf")
    p.add_argument(
        "--tokenizer-revision",
        default="main",
        help="optional tokenizer version (default: main)",
    )
    p.add_argument("--source-files", nargs="*", default=[])
    args = p.parse_args()
    if args.train_tokens <= 0:
        p.error("token target must be positive")
    options = vars(args).copy()
    options["destination"] = str(args.destination.resolve())
    print(supervise_preparation(options).resolve())


def supervise_preparation(options):
    import subprocess
    import sys
    import time
    import signal
    from sqlalchemy import select
    from cs336_scaling.config import settings_from_env
    from cs336_scaling.db import init_db, get_session_factory
    from cs336_scaling.db.tables import UserTable, BudgetOperationTable
    from cs336_scaling.budget import reserve_operation, settle_operation
    from cs336_scaling.scheduler.dispatch_loop import terminate, fail_interrupted_runs
    from cs336_scaling.utils import file_lock, atomic_json

    settings = settings_from_env()
    init_db()
    factory = get_session_factory()
    with file_lock(settings.gpu_lock) as lock:
        fail_interrupted_runs()
        with factory.begin() as session:
            users = list(session.scalars(select(UserTable)))
            if len(users) != 1:
                raise ValueError("initialize exactly one local user first")
            phase = "preparation"
            source_id = options.get("contingency_from")
            if source_id:
                source = session.get(BudgetOperationTable, source_id)
                if not source or source.kind != "data" or source.status != "failed":
                    raise ValueError("contingency requires a failed data operation")
                original = source.details["options"]
                if any(
                    options[k] != original[k]
                    for k in (
                        "train_tokens",
                        "tokenizer",
                        "dataset_revision",
                        "tokenizer_revision",
                        "source_files",
                    )
                ):
                    raise ValueError(
                        "contingency must reuse failed data options with a new destination"
                    )
                phase = "contingency"
            operation = reserve_operation(
                session,
                users[0].sunet_id,
                phase,
                options["max_wall_seconds"],
                kind="data",
                details={"options": options},
            )
            operation.status = "running"
            oid = operation.id
            wall_limit = operation.reserved_seconds
        output = settings.output_dir / "preparation" / oid
        started = time.monotonic()
        process = None
        error = None

        def stop(signum, frame):
            raise KeyboardInterrupt

        old_handler = signal.signal(signal.SIGTERM, stop)
        try:
            atomic_json(output / "task.json", options)
            with (
                (output / "stdout.log").open("w") as stdout,
                (output / "stderr.log").open("w") as stderr,
            ):
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "cs336_scaling.tokenized_data",
                        "--worker-task",
                        str(output / "task.json"),
                    ],
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                    pass_fds=(lock.fileno(),),
                )
                print(f"Preparation {oid}: {output}", flush=True)
                try:
                    process.wait(timeout=wall_limit - 10)
                except subprocess.TimeoutExpired:
                    raise TimeoutError("preparation wall budget exceeded")
                if process.returncode:
                    raise RuntimeError(
                        f"data worker failed; see {output / 'stderr.log'}"
                    )
        except BaseException as exc:
            error = exc
        finally:
            signal.signal(signal.SIGTERM, old_handler)
            if process:
                terminate(process)
            wall = time.monotonic() - started
            with factory.begin() as session:
                operation = session.get(BudgetOperationTable, oid, with_for_update=True)
                settle_operation(
                    session,
                    operation,
                    wall,
                    failed=error is not None,
                    details={"error": str(error) if error else None},
                )
            atomic_json(
                output / "settled.json",
                {"failed": error is not None, "end_to_end_seconds": wall},
            )
        if error:
            raise error
        return Path(options["destination"]) / "manifest.json"


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) == 3 and sys.argv[1] == "--worker-task":
        prepare_data(json.loads(Path(sys.argv[2]).read_text()))
    else:
        prepare_main()

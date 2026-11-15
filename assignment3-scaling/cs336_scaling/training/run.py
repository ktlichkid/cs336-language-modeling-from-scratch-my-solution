"""GPU training core and subprocess entrypoint; no Modal, DB, or HTTP imports."""

import json
import math

import numpy as np
import os
import time
from pathlib import Path

from cs336_scaling.utils import atomic_json
from cs336_scaling.training.training_config import TrainingConfig


def default_training_config():
    from cs336_scaling.training.model.config import BasicTransformerConfig
    from cs336_scaling.training.optimizer import AdamWConfig

    return TrainingConfig(
        architecture_config=BasicTransformerConfig(
            attention_bias=False,
            head_dim=64,
            hidden_size=128,
            intermediate_size=384,
            num_attention_heads=2,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000,
            tie_word_embeddings=False,
            dtype="bfloat16",
            vocab_size=32000,
        ),
        optimizer_config=AdamWConfig(),
        train_batch_size=8,
        val_batch_size=8,
        total_train_tokens=1_048_576,
        max_runtime_seconds=600,
        model_seed=0,
    )


def run_training(config: TrainingConfig, context: dict, *, allow_cpu=False):
    import jax
    from equinox import nn
    from jax.sharding import AxisType, NamedSharding
    from jax.sharding import PartitionSpec as P
    from cs336_scaling.tokenized_data import TokenData
    from cs336_scaling.training.data import Batch, prefetch_batches
    from cs336_scaling.training.loop import train_model, val_model
    from cs336_scaling.training.model.basic_model import BasicCausalLM
    from cs336_scaling.training.model.jax_utils import count_params

    if not allow_cpu and jax.default_backend() != "gpu":
        raise RuntimeError("a working local GPU is required (no CPU fallback)")
    if jax.device_count() != 1:
        raise RuntimeError("exactly one visible device is required")
    output = Path(context["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    data = TokenData(Path(context["manifest"]))
    if data.manifest.identity != context["manifest_hash"]:
        raise ValueError("manifest changed after submission")
    data.require("train", config.total_train_tokens)
    val_tokens = int(context.get("validation_tokens", 2**18))
    final_tokens = int(context.get("final_validation_tokens", 2**20))
    for n in (val_tokens, final_tokens if context["phase"] == "final" else val_tokens):
        if n % (512 * config.val_batch_size):
            raise ValueError(
                "validation tokens must be divisible by 512 * val_batch_size"
            )
    data.require("validation", val_tokens)
    if context["phase"] == "final":
        data.require("final_holdout", final_tokens)
    if data.manifest.vocab_size != config.architecture_config.vocab_size:
        raise ValueError("model vocabulary differs from tokenizer")
    mesh = jax.make_mesh((1,), ("fsdp",), axis_types=(AxisType.Explicit,))
    jax.set_mesh(mesh)
    sharding = NamedSharding(mesh, P(None, "fsdp", None))

    @jax.jit
    def make_model():
        model, state = nn.make_with_state(BasicCausalLM)(
            config.architecture_config, key=jax.random.PRNGKey(config.model_seed)
        )
        return model.apply_sharding(mesh), state

    model, state = make_model()
    state = model.layers.self_attn.rotary.update_cache(state, config.seq_len)
    optimizer = config.optimizer_config.build(config)
    opt_state = optimizer.init(model)
    model_params = count_params(model)
    nonembedding_params = model_params - count_params(model.embed_tokens)
    if model.lm_head is not None:
        nonembedding_params -= count_params(model.lm_head)
    train_block = jax.jit(lambda m, s, b, o: train_model(m, s, b, config, o))
    eval_block = jax.jit(val_model)
    compiled_train, compiled_eval = {}, {}
    steps_per_block = int(context.get("steps_per_block", 16))
    losses, wb, step, started = [], None, 0, None
    compute_seconds = 0.0
    eval_seconds = 0.0
    compiler_estimates = []
    training_time = None
    cleanup_seconds = 0.0
    result = None

    def emit(metrics):
        with (output / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(metrics, allow_nan=False) + "\n")
        if wb is not None:
            try:
                wb.log(metrics)
            except Exception as exc:
                print(f"W&B sync error: {exc}", flush=True)

    last_progress = 0.0

    def write_progress(*, finished=False, force=False):
        nonlocal last_progress
        now = time.monotonic()
        if not (force or finished) and now - last_progress < 10:
            return
        last_progress = now
        atomic_json(
            output / "progress.json",
            {
                "step": step,
                "val_losses": losses,
                "training_started_monotonic": started,
                "training_time": training_time
                if training_time is not None
                else now - started,
                "training_finished": finished,
                "cleanup_seconds": cleanup_seconds,
            },
            durable=False,
        )

    def check_time():
        if (
            started is not None
            and time.monotonic() - started >= config.max_runtime_seconds
        ):
            raise TimeoutError("training runtime exceeded")

    def batch(split, start, size, steps=1):
        x, y = data.batch(split, start, size * steps)
        b = Batch(
            input_ids=x.reshape(steps, size, 512), labels=y.reshape(steps, size, 512)
        )
        return jax.device_put(b.to_jax(), sharding)

    def evaluate(split, tokens, enforce=True):
        total = 0.0
        total_batches = tokens // (512 * config.val_batch_size)
        for start in range(0, total_batches, steps_per_block):
            if enforce:
                check_time()
            n = min(steps_per_block, total_batches - start)
            b = batch(
                split, start * 512 * config.val_batch_size, config.val_batch_size, n
            )
            loss = compiled_eval[n](model, state, b)
            total += float(jax.block_until_ready(loss))
        value = total / (tokens // (512 * config.val_batch_size))
        if not math.isfinite(value):
            raise ValueError("nonfinite validation loss")
        return value

    try:
        if context.get("wandb_mode", "online") != "disabled":
            import wandb

            try:
                wb = wandb.init(
                    entity=os.getenv("WANDB_ENTITY"),
                    project=os.getenv("WANDB_PROJECT", "cs336-scaling-spark"),
                    mode=context.get("wandb_mode", "online"),
                    id=context["run_id"],
                    group=context["phase"],
                    dir=str(output),
                    config={
                        "training": config.model_dump(mode="json"),
                        "execution": context,
                    },
                    settings=wandb.Settings(init_timeout=30),
                )
            except Exception as exc:
                print(f"W&B unavailable; local recording continues: {exc}", flush=True)
        # Compile representative blocks without updating model/optimizer state.
        compilation_start = time.monotonic()
        block_sizes = {min(steps_per_block, config.optimizer_steps_per_eval)}
        remainder = config.optimizer_steps_per_eval % steps_per_block
        if remainder:
            block_sizes.add(remainder)
        for n in block_sizes:
            compiled = train_block.lower(
                model, state, batch("train", 0, config.train_batch_size, n), opt_state
            ).compile()
            compiled_train[n] = compiled
            analysis = compiled.memory_analysis()
            if analysis is not None:
                compiler_estimates.append(
                    {
                        "steps": n,
                        "arguments_bytes": analysis.argument_size_in_bytes,
                        "outputs_bytes": analysis.output_size_in_bytes,
                        "temporary_bytes": analysis.temp_size_in_bytes,
                    }
                )
        eval_sizes = set()
        for tokens in (
            val_tokens,
            final_tokens if context["phase"] == "final" else val_tokens,
        ):
            batches = tokens // (512 * config.val_batch_size)
            eval_sizes.add(min(steps_per_block, batches))
            if batches % steps_per_block:
                eval_sizes.add(batches % steps_per_block)
        for n in eval_sizes:
            split = (
                "validation"
                if n * 512 * config.val_batch_size <= val_tokens
                else "final_holdout"
            )
            compiled_eval[n] = eval_block.lower(
                model, state, batch(split, 0, config.val_batch_size, n)
            ).compile()
        jax.block_until_ready((model, state, opt_state))
        compile_seconds = time.monotonic() - compilation_start
        emit({"compile_seconds": compile_seconds, "model_params": model_params})
        started = time.monotonic()
        write_progress()
        for evaluation in range(config.n_evals):
            boundary = (evaluation + 1) * config.optimizer_steps_per_eval
            requests = (
                (
                    "train",
                    s * config.tokens_per_optimizer_step,
                    min(steps_per_block, boundary - s) * config.train_batch_size,
                )
                for s in range(step, boundary, steps_per_block)
            )
            for x, y in prefetch_batches(data.batch, requests):
                check_time()
                n = x.shape[0] // config.train_batch_size
                b = jax.device_put(
                    Batch(
                        input_ids=x.reshape(n, config.train_batch_size, 512),
                        labels=y.reshape(n, config.train_batch_size, 512),
                    ).to_jax(),
                    sharding,
                )
                tick = time.monotonic()
                model, state, train_losses, opt_state = compiled_train[n](
                    model, state, b, opt_state
                )
                jax.block_until_ready((model, state, train_losses, opt_state))
                compute_seconds += time.monotonic() - tick
                step += n
                train_loss = float(np.asarray(train_losses).mean())
                if not math.isfinite(train_loss):
                    raise ValueError("nonfinite training loss")
                write_progress()
            eval_start = time.monotonic()
            val_loss = evaluate("validation", val_tokens)
            eval_seconds += time.monotonic() - eval_start
            losses.append(val_loss)
            write_progress(force=True)
            check_time()
            emit(
                {
                    "step": step,
                    "tokens": step * config.tokens_per_optimizer_step,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_losses": list(losses),
                    "training_time": time.monotonic() - started,
                }
            )
        training_time = time.monotonic() - started
        write_progress(finished=True)
        holdout_started = time.monotonic()
        holdout = (
            evaluate("final_holdout", final_tokens, enforce=False)
            if context["phase"] == "final"
            else None
        )
        holdout_seconds = (
            time.monotonic() - holdout_started if holdout is not None else 0.0
        )
        device_memory = jax.devices()[0].memory_stats()
        result = {
            "device_memory_stats": device_memory,
            "compiler_memory_estimates": compiler_estimates,
            "eval_seconds": eval_seconds,
            "final_holdout_seconds": holdout_seconds,
            "result_type": "completed",
            "backend": jax.default_backend(),
            "attention_backend": "flash_hog",
            "device": str(jax.devices()[0]),
            "used_runtime_seconds": training_time,
            "val_losses": losses,
            "final_holdout_loss": holdout,
            "model_params": model_params,
            "nonembedding_params": nonembedding_params,
            # Historical names retained; these measure synchronized block wall time,
            # including any queued transfer wait, not pure GPU kernel execution.
            "compute_seconds": compute_seconds,
            "train_block_seconds": compute_seconds,
            "train_block_tokens_per_second": config.total_train_tokens
            / max(compute_seconds, 1e-9),
            "training_loop_tokens_per_second": config.total_train_tokens
            / max(training_time, 1e-9),
            "tokens_per_second": config.total_train_tokens / max(compute_seconds, 1e-9),
            "proxy_flops": 6 * model_params * config.total_train_tokens,
            "compile_seconds": compile_seconds,
            "actual_train_tokens": config.total_train_tokens,
        }
        if holdout is not None:
            prediction = (
                context["prediction"]["predicted_final_loss"]
                if "prediction" in context
                else None
            )
            if prediction is not None:
                result["prediction_absolute_error"] = abs(holdout - prediction)
                result["prediction_relative_error"] = (
                    abs(holdout - prediction) / prediction
                )
        emit(
            {"final_holdout_loss": holdout}
            if holdout is not None
            else {"final_val_loss": losses[-1]}
        )
        return result
    except BaseException:
        result = None
        # Freeze the training clock before W&B/process cleanup, also on failure.
        if started is not None:
            if training_time is None:
                training_time = time.monotonic() - started
            try:
                write_progress(finished=True)
            except OSError as exc:
                print(f"Could not save terminal progress: {exc}", flush=True)
        raise
    finally:
        cleanup_started = time.monotonic()
        if wb is not None:
            try:
                wb.finish()
            except Exception as exc:
                print(f"W&B finish failed: {exc}", flush=True)
        cleanup_seconds = time.monotonic() - cleanup_started
        if result is not None:
            result["cleanup_seconds"] = cleanup_seconds
        elif started is not None:
            try:
                write_progress(finished=True)
            except OSError as exc:
                print(f"Could not save cleanup timing: {exc}", flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    task = json.loads(args.task.read_text())
    context = task["context"]
    output = Path(context["output_dir"])
    try:
        import importlib.metadata
        import platform

        atomic_json(
            output / "environment.json",
            {
                "python": platform.python_version(),
                "architecture": platform.machine(),
                "versions": {
                    dist.metadata["Name"]: dist.version
                    for dist in importlib.metadata.distributions()
                    if dist.metadata["Name"].lower()
                    in {
                        "jax",
                        "equinox",
                        "optax",
                        "numpy",
                        "wandb",
                        "pyarrow",
                        "transformers",
                        "flash-hog",
                    }
                },
            },
        )
        result = run_training(
            TrainingConfig.model_validate(task["training_config"]), context
        )
    except BaseException as exc:
        progress = (
            json.loads((output / "progress.json").read_text())
            if (output / "progress.json").exists()
            else {}
        )
        result = {
            "result_type": "failed",
            "used_runtime_seconds": task["training_config"]["max_runtime_seconds"]
            if isinstance(exc, TimeoutError)
            else progress.get("training_time", 0),
            "val_losses": progress.get("val_losses", []),
            "cleanup_seconds": progress.get("cleanup_seconds", 0),
            "failure": "timeout"
            if isinstance(exc, TimeoutError)
            else f"{type(exc).__name__}: {exc}",
        }
        atomic_json(output / "result.json", result)
        raise
    atomic_json(output / "result.json", result)


if __name__ == "__main__":
    main()

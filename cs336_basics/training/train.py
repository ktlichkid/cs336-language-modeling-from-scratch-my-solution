"""
    uv run python -m cs336_basics.training.train \
        --config cs336_basics/training/config.yml \
        --device cuda:0 \
        --checkpoint-dir cs336_basics/ckpt \
        --wandb-project cs336-assignment1
"""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch
import wandb
from tqdm.auto import tqdm

from cs336_basics.data.dataloader import DataLoader
from cs336_basics.nn.nn_utils import (
    cross_entropy,
    gradient_clipping,
    learning_rate_schedule,
    load_checkpoint,
    save_checkpoint,
)
from cs336_basics.nn.transformer_lm import TransformerLM
from cs336_basics.optimizer.adamw import AdamW
from cs336_basics.training.utils import (
    TORCH_DTYPES,
    load_config,
    load_tokens,
    peak_memory_gb,
    seed_everything,
    validate,
    validate_full_dataset,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to the YAML training configuration.")
    parser.add_argument("--device", required=True, help="Training device (for example: cpu, cuda, or cuda:1).")
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume model, optimizer, and step from.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="Directory for saved checkpoints.")
    parser.add_argument("--run-name", help="W&B run name.")
    parser.add_argument("--wandb-project", required=True, help="W&B project name.")
    parser.add_argument("--wandb-entity", help="W&B entity.")
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        help="W&B mode. Use 'disabled' for a local smoke test.",
    )
    return parser.parse_args(argv)


def train(
    config: dict[str, Any],
    device_name: str,
    checkpoint_dir: Path,
    wandb_project: str,
    resume_from: Path | None = None,
    run_name: str | None = None,
    wandb_entity: str | None = None,
    wandb_mode: Literal["online", "offline", "disabled"] | None = None,
) -> None:
    data_config = config["data"]
    model_config = config["model"]
    optimizer_config = config["optimizer"]
    scheduler_config = config["scheduler"]
    training_config = config["training"]
    wandb_config = config["wandb"]

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    seed_everything(training_config["seed"])

    train_tokens = load_tokens(data_config["train_path"], data_config["token_dtype"])
    validation_tokens = load_tokens(data_config["validation_path"], data_config["token_dtype"])
    train_dataloader = DataLoader(
        dataset=train_tokens,
        batch_size=data_config["batch_size"],
        context_length=data_config["context_length"],
        device=str(device),
    )
    validation_dataloader = DataLoader(
        dataset=validation_tokens,
        batch_size=data_config["batch_size"],
        context_length=data_config["context_length"],
        device=str(device),
    )
    validation_batch_sequence, validation_batch_targets = validation_dataloader.sample_random_batch()
    model = TransformerLM(
        vocab_size=model_config["vocab_size"],
        context_length=data_config["context_length"],
        num_layers=model_config["num_layers"],
        d_model=model_config["d_model"],
        num_heads=model_config["num_heads"],
        d_ff=model_config["d_ff"],
        theta=model_config["theta"],
        device=device,
        dtype=TORCH_DTYPES[model_config["dtype"]],
    )
    optimizer = AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
        betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["epsilon"],
    )

    step = 0
    if resume_from is not None:
        step = load_checkpoint(resume_from, model, optimizer)

    max_steps = training_config["max_steps"]
    if step > max_steps:
        raise ValueError(f"Checkpoint step ({step}) is greater than training.max_steps ({max_steps}).")

    checkpoint_dir = checkpoint_dir.expanduser()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=wandb_project,
        entity=wandb_entity,
        name=run_name,
        mode=wandb_mode,
        tags=wandb_config["tags"],
        config=config,
        settings=wandb.Settings(silent=True),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_iterator = iter(train_dataloader)
    checkpoint_interval = training_config["checkpoint_interval"]
    progress = tqdm(total=max_steps, initial=step, desc="Training", unit="step", dynamic_ncols=True)
    try:
        while step < max_steps:
            try:
                sequence, targets = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_dataloader)
                sequence, targets = next(train_iterator)

            # Compute loss
            step_started_at = time.perf_counter()
            optimizer.zero_grad()
            logits = model(sequence)
            loss = cross_entropy(logits, targets)
            loss.backward()

            # Gradient clipping
            gradient_clipping(model.parameters(), max_l2_norm=training_config["gradient_clip_norm"])

            step += 1
            # Learning rate schedule
            learning_rate = learning_rate_schedule(
                step=step,
                lr_max=scheduler_config["max_learning_rate"],
                lr_min=scheduler_config["min_learning_rate"],
                warmup_iters=scheduler_config["warmup_steps"],
                cosine_cycle_iters=scheduler_config["cosine_cycle_steps"],
            )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate

            # Optimizer step
            optimizer.step()
            step_time = time.perf_counter() - step_started_at

            metrics = {
                "train/loss": loss.item(),
                "train/lr": learning_rate,
                "perf/step_time": step_time,
                "perf/tokens_per_sec": sequence.numel() / step_time,
                "perf/peak_memory_gb": peak_memory_gb(device),
            }

            # Validate on one fixed batch (to save time).
            validation_interval = training_config["validation_interval"]
            if validation_interval is not None and step % validation_interval == 0:
                validation_batch_loss = validate(validation_batch_sequence, validation_batch_targets, model)
                metrics["val/batch_loss"] = validation_batch_loss.item()

            should_save_checkpoint = (
                checkpoint_interval is not None and step % checkpoint_interval == 0
            ) or step == max_steps

            # Validate on full validation set
            if should_save_checkpoint:
                metrics["val/full_loss"] = validate_full_dataset(validation_dataloader, model)

            run.log(metrics, step=step)

            # Save checkpoint
            if should_save_checkpoint:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    iteration=step,
                    out=checkpoint_dir / f"step_{step}.pt",
                )

            progress.update(1)
    finally:
        progress.close()
        run.finish()


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    train(
        config,
        device_name=args.device,
        checkpoint_dir=args.checkpoint_dir,
        wandb_project=args.wandb_project,
        resume_from=args.resume,
        run_name=args.run_name,
        wandb_entity=args.wandb_entity,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()

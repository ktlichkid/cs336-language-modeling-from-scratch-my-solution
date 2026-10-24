import argparse
from contextlib import nullcontext
from pathlib import Path
from timeit import default_timer

import numpy as np
import torch
import torch.cuda.nvtx as nvtx

from cs336_basics.data.dataloader import DataLoader
from cs336_basics.nn.nn_utils import cross_entropy, gradient_clipping, learning_rate_schedule
from cs336_basics.nn.transformer_lm import TransformerLM
from cs336_basics.optimizer.adamw import AdamW


BATCH_SIZE = 4
VOCAB_SIZE = 10000
TRAIN_PATH = Path("./cs336-basics/cs336_basics/bpe/result/tokenized/TinyStoriesV2-GPT4-train.uint16.bin")

MODEL_CONFIG = {
    "small": (768, 3072, 12, 12),
    "medium": (1024, 4096, 24, 16),
    "large": (1280, 5120, 36, 20),
    "xl": (2560, 10240, 32, 32),
    "10B": (4608, 12288, 50, 36),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", choices=MODEL_CONFIG, default="small")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--mode", choices=("forward", "forward-backward", "full"), default="full")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--benchmark-steps", type=int, default=10)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--profile-memory", action="store_true")
    args = parser.parse_args()

    if args.context_length <= 0:
        parser.error("--context-length must be greater than 0")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be at least 0")
    if args.benchmark_steps <= 0:
        parser.error("--benchmark-steps must be greater than 0")
    return args


def precision_context(mixed_precision):
    if mixed_precision:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def warm_up_only(model, optimizer, sequence, target, steps, do_backward=True, do_optimizer=True, mixed_precision=False):
    for step in range(steps):
        optimizer.zero_grad()
        with precision_context(mixed_precision):
            logits = model(sequence)
            loss = cross_entropy(logits, target)

        if do_backward:
            loss.backward()

        if do_optimizer:
            gradient_clipping(
                model.parameters(),
                max_l2_norm=1.0,
            )

            lr = learning_rate_schedule(
                step=step + 1,
                lr_max=1e-3,
                lr_min=1e-4,
                warmup_iters=1000,
                cosine_cycle_iters=10000,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()

        torch.cuda.synchronize()


def benchmark(model, optimizer, sequence, target, steps, do_backward=True, do_optimizer=True, mixed_precision=False, profile_memory=False):
    times = []

    for step in range(steps):
        start = default_timer()
        if step == 0 and profile_memory:
            torch.cuda.memory._record_memory_history(max_entries=1000000)
        with nvtx.range("forward"):
            optimizer.zero_grad()
            with precision_context(mixed_precision):
                logits = model(sequence)
                loss = cross_entropy(logits, target)

        if do_backward:
            with nvtx.range("backward"):
                loss.backward()

        if do_optimizer:
            with nvtx.range("optimizer"):
                gradient_clipping(
                    model.parameters(),
                    max_l2_norm=1.0,
                )
                lr = learning_rate_schedule(
                    step=step + 1,
                    lr_max=1e-3,
                    lr_min=1e-4,
                    warmup_iters=1000,
                    cosine_cycle_iters=10000,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.step()


        torch.cuda.synchronize()
        if step == 0 and profile_memory:
            torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
            torch.cuda.memory._record_memory_history(enabled=None)
        times.append(default_timer() - start)

    print(f"mean total time {np.mean(times)}, std total time {np.std(times)}")


def main():
    args = parse_args()

    for i in range(torch.cuda.device_count()):
        print(torch.cuda.get_device_properties(i).name)

    train_tokens = np.memmap(TRAIN_PATH, dtype=np.uint16, mode="r")
    dataloader = DataLoader(
        dataset=train_tokens,
        batch_size=BATCH_SIZE,
        context_length=args.context_length,
        device="cuda:0",
    )
    sequence, target = dataloader.sample_random_batch()

    d_model, d_ff, num_layers, num_heads = MODEL_CONFIG[args.model_size]
    model = TransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=args.context_length,
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        theta=10000,
        device=torch.device("cuda:0"),
        dtype=torch.float32,
    )
    if args.compile:
        model = torch.compile(model)

    optimizer = AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    do_backward = args.mode != "forward"
    do_optimizer = args.mode == "full"
    warm_up_only(
        model,
        optimizer,
        sequence,
        target,
        args.warmup_steps,
        do_backward,
        do_optimizer,
        args.mixed_precision,
    )

    precision = "bf16" if args.mixed_precision else "fp32"
    compile_mode = "compiled" if args.compile else "eager"
    config_range = f"model={args.model_size},context={args.context_length},mode={args.mode},precision={precision},compile={compile_mode},warmup={args.warmup_steps},steps={args.benchmark_steps}"
    with nvtx.range("benchmark"), nvtx.range(config_range):
        benchmark(
            model,
            optimizer,
            sequence,
            target,
            args.benchmark_steps,
            do_backward,
            do_optimizer,
            args.mixed_precision,
            args.profile_memory,
        )


if __name__ == "__main__":
    main()

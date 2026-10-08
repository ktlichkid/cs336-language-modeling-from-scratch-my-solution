import os
import typing
from collections.abc import Iterable

import numpy as np
import torch
from einops import einsum, rearrange, reduce
from jaxtyping import Bool, Shaped, Float
from torch import Tensor


def silu(x: Shaped[Tensor, "*shape"]) -> Shaped[Tensor, "*shape"]:
    return x * torch.sigmoid(x)


def softmax(x: Shaped[Tensor, "*shape"], dim: int) -> Shaped[Tensor, "*shape"]:
    # TODO(mixed-precision): When x is lower precision, perform the max,
    # exponentiation, and reduction in float32, then cast the probabilities
    # back to the input dtype.

    exp = torch.exp(x - x.amax(dim=dim, keepdim=True))
    return exp / torch.sum(exp, dim=dim, keepdim=True)


def scaled_dot_product_attention(
    query: Shaped[Tensor, "... queries d_k"],
    key: Shaped[Tensor, "... keys d_k"],
    value: Shaped[Tensor, "... keys d_v"],
    mask: Bool[Tensor, "... queries keys"] | None = None,
) -> Shaped[Tensor, "... queries d_v"]:
    # TODO(mixed-precision): Keep the QK and probability-value contractions in
    # low precision, but normalize the attention logits in float32 (via
    # softmax) and cast the probabilities back before the value contraction.
    d_k = query.size(-1)
    logits = einsum(query, key, "... seq_q d_k, ... seq_k d_k -> ... seq_q seq_k") / (d_k**0.5)
    if mask is not None:
        logits.masked_fill_(~mask, -float("inf"))

    possibilities = softmax(logits, dim=-1)
    return einsum(possibilities, value, "... seq_q seq_k, ... seq_k d_v -> ... seq_q d_v")


def cross_entropy(logits: Shaped[Tensor, "... vocab"], labels: Shaped[Tensor, "..."]) -> Float[Tensor, ""]:
    # TODO(mixed-precision): Upcast lower-precision logits before log-sum-exp
    # and reduction. Keep the scalar loss in float32 rather than casting it
    # back, so backward and loss scaling start from a stable value.
    logits = rearrange(logits, "... vocab -> (...) vocab")
    labels = rearrange(labels, "... -> (...)")

    logits = logits - reduce(logits, "batch vocab -> batch 1", "max")

    log_sum_exp = logits.exp().sum(-1).log()

    target_logit = logits[torch.arange(len(labels), device=logits.device), labels]

    return (log_sum_exp - target_logit).mean()


def learning_rate_schedule(
    step: int, lr_max: float, lr_min: float, warmup_iters: int, cosine_cycle_iters: int
) -> float:
    if step <= warmup_iters:
        return lr_max / warmup_iters * step
    elif step <= cosine_cycle_iters:
        theta = (step - warmup_iters) / (cosine_cycle_iters - warmup_iters) * np.pi
        return lr_min + 0.5 * (1 + np.cos(theta)) * (lr_max - lr_min)
    else:
        return lr_min


@torch.no_grad()
def gradient_clipping(params: Iterable[torch.nn.Parameter], max_l2_norm: float):
    params = [p for p in params if p.grad is not None]

    # TODO(mixed-precision): Accumulate the global gradient norm in float32.
    # If loss scaling is used, unscale before computing this norm; apply the
    # resulting scale factor to gradients in their original dtype.
    l2 = (sum((p.grad**2).sum() for p in params)) ** 0.5

    if l2 > max_l2_norm:
        scale = max_l2_norm / (l2 + 1e-6)

        for p in params:
            p.grad *= scale


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }

    torch.save(checkpoint, out)


def load_checkpoint(
    ckpt_file: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    checkpoint = torch.load(ckpt_file)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]

import torch
from einops import einsum
from jaxtyping import Bool, Shaped
from torch import Tensor


def silu(x: Shaped[Tensor, "*shape"]) -> Shaped[Tensor, "*shape"]:
    return x * torch.sigmoid(x)


def softmax(x: Shaped[Tensor, "*shape"], dim: int) -> Shaped[Tensor, "*shape"]:

    exp = torch.exp(x - x.amax(dim=dim, keepdim=True))
    return exp / torch.sum(exp, dim=dim, keepdim=True)


def scaled_dot_product_attention(
    query: Shaped[Tensor, "... queries d_k"],
    key: Shaped[Tensor, "... keys d_k"],
    value: Shaped[Tensor, "... keys d_v"],
    mask: Bool[Tensor, "... queries keys"] | None = None,
) -> Shaped[Tensor, "... queries d_v"]:
    d_k = query.size(-1)
    logits = einsum(query, key, "... seq_q d_k, ... seq_k d_k -> ... seq_q seq_k") / (d_k**0.5)
    if mask is not None:
        logits.masked_fill_(~mask, -float("inf"))

    possibilities = softmax(logits, dim=-1)
    return einsum(possibilities, value, "... seq_q seq_k, ... seq_k d_v -> ... seq_q d_v")

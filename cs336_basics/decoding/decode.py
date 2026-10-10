import torch
from jaxtyping import Int
from jaxtyping import Float
from torch import Tensor

from cs336_basics.nn.nn_utils import softmax
from cs336_basics.nn.transformer_lm import TransformerLM


def top_p_sample(last_logits: Float[Tensor, "batch vocab_size"], top_p: float) -> Int[Tensor, "batch 1"]:
    probs = softmax(last_logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)

    cum_prob = torch.cumsum(sorted_probs, dim=-1)
    mask = (cum_prob - sorted_probs) >= top_p
    sorted_probs[mask] = 0.0
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    sampled = torch.multinomial(sorted_probs, num_samples=1)
    return torch.gather(sorted_indices, dim=-1, index=sampled)


def decode_one_step(
    logits: Float[Tensor, "batch sequence_length vocab_size"], temperature: float, top_p: float
) -> Int[Tensor, "batch 1"]:
    last_logits = logits[..., -1, :].reshape(-1, logits.shape[-1])

    if temperature == 0:
        return torch.argmax(last_logits, dim=-1).unsqueeze(-1)
    else:
        return top_p_sample(last_logits / temperature, top_p=top_p)


def decode(
    prompt: Int[Tensor, "1 sequence_length"],
    model: TransformerLM,
    end_token: int,
    limit: int,
    temperature: float,
    top_p: float,
) -> list[int]:
    # to stop properly, for now only batch = 1 is supported
    result = []
    next_token = None
    context_length = model.context_length
    while next_token != end_token and len(result) < limit:
        prompt = prompt[:, -context_length:]  # allowed context window
        logits = model(prompt)
        next_token_tensor = decode_one_step(logits, temperature=temperature, top_p=top_p)
        prompt = torch.cat([prompt, next_token_tensor], dim=-1)
        next_token = next_token_tensor.item()
        result.append(next_token)

    return result

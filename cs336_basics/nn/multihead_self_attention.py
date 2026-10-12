import torch
from einops import rearrange
from jaxtyping import Int, Shaped
from torch import Tensor

from cs336_basics.nn.linear import Linear
from cs336_basics.nn.nn_utils import scaled_dot_product_attention
from cs336_basics.nn.rope import RoPE


class MultiheadSelfAttention(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RoPE | None,
        device: torch.device | None,
        dtype: torch.dtype | None,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        self.rope = rope

        self.device = device if device else torch.device("cpu")
        self.dtype = dtype if dtype else torch.float32

        self.q_proj = Linear(d_model, d_model, device=self.device, dtype=self.dtype)
        self.k_proj = Linear(d_model, d_model, device=self.device, dtype=self.dtype)
        self.v_proj = Linear(d_model, d_model, device=self.device, dtype=self.dtype)
        self.output_proj = Linear(d_model, d_model, device=self.device, dtype=self.dtype)

    def forward(
        self,
        x: Shaped[Tensor, "... sequence_length {self.d_model}"],
        token_positions: Int[Tensor, "... sequence_length"] | None = None,
    ) -> Shaped[Tensor, "... sequence_length {self.d_model}"]:

        q = self.q_proj(x)
        q = rearrange(q, "... seq (head d_k) -> ... head seq d_k", head=self.num_heads, d_k=self.d_k)
        k = self.k_proj(x)
        k = rearrange(k, "... seq (head d_k) -> ... head seq d_k", head=self.num_heads, d_k=self.d_k)
        v = self.v_proj(x)
        v = rearrange(v, "... seq (head d_v) -> ... head seq d_v", head=self.num_heads, d_v=self.d_v)

        seq_len = q.shape[-2]
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            rope_positions = rearrange(
                token_positions,
                "... seq -> ... 1 seq",
            )  # adding head dimension for broadcasting

            q = self.rope(q, rope_positions)
            k = self.rope(k, rope_positions)

        mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool))

        attention = scaled_dot_product_attention(q, k, v, mask)
        attention = rearrange(attention, "... head seq d_v -> ... seq (head d_v)")
        return self.output_proj(attention)

    def reset_parameters(self):
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.v_proj.reset_parameters()
        self.output_proj.reset_parameters()

    def reset_parameters_with_given_weights(
        self,
        weight1: Shaped[Tensor, "{self.d_model} {self.d_model}"],
        weight2: Shaped[Tensor, "{self.d_model} {self.d_model}"],
        weight3: Shaped[Tensor, "{self.d_model} {self.d_model}"],
        weight4: Shaped[Tensor, "{self.d_model} {self.d_model}"],
    ):
        # for unit test
        self.q_proj.reset_parameters_with_given_weights(weight1)
        self.k_proj.reset_parameters_with_given_weights(weight2)
        self.v_proj.reset_parameters_with_given_weights(weight3)
        self.output_proj.reset_parameters_with_given_weights(weight4)

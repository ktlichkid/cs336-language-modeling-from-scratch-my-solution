import torch
from jaxtyping import Int, Shaped
from torch import Tensor

from cs336_basics.nn.multihead_self_attention import MultiheadSelfAttention
from cs336_basics.nn.positionwise_feedforward import PositionwiseFeedForward
from cs336_basics.nn.rmsnorm import RMSNorm
from cs336_basics.nn.rope import RoPE


class TransformerBlock(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None,
        rope: RoPE | None,
        device: torch.device | None,
        dtype: torch.dtype | None,
    ):
        super().__init__()
        self.device = device if device else torch.device("cpu")
        self.dtype = dtype if dtype else torch.float32
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_heads = num_heads
        self.rope = rope

        self.ln1 = RMSNorm(d_model, device=self.device, dtype=self.dtype)
        self.attn = MultiheadSelfAttention(
            d_model=d_model, num_heads=num_heads, rope=rope, device=self.device, dtype=self.dtype
        )

        self.ln2 = RMSNorm(d_model, device=self.device, dtype=self.dtype)
        self.ffn = PositionwiseFeedForward(d_model, d_ff=d_ff, device=self.device, dtype=self.dtype)

    def reset_parameters(self):
        self.attn.reset_parameters()
        self.ffn.reset_parameters()
        self.ln1.reset_parameters()
        self.ln2.reset_parameters()

    def _sublayer_attn(
        self,
        x: Shaped[Tensor, "... sequence_length {self.d_model}"],
        token_positions: Int[Tensor, "... sequence_length"] | None = None,
    ) -> Shaped[Tensor, "... sequence_length {self.d_model}"]:
        normed = self.ln1(x)
        attn_out = self.attn(normed, token_positions)
        return x + attn_out

    def _sublayer_ff(
        self, x: Shaped[Tensor, "... sequence_length {self.d_model}"]
    ) -> Shaped[Tensor, "... sequence_length {self.d_model}"]:
        normed = self.ln2(x)
        ff_out = self.ffn(normed)
        return x + ff_out

    def forward(
        self,
        x: Shaped[Tensor, "... sequence_length {self.d_model}"],
        token_positions: Int[Tensor, "... sequence_length"] | None = None,
    ) -> Shaped[Tensor, "... sequence_length {self.d_model}"]:
        return self._sublayer_ff(self._sublayer_attn(x, token_positions))

import torch
from einops import rearrange
from jaxtyping import Int, Shaped
from torch import Tensor


class RoPE(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        super().__init__()

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device if device else torch.device("cpu")

        # Let's use float32 first, as RoPE matrices are fixed, and would allocate constant memory; will see if this causes any issues
        k = torch.arange(0, self.d_k, 2, dtype=torch.float32, device=self.device)
        inv_freq = 1.0 / self.theta ** (k / self.d_k)
        positions = torch.arange(self.max_seq_len, dtype=torch.float32, device=self.device)
        angle = torch.outer(positions, inv_freq)
        assert angle.shape == (self.max_seq_len, self.d_k // 2)

        cos = angle.cos()
        sin = angle.sin()
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(
        self,
        x: Shaped[Tensor, "... sequence_length {self.d_k}"],
        token_positions: Int[Tensor, "... sequence_length"],
    ) -> Shaped[Tensor, "... sequence_length {self.d_k}"]:
        # Mixed precision is already handled here: rotations use float32 and
        # the result is returned in the input dtype.
        out_type = x.dtype
        x = x.to(torch.float32)

        cos_theta = self.cos[token_positions]
        sin_theta = self.sin[token_positions]

        x = rearrange(
            x,
            "... seq_len (half_d two) -> ... seq_len half_d two",
            two=2,
        )

        x1 = x[..., 0]
        x2 = x[..., 1]

        y1 = x1 * cos_theta - x2 * sin_theta
        y2 = x1 * sin_theta + x2 * cos_theta

        y = torch.stack([y1, y2], dim=-1)
        y = rearrange(y, "... seq_len half_d two -> ... seq_len (half_d two)")

        return y.to(out_type)

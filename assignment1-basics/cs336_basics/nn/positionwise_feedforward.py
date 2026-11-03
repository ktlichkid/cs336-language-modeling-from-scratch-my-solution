import torch
from jaxtyping import Shaped
from torch import Tensor

from cs336_basics.nn.linear import Linear
from cs336_basics.nn.nn_utils import silu


class PositionwiseFeedForward(torch.nn.Module):
    # Essentially this is the swiglu for transformer
    # This module is not called swiglu, because fundamentally in math swiglu doesn't apply the linear projection
    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.d_model = d_model
        self.d_ff = round(d_model / 24) * 64 if not d_ff else d_ff
        self.device = device if device else torch.device("cpu")
        self.dtype = dtype if dtype else torch.float32

        self.w1 = Linear(self.d_model, self.d_ff, self.device, self.dtype)
        self.w2 = Linear(self.d_ff, self.d_model, self.device, self.dtype)
        self.w3 = Linear(self.d_model, self.d_ff, self.device, self.dtype)

    def reset_parameters(self):
        self.w1.reset_parameters()
        self.w2.reset_parameters()
        self.w3.reset_parameters()

    def forward(self, x: Shaped[Tensor, "... {self.d_model}"]) -> Shaped[Tensor, "... {self.d_model}"]:
        return self.w2(silu(self.w1(x)) * self.w3(x))

    def reset_parameters_with_given_weights(
        self,
        weight1: Shaped[Tensor, "{self.d_ff} {self.d_model}"],
        weight2: Shaped[Tensor, "{self.d_model} {self.d_ff}"],
        weight3: Shaped[Tensor, "{self.d_ff} {self.d_model}"],
    ):
        self.w1.reset_parameters_with_given_weights(weight1)
        self.w2.reset_parameters_with_given_weights(weight2)
        self.w3.reset_parameters_with_given_weights(weight3)

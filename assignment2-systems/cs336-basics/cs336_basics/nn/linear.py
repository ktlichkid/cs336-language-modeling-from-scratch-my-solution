import math

import torch
from einops import einsum
from jaxtyping import Shaped
from torch import Tensor


class Linear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.device = device if device else torch.device("cpu")
        self.dtype = dtype if dtype else torch.float32
        self.weight = torch.nn.Parameter(
            torch.empty(out_features, in_features, dtype=self.dtype).to(self.device), requires_grad=True
        )
        self.reset_parameters()

    def reset_parameters(self):
        std = math.sqrt(2 / (self.in_features + self.out_features))
        torch.nn.init.trunc_normal_(
            self.weight,
            mean=0.0,
            std=std,
            a=-3.0 * std,
            b=3.0 * std,
        )

    def reset_parameters_with_given_weights(self, weights: Shaped[Tensor, " {self.out_features} {self.in_features}"]):
        # for unit test
        with torch.no_grad():
            self.weight.copy_(weights)

    def forward(self, x: Shaped[Tensor, " ... {self.in_features}"]) -> Shaped[Tensor, " ... {self.out_features}"]:
        return einsum(self.weight, x, "d_out d_in, ... d_in -> ... d_out")

import torch
from einops import reduce, einsum
from jaxtyping import Shaped
from torch import Tensor


class RMSNorm(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.d_model = d_model
        self.eps = eps
        self.device = device if device else torch.device("cpu")
        self.dtype = dtype if dtype else torch.float32

        self.weight = torch.nn.Parameter(torch.ones(d_model, dtype=self.dtype).to(self.device), requires_grad=True)

    def forward(self, x: Shaped[Tensor, " ... {self.d_model}"]) -> Shaped[Tensor, " ... {self.d_model}"]:
        # Mixed precision is already handled here: normalization statistics are
        # computed in float32 and the result is returned in the input dtype.
        in_dtype = x.dtype
        x = x.to(torch.float32)
        squared_sum = reduce(x**2, "... d_model -> ... 1", "sum")
        rms = torch.sqrt(squared_sum / self.d_model + self.eps)

        result = einsum(x / rms, self.weight.to(torch.float32), "... d_model, d_model -> ... d_model")
        return result.to(in_dtype)

    def reset_parameters_with_given_weights(self, weights: Shaped[Tensor, " {self.d_model}"]):
        with torch.no_grad():
            self.weight.copy_(weights)

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

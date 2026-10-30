import torch
from jaxtyping import Int, Shaped
from torch import Tensor


class Embedding(torch.nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device if device else torch.device("cpu")
        self.dtype = dtype if dtype else torch.float32

        self.weight = torch.nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=self.dtype).to(self.device), requires_grad=True
        )
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.trunc_normal_(
            self.weight,
            mean=0.0,
            std=1.0,
            a=-3.0,
            b=3.0,
        )

    def reset_parameters_with_given_weights(
        self, weights: Shaped[Tensor, "{self.num_embeddings} {self.embedding_dim}"]
    ):
        # For unit test
        with torch.no_grad():
            self.weight.copy_(weights)

    def forward(self, x: Int[Tensor, "..."]) -> Shaped[Tensor, "... {self.embedding_dim}"]:
        return self.weight[x]

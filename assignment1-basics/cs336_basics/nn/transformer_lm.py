import torch
from jaxtyping import Int, Shaped
from torch import Tensor

from cs336_basics.nn.embedding import Embedding
from cs336_basics.nn.linear import Linear
from cs336_basics.nn.rmsnorm import RMSNorm
from cs336_basics.nn.rope import RoPE
from cs336_basics.nn.transformer_block import TransformerBlock


class TransformerLM(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int | None,
        theta: float,
        device: torch.device | None,
        dtype: torch.dtype | None,
    ):
        super().__init__()

        self.device = device if device else torch.device("cpu")
        self.dtype = dtype if dtype else torch.float32
        self.context_length = context_length

        self.rope = RoPE(theta=theta, d_k=d_model // num_heads, max_seq_len=context_length, device=self.device)
        self.token_embeddings = Embedding(vocab_size, d_model, device=self.device, dtype=self.dtype)

        self.layers = torch.nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    rope=self.rope,
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(num_layers)
            ]
        )

        self.ln_final = RMSNorm(d_model, device=self.device, dtype=self.dtype)
        self.lm_head = Linear(d_model, vocab_size, device=self.device, dtype=self.dtype)
        self.reset_parameters()

    def reset_parameters(self):
        self.token_embeddings.reset_parameters()
        for layer in self.layers:
            layer.reset_parameters()

        self.ln_final.reset_parameters()
        self.lm_head.reset_parameters()

    def forward(self, x: Int[Tensor, "... sequence_length"]) -> Shaped[Tensor, "... sequence_length vocab_size"]:
        embeddings = self.token_embeddings(x)
        for layer in self.layers:
            embeddings = layer(embeddings)

        logits = self.lm_head(self.ln_final(embeddings))  # for training, so softmax not needed
        return logits

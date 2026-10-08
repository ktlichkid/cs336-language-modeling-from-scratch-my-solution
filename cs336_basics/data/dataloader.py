import math
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import torch
from jaxtyping import Int
from torch import Tensor


class DataLoader:
    def __init__(
        self,
        dataset: npt.NDArray,
        batch_size: int,
        context_length: int,
        device: str,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.context_length = context_length
        self.device = device

        self.rng = np.random.default_rng(seed=42)  # TODO: enable global seeds to control randomness
        self.random_rng = np.random.default_rng()
        self.starts = np.arange(
            0,
            len(dataset) - context_length,
            context_length,
        )
        self.num_sequences = len(self.starts)

    def __len__(self) -> int:
        return math.ceil(self.num_sequences / self.batch_size)

    def __iter__(
        self,
    ) -> Iterator[tuple[Int[Tensor, "..."], Int[Tensor, "..."]]]:
        self.rng.shuffle(self.starts)

        for i in range(0, self.num_sequences, self.batch_size):
            batch_starts = self.starts[i : i + self.batch_size]
            yield self._make_batch(batch_starts)

    def sample_random_batch(
        self,
    ) -> tuple[Int[Tensor, "..."], Int[Tensor, "..."]]:
        num_possible_starts = len(self.dataset) - self.context_length
        batch_starts = self.random_rng.integers(
            0,
            num_possible_starts,
            size=self.batch_size,
        )
        return self._make_batch(batch_starts)

    def _make_batch(
        self,
        batch_starts: npt.NDArray[np.integer],
    ) -> tuple[Int[Tensor, "..."], Int[Tensor, "..."]]:
        sequences = np.stack([self.dataset[start : start + self.context_length] for start in batch_starts])

        targets = np.stack([self.dataset[start + 1 : start + self.context_length + 1] for start in batch_starts])

        return (
            torch.as_tensor(
                sequences,
                dtype=torch.long,
                device=self.device,
            ),
            torch.as_tensor(
                targets,
                dtype=torch.long,
                device=self.device,
            ),
        )

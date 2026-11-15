from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Int
from numpy.typing import NDArray


class Batch[A: (Array, NDArray)](eqx.Module):
    input_ids: Int[A, "... seq_len"]
    labels: Int[A, "... seq_len"]

    def sequence_length(self):
        return self.input_ids.shape[-1]

    def n_sequences(self):
        return self.input_ids.shape[-2] if self.input_ids.ndim >= 2 else 1

    def to_jax(self):
        return jax.tree.map(jnp.asarray, self)


def prefetch_batches(reader, requests):
    """One host lookahead block; GPU transfers stay on the calling thread."""
    from concurrent.futures import ThreadPoolExecutor

    iterator = iter(requests)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="token-prefetch") as pool:
        request = next(iterator, None)
        future = pool.submit(reader, *request) if request is not None else None
        while future is not None:
            current = future.result()
            request = next(iterator, None)
            future = pool.submit(reader, *request) if request is not None else None
            yield current

import torch
from torch import Tensor
from torch.nn import Parameter


def slice_weight(weight: Tensor, world_size: int, rank: int) -> Parameter:
    length = weight.shape[0]
    return torch.nn.Parameter(
        weight.detach()[
            length // world_size * rank: length // world_size * (rank + 1)].clone()
    )
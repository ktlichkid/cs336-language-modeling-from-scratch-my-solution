import torch
from torch import Tensor
from torch._utils import (
    _flatten_dense_tensors,
    _unflatten_dense_tensors,
)
import torch.distributed as dist


class NaiveDDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

        with torch.no_grad():
            for param in module.parameters():
                dist.broadcast(param, src=0)

    def forward(self, *inputs, **kwargs) -> Tensor:
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        world_size = dist.get_world_size()
        grads = [param.grad for param in self.module.parameters() if param.grad is not None]
        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        unflat = _unflatten_dense_tensors(flat, grads)

        i = 0
        for param in self.module.parameters():
            if param.grad is None:
                continue
            param.grad = unflat[i]
            param.grad.div_(world_size)
            i += 1

    def sync_gradients(self):
        world_size = dist.get_world_size()
        for param in self.module.parameters():
            if param.grad is None:
                continue

            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(world_size)

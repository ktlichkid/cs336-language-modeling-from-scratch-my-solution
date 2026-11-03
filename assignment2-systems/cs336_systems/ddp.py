from torch.nn import Parameter

import torch
from torch import Tensor
import torch.distributed as dist


class DDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        self.handles = []

        def overlap_all_reduce(parameter: Parameter):
            if parameter.grad is not None:
                handle = dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, async_op=True)
                self.handles.append(handle)

        with torch.no_grad():
            for param in module.parameters():
                dist.broadcast(param, src=0)
                if param.requires_grad:
                    param.register_post_accumulate_grad_hook(hook=overlap_all_reduce)

    def forward(self, *inputs, **kwargs) -> Tensor:
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        for handle in self.handles:
            handle.wait()
        self.handles.clear()

        world_size = dist.get_world_size()
        for param in self.module.parameters():
            if param.grad is None:
                continue
            param.grad.div_(world_size)

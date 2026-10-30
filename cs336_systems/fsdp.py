import torch
import torch.distributed as dist

from cs336_basics.nn.embedding import Embedding
from cs336_basics.nn.linear import Linear
from cs336_systems.utils import slice_weight


class FSDP(torch.nn.Module):
    """A small FSDP implementation for the sequential assignment model."""

    def __init__(self, module: torch.nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()

        self.layers = [layer for layer in module.modules() if isinstance(layer, (Linear, Embedding))]
        self.local_weights = {}
        self.full_shapes = {}
        self.param_to_layer = {}
        self.forward_handles = {}
        self.gradient_handles = []

        for layer in self.layers:
            full_shape = tuple(layer.weight.shape)
            local_weight = slice_weight(layer.weight, self.world_size, self.rank)
            layer.weight = torch.nn.Parameter(local_weight.detach().float())

            self.local_weights[layer] = layer.weight.data
            self.full_shapes[layer] = full_shape
            self.param_to_layer[layer.weight] = layer

            layer.register_forward_pre_hook(self._forward_pre_hook)
            layer.register_forward_hook(self._forward_post_hook)
            layer.register_full_backward_pre_hook(self._backward_pre_hook)
            layer.weight.register_post_accumulate_grad_hook(
                lambda parameter, current_layer=layer: self._reduce_gradient(current_layer, parameter)
            )

    def _gather_weight(self, layer: torch.nn.Module, async_op: bool):
        local_weight = self.local_weights[layer]
        if self.compute_dtype is not None:
            local_weight = local_weight.to(self.compute_dtype)

        full_weight = torch.empty(
            self.full_shapes[layer],
            device=local_weight.device,
            dtype=local_weight.dtype,
        )
        handle = dist.all_gather_into_tensor(full_weight, local_weight.contiguous(), async_op=async_op)
        return full_weight, handle, local_weight

    def _start_gather(self, layer: torch.nn.Module):
        self.forward_handles[layer] = self._gather_weight(layer, async_op=True)

    def _forward_pre_hook(self, layer: torch.nn.Module, inputs):
        full_weight, handle, _ = self.forward_handles.pop(layer)
        handle.wait()
        layer.weight.data = full_weight

    def _forward_post_hook(self, layer: torch.nn.Module, inputs, output):
        layer.weight.data = self.local_weights[layer]

        next_index = self.layers.index(layer) + 2
        if next_index < len(self.layers):
            self._start_gather(self.layers[next_index])

    def _backward_pre_hook(self, layer: torch.nn.Module, grad_output):
        full_weight, _, _ = self._gather_weight(layer, async_op=False)
        layer.weight.data = full_weight

    def _reduce_gradient(self, layer: torch.nn.Module, parameter: torch.nn.Parameter):
        full_gradient = parameter.grad.detach().float().contiguous()
        local_gradient = torch.empty_like(self.local_weights[layer])

        parameter.grad = None
        parameter.data = self.local_weights[layer]
        handle = dist.reduce_scatter_tensor(local_gradient, full_gradient, async_op=True)
        parameter.grad = local_gradient
        self.gradient_handles.append((handle, local_gradient, full_gradient))

    def forward(self, *inputs, **kwargs):
        for layer in self.layers[:2]:
            self._start_gather(layer)
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        with torch.no_grad():
            for handle, local_gradient, _ in self.gradient_handles:
                handle.wait()
                local_gradient.div_(self.world_size)
            self.gradient_handles.clear()

            for parameter in self.module.parameters():
                if parameter in self.param_to_layer:
                    continue
                dist.all_reduce(parameter.grad)
                parameter.grad.div_(self.world_size)

    def gather_full_params(self) -> dict[str, torch.Tensor]:
        result = {}
        with torch.no_grad():
            for name, parameter in self.module.named_parameters():
                layer = self.param_to_layer.get(parameter)
                if layer is None:
                    result[name] = parameter.detach().clone()
                    continue

                local_weight = self.local_weights[layer]
                full_weight = torch.empty(
                    self.full_shapes[layer],
                    device=local_weight.device,
                    dtype=local_weight.dtype,
                )
                dist.all_gather_into_tensor(full_weight, local_weight)
                result[name] = full_weight
        return result

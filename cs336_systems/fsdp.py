import torch
import torch.distributed as dist

from cs336_basics.nn.linear import Linear
from cs336_basics.nn.embedding import Embedding
from cs336_systems.utils import slice_weight


class FSDP(torch.nn.Module):

    def __init__(self, module: torch.nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.target_layers = []
        self.module = module
        self.layer_to_handle = {}
        for layer in module.modules():
            if isinstance(layer, (Linear, Embedding)):
                self.target_layers.append(layer)
                local_weight = slice_weight(layer.weight, self.world_size, self.rank)
                layer.weight = local_weight

                def forward_pre_hook(module_layer, inputs):
                    current_index = self.target_layers.index(module_layer)
                    if current_index == 0:  # all gather first three layers
                        for init_layer in self.target_layers[0:2]:
                            full_weight_shape = list(init_layer.weight.shape)
                            full_weight_shape[0] = full_weight_shape[0] * self.world_size
                            full_weight = torch.empty(full_weight_shape, device=init_layer.weight.device, dtype=init_layer.weight.dtype)
                            handle = dist.all_gather_into_tensor(full_weight, init_layer.weight, async_op=True)
                            init_layer.weight = torch.nn.Parameter(full_weight)
                            self.layer_to_handle[init_layer] = handle

                    self.layer_to_handle[module_layer].wait()
                    self.layer_to_handle.pop(module_layer)

                layer.register_forward_pre_hook(forward_pre_hook)

                def forward_post_hook(module_layer, inputs, outputs):
                    scattered_weight = slice_weight(module_layer.weight, self.world_size, self.rank)
                    module_layer.weight = scattered_weight
                    current_index = self.target_layers.index(module_layer)
                    if current_index < len(self.target_layers) - 2:
                        target_layer = self.target_layers[current_index + 2]
                        full_weight_shape = list(target_layer.weight.shape)
                        full_weight_shape[0] = full_weight_shape[0] * self.world_size
                        full_weight = torch.empty(full_weight_shape, device=target_layer.weight.device, dtype=target_layer.weight.dtype)
                        handle = dist.all_gather_into_tensor(full_weight, target_layer.weight, async_op=True)
                        target_layer.weight = torch.nn.Parameter(full_weight)
                        self.layer_to_handle[target_layer] = handle

                layer.register_forward_hook(forward_post_hook)



    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        pass
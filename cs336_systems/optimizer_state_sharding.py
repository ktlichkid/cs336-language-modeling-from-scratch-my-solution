from typing import Type, Any, Callable

import torch
from torch.optim import Optimizer
import torch.distributed as dist


class OptimizerStateSharding(Optimizer):

    def __init__(self, params, optimizer_cls: Type[Optimizer], **kwargs: Any):

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.param_counter = 0
        self.param_to_owner = {}
        self._pending_local_param_groups = []
        self.optimizer = None

        super().__init__(params, defaults=kwargs)  # this one holds all the params

        self.optimizer = optimizer_cls(self._pending_local_param_groups, **kwargs) # this one holds sharded params
        self._pending_local_param_groups.clear()

    def step(self, closure: Callable | None = None, **kwargs):
        loss = self.optimizer.step(closure, **kwargs)

        with torch.no_grad():
            for param_group in self.param_groups:
                for param in param_group["params"]:
                    dist.broadcast(param, src=self.param_to_owner[param])

        return loss


    def add_param_group(self, param_group: dict[str, Any]):
        super().add_param_group(param_group)

        my_params = []
        for param in param_group["params"]:
            owner = self.param_counter % self.world_size
            self.param_to_owner[param] = owner
            self.param_counter += 1
            if owner == self.rank:
                my_params.append(param)

        local_param_group = dict(param_group)
        local_param_group["params"] = my_params
        if self.optimizer is not None:
            self.optimizer.add_param_group(local_param_group)
        else:
            self._pending_local_param_groups.append(local_param_group)

    def state_dict(self) -> dict[str, Any]:
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state_dict)

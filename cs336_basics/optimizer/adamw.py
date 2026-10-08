from collections.abc import Callable

from torch.optim import Optimizer


class AdamW(Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8):

        defaults = {
            "lr": lr,
            "beta_1": betas[0],
            "beta_2": betas[1],
            "eps": eps,
            "gamma": weight_decay,
        }
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):
        loss = None if closure is None else closure()

        # TODO(mixed-precision): For lower-precision parameters, convert
        # gradients to float32 and keep the first/second moments and parameter
        # update in float32. Use float32 master parameters (and copy the updated
        # values back) to avoid losing small updates when casting to fp16/bf16.
        # Integrate gradient unscaling/non-finite detection if fp16 loss scaling
        # is enabled by the training loop.
        for group in self.param_groups:
            lr = group["lr"]
            beta_1 = group["beta_1"]
            beta_2 = group["beta_2"]
            eps = group["eps"]
            gamma = group["gamma"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.data
                state = self.state[p]
                t = state.get("t", 1)

                lr_t = lr * (1 - beta_2**t) ** 0.5 / (1 - beta_1**t)
                p.data -= lr * gamma * p.data

                m = state.get("m", 0)
                m = beta_1 * m + (1 - beta_1) * grad
                state["m"] = m
                v = state.get("v", 0)
                v = beta_2 * v + (1 - beta_2) * grad**2
                state["v"] = v

                p.data -= lr_t * m / (v.sqrt() + eps)
                state["t"] = t + 1

        return loss

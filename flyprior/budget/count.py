"""Parameter and unrolled-FLOP counting (SPEC section 7.1).

FLOPs come from torch.utils.flop_counter at batch 1, which counts 2 per multiply-accumulate in
convolutions and matmuls only. Recurrent models unroll their timesteps inside forward, so one
call counts the unrolled graph. Models are built and run on the meta device: shapes only.
"""

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode


def params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def flops(model: nn.Module, input_shape: tuple[int, ...]) -> int:
    device = next(model.parameters()).device
    x = torch.zeros(input_shape, device=device)
    was_training = model.training
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    model.train(was_training)
    return int(counter.get_total_flops())


def measure(build, input_shape: tuple[int, ...]) -> dict[str, int]:
    """`build` is a zero-argument callable returning the model."""
    with torch.device("meta"):
        model = build()
    return {"params": params(model), "flops": flops(model, input_shape)}

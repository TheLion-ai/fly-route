"""Top-1 accuracy in percentage points."""

import torch

from flyprior.data.transforms import batches


@torch.no_grad()
def top1(
    model, x: torch.Tensor, y: torch.Tensor, pipe, batch_size: int, bf16: bool, transform=None
) -> float:
    """`transform` (optional) is applied to each normalized batch, e.g. band dropout."""
    model.eval()
    correct = 0
    for idx in batches(len(y), batch_size, x.device):
        xb = pipe.normalize(x[idx])
        if transform is not None:
            xb = transform(xb)
        with torch.autocast(x.device.type, torch.bfloat16, enabled=bf16):
            pred = model(xb).argmax(1)
        correct += (pred == y[idx]).sum().item()
    return 100.0 * correct / len(y)

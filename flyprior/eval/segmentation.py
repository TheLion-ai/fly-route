"""Mean IoU over the three trimap classes (pet, background, border), in points."""

import torch

from flyprior.data.transforms import batches


@torch.no_grad()
def class_iou(
    model,
    x: torch.Tensor,
    masks: torch.Tensor,
    pipe,
    batch_size: int,
    bf16: bool,
    n_classes: int = 3,
) -> torch.Tensor:
    """IoU of every class as a fraction, in class-index order."""
    model.eval()
    conf = torch.zeros(n_classes, n_classes, dtype=torch.int64, device=x.device)
    for idx in batches(len(masks), batch_size, x.device):
        with torch.autocast(x.device.type, torch.bfloat16, enabled=bf16):
            pred = model(pipe.normalize(x[idx])).argmax(1)
        conf += torch.bincount(
            masks[idx].flatten() * n_classes + pred.flatten(), minlength=n_classes**2
        ).view(n_classes, n_classes)
    inter = conf.diag().double()
    union = conf.sum(0).double() + conf.sum(1).double() - inter
    return inter / union.clamp(min=1)


def miou(model, x, masks, pipe, batch_size: int, bf16: bool, n_classes: int = 3) -> float:
    return 100.0 * class_iou(model, x, masks, pipe, batch_size, bf16, n_classes).mean().item()

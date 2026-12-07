"""Procedural v3 regimes for CHW or NCHW torch tensors.

Outputs stay on the input device and preserve its dtype. Sequence tensors use
(N, T, C, H, W) for batched inputs and (T, C, H, W) for individual images.
Give stochastic transforms a seeded torch.Generator to reproduce their draws.
"""

import math
from collections.abc import Mapping, Sequence
from functools import lru_cache

import torch
import torch.nn.functional as F


def _batch(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if x.ndim not in (3, 4) or min(x.shape[-3:]) < 1:
        raise ValueError("Expected nonempty CHW or NCHW image dimensions")
    if x.dtype != torch.uint8 and not x.is_floating_point():
        raise TypeError("Transforms require uint8 or floating-point tensors")
    return (x.unsqueeze(0), True) if x.ndim == 3 else (x, False)


def _rand(
    shape: tuple[int, ...],
    x: torch.Tensor,
    gen: torch.Generator | None,
) -> torch.Tensor:
    # A CPU generator also works with MPS, which may lack device-local generators.
    return torch.rand(
        shape,
        generator=gen,
        device=gen.device if gen is not None else x.device,
        dtype=torch.float32,
    ).to(x.device)


def _restore(result: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.uint8:
        return result.round().clamp(0, 255).to(torch.uint8)
    return result.to(x.dtype)


def _float(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return _restore(F.interpolate(_float(x), size=size, mode="bilinear", align_corners=False), x)


def _rect_mask(
    canvas: tuple[int, int],
    top: torch.Tensor,
    left: torch.Tensor,
    height: int | torch.Tensor,
    width: int | torch.Tensor,
) -> torch.Tensor:
    rows = torch.arange(canvas[0], device=top.device)
    cols = torch.arange(canvas[1], device=top.device)
    dy = rows - top[..., None]
    dx = cols - left[..., None]
    if isinstance(height, torch.Tensor):
        height = height[..., None]
    if isinstance(width, torch.Tensor):
        width = width[..., None]
    return ((dy >= 0) & (dy < height))[..., :, None] & ((dx >= 0) & (dx < width))[..., None, :]


@lru_cache(maxsize=16)
def _rectangle_sizes(
    height: int, width: int, low: float, high: float
) -> tuple[tuple[int, int], ...]:
    area = height * width
    return tuple(
        (h, w)
        for h in range(1, height + 1)
        for w in range(1, width + 1)
        if low <= h * w / area <= high
    )


def make_occluded(
    x: torch.Tensor,
    frac_range: tuple[float, float] = (0.2, 0.4),
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Zero one rectangle per image, with coverage inside the requested interval."""
    x, single = _batch(x)
    low, high = frac_range
    if not 0 < low <= high <= 1:
        raise ValueError("Occlusion fractions must satisfy 0 < low <= high <= 1")
    n, _, h, w = x.shape
    sizes = _rectangle_sizes(h, w, low, high)
    if not sizes:
        raise ValueError("No rectangle on this canvas satisfies the requested coverage")
    u = _rand((3, n), x, gen)
    height, width = torch.tensor(sizes, device=x.device)[(u[0] * len(sizes)).long()].unbind(1)
    top = (u[1] * (h - height + 1)).long()
    left = (u[2] * (w - width + 1)).long()
    result = x.masked_fill(_rect_mask((h, w), top, left, height, width)[:, None], 0)
    return result[0] if single else result


def _glimpse(
    x: torch.Tensor,
    top: torch.Tensor,
    left: torch.Tensor,
    size: int,
    *,
    wrap: bool = False,
) -> torch.Tensor:
    offsets = torch.arange(size, device=x.device)
    rows = top[..., None, None] + offsets[:, None]
    cols = left[..., None, None] + offsets
    if wrap:
        rows, cols = rows % x.shape[-2], cols % x.shape[-1]
    batch = torch.arange(len(x), device=x.device)[:, None, None, None]
    return x.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 1, 4, 2, 3)


def make_saccadic_sequence(
    x: torch.Tensor,
    T: int = 4,
    crop_size: int = 32,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a series of distinct consecutive fixation locations.

    Zero-pad axes at or below the crop size so CIFAR-100 also has room to saccade.
    """
    x, single = _batch(x)
    if T < 1 or crop_size < 1:
        raise ValueError("T and crop_size must be positive")
    n, _, h, w = x.shape
    margin = max(1, crop_size // 4)
    pad_h = (crop_size - h + 1) // 2 + margin if h <= crop_size else 0
    pad_w = (crop_size - w + 1) // 2 + margin if w <= crop_size else 0
    canvas = F.pad(x, (pad_w, pad_w, pad_h, pad_h))
    cols = canvas.shape[-1] - crop_size + 1
    locations = (canvas.shape[-2] - crop_size + 1) * cols
    u = _rand((T, n), x, gen)
    first = (u[:1] * locations).long()
    advances = (u[1:] * (locations - 1)).long() + 1
    positions = torch.cat((first, advances), dim=0).cumsum(dim=0).T % locations
    result = _glimpse(canvas, positions // cols, positions % cols, crop_size)
    return result[0] if single else result


def make_dynamic_clutter_sequence(
    x: torch.Tensor,
    T: int = 4,
    out_size: int = 48,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Composite the same centered image over moving block texture and a moving occluder.

    Float inputs use a unit-intensity clutter range. Byte inputs use 0–255.
    """
    x, single = _batch(x)
    if T < 1 or out_size < 4:
        raise ValueError("T must be positive and out_size must be at least four")
    n, c, h, w = x.shape
    extent = max(2, 2 * out_size // 3)
    obj_h, obj_w = max(1, round(extent * h / max(h, w))), max(1, round(extent * w / max(h, w)))
    top, left = (out_size - obj_h) // 2, (out_size - obj_w) // 2
    canvas = F.pad(
        _resize(x, (obj_h, obj_w)), (left, out_size - obj_w - left, top, out_size - obj_h - top)
    )
    block = max(1, out_size // 8)
    tiles = (out_size + block - 1) // block
    max_value = 255.0 if x.dtype == torch.uint8 else 1.0
    texture = _rand((n, c, tiles, tiles), x, gen) * max_value
    texture = texture.repeat_interleave(block, -2).repeat_interleave(block, -1)
    texture = _restore(texture[..., :out_size, :out_size], x)

    phase = (_rand((3, n, 1), x, gen) * out_size).long()
    velocity = (_rand((2, n, 1), x, gen) * max(1, block // 2)).long() + 1
    time = torch.arange(T, device=x.device)
    clutter = _glimpse(
        texture, phase[0] + time * velocity[0], phase[1] - time * velocity[1], out_size, wrap=True
    )

    object_top = torch.full((n, 1), top, device=x.device, dtype=torch.long)
    object_left = torch.full_like(object_top, left)
    shape = (out_size, out_size)
    object_mask = _rect_mask(shape, object_top, object_left, obj_h, obj_w)
    bar_width = max(1, obj_w // 4)
    bar_left = left - bar_width + (phase[2] + time * bar_width) % (obj_w + bar_width)
    occluder = _rect_mask(shape, object_top, bar_left, obj_h, bar_width)
    visible = object_mask & ~occluder
    result = torch.where(visible[:, :, None], canvas[:, None], clutter)
    return result[0] if single else result


def make_scale_shift(
    x: torch.Tensor,
    scales: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5),
) -> dict[float, torch.Tensor]:
    """Return one input-sized canvas per requested scale, centered and zero-padded or cropped."""
    x, single = _batch(x)
    h, w = x.shape[-2:]
    shifts = {}
    for scale in scales:
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Scales must be finite and positive")
        height, width = max(1, round(h * scale)), max(1, round(w * scale))
        y = x if (height, width) == (h, w) else _resize(x, (height, width))
        top, left = max(0, (height - h) // 2), max(0, (width - w) // 2)
        y = y[..., top : top + h, left : left + w]
        pad_h, pad_w = h - y.shape[-2], w - y.shape[-1]
        if pad_h or pad_w:
            y = F.pad(y, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))
        shifts[scale] = y[0] if single else y
    return shifts


def make_photometric_shift(
    x: torch.Tensor,
    mode: str = "brightness",
    *,
    strength: float | None = None,
    white_level: float | None = None,
) -> torch.Tensor:
    """Apply gain, per-band contrast, or haze (fog) with a fixed strength.

    Defaults are a 1.3 brightness multiplier, a 0.65 contrast multiplier, and
    0.25 haze opacity. Haze blends towards 255 for uint8 and the larger of 1
    and the image peak for floating-point inputs. Supply `white_level` to fix
    the reference across an entire evaluation set.
    """
    x, single = _batch(x)
    values = _float(x)
    if strength is not None and (not math.isfinite(strength) or strength < 0):
        raise ValueError("Photometric strength must be finite and nonnegative")
    if mode == "brightness":
        result = values * (1.3 if strength is None else strength)
    elif mode == "contrast":
        mean = values.mean(dim=(-2, -1), keepdim=True)
        result = mean + (values - mean) * (0.65 if strength is None else strength)
    elif mode in ("haze", "fog"):
        opacity = 0.25 if strength is None else strength
        if opacity > 1:
            raise ValueError("Haze opacity must be in [0, 1]")
        if white_level is None:
            white = (
                255.0
                if x.dtype == torch.uint8
                else values.amax((1, 2, 3), keepdim=True).clamp_min(1)
            )
        else:
            if not math.isfinite(white_level) or white_level <= 0:
                raise ValueError("Haze white level must be finite and positive")
            white = white_level
        result = values * (1 - opacity) + white * opacity
    else:
        raise ValueError(f"Unknown photometric shift {mode!r}")
    result = _restore(result, x)
    return result[0] if single else result


def make_band_dropout(
    x: torch.Tensor,
    groups: Mapping[str, Sequence[int]],
    drop_groups: int | str | Sequence[str] = 1,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Zero named groups, or sample one or two distinct groups per image.

    For mean-value imputation, apply dropout after per-band standardization.
    """
    x, single = _batch(x)
    n, c = x.shape[:2]
    channels = [index for group in groups.values() for index in group]
    if (
        not groups
        or any(not group for group in groups.values())
        or len(set(channels)) != len(channels)
        or any(i < 0 or i >= c for i in channels)
    ):
        raise ValueError("Band groups must be nonempty, disjoint, and within the channel range")
    names = list(groups)
    if isinstance(drop_groups, int):
        if drop_groups not in (1, 2) or drop_groups > len(names):
            raise ValueError("Drop one or two distinct groups")
        selected = _rand((n, len(names)), x, gen).argsort(dim=1)[:, :drop_groups]
    else:
        requested = (drop_groups,) if isinstance(drop_groups, str) else tuple(drop_groups)
        if len(set(requested)) != len(requested) or len(requested) not in (1, 2):
            raise ValueError("Drop one or two distinct groups")
        if any(name not in groups for name in requested):
            raise ValueError(f"Unknown band group in {requested!r}")
        selected = torch.tensor([names.index(name) for name in requested], device=x.device)
        selected = selected.expand(n, -1)
    membership = torch.tensor(
        [[i in groups[name] for i in range(c)] for name in names], device=x.device
    )
    result = x.masked_fill(membership[selected].any(dim=1)[..., None, None], 0)
    return result[0] if single else result

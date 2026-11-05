"""The energy protocol (SPEC section 14). Secondary; supplement only.

For each arm, the final model of the median-accuracy seed (the lower median of test top-1
over the eight seeds, read from the run records) runs inference on its validation images,
normalized once on the GPU. Never the test set: the protocol only reads the `test` field
that scripts/evaluate_final.py already wrote, to pick the seed.

Per (arm, batch size, repeat): 30 s of idle power, then 10 s of warm-up, then a 60 s timed
loop that synchronizes after every batch; joules per image is the idle-corrected energy of
the timed loop over the images it processed, and the per-batch latencies give p50, p90 and
p99 (every image in a batch waits for the whole batch). Five repeats, the order of arms
drawn afresh for every repeat; batch sizes 64 then 1 within an arm. Every duration is a
field of `Protocol`, so tests can shrink them.
"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch import nn

from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline
from flyprior.energy.nvml import PowerSampler
from flyprior.models.registry import build_model
from flyprior.report.records import complete
from flyprior.report.tables import PRIMARY
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record
from flyprior.util.seed import SEEDS


@dataclass(frozen=True)
class Protocol:
    batch_sizes: tuple[int, ...] = (64, 1)
    idle_s: float = 30.0
    warmup_s: float = 10.0
    timed_s: float = 60.0
    repeats: int = 5
    hz: float = 10.0
    order_seed: int = 0


SPEC = Protocol()  # the values of SPEC section 14


@dataclass
class Subject:
    """One arm's final model and the inputs it runs on."""

    arm: str
    run_id: str
    seed: int
    model: nn.Module
    inputs: torch.Tensor
    bf16: bool


def median_seed(runs: dict, arm: str) -> int:
    """The seed with the lower-median test top-1; needs all eight seeds evaluated."""
    vals = complete(runs, arm, PRIMARY[arm[0]])
    if vals is None:
        raise RuntimeError(f"{arm}: not every seed has a test top-1 yet; energy runs last")
    top1 = dict(zip(SEEDS, vals))
    order = sorted(SEEDS, key=lambda s: (top1[s], s))
    return order[(len(order) - 1) // 2]


def load_subject(runs: dict, arm: str, device, checkpoints: Path | None = None) -> Subject:
    seed = median_seed(runs, arm)
    rec = runs[arm][seed]
    cfg = cfg_from_record(rec)
    model = build_model(cfg)
    ckpt = (checkpoints or RESULTS / "checkpoints") / rec["run_id"] / "final.pt"
    model.load_state_dict(checkpoint.load(ckpt, "cpu")["model"])
    model.to(device).eval()
    val = load(cfg.dataset, "val", device)
    inputs = Pipeline(cfg.dataset, device).normalize(val.x)
    bf16 = cfg.train.bf16 and torch.device(device).type == "cuda"
    return Subject(arm, rec["run_id"], seed, model, inputs, bf16)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def idle_watts(read: Callable[[], float], seconds: float, hz: float) -> float:
    with PowerSampler(read, hz) as s:
        time.sleep(seconds)
    return s.mean_watts()


@torch.no_grad()
def measure(subject: Subject, batch: int, read, idle_w: float, p: Protocol) -> dict:
    """Warm-up, then the timed loop; energy is idle-corrected with `idle_w`."""
    x, model = subject.inputs, subject.model
    device = x.device
    starts = range(0, x.shape[0] - batch + 1, batch)
    if not starts:
        raise ValueError(f"{subject.arm}: {x.shape[0]} inputs, fewer than one batch of {batch}")

    def batches():
        while True:
            for i in starts:
                yield x[i : i + batch]

    it = batches()

    def step():
        with torch.autocast(device.type, torch.bfloat16, enabled=subject.bf16):
            model(next(it))

    stop = time.perf_counter() + p.warmup_s
    while time.perf_counter() < stop:
        step()
    _sync(device)
    latency, images = [], 0
    with PowerSampler(read, p.hz) as s:
        t0 = time.perf_counter()
        while (start := time.perf_counter()) - t0 < p.timed_s:
            step()
            _sync(device)
            latency.append(time.perf_counter() - start)
            images += batch
        t1 = time.perf_counter()
    gross = s.joules(t0, t1)
    net = gross - idle_w * (t1 - t0)
    lat = np.percentile(np.asarray(latency) * 1e3, [50, 90, 99])
    return {
        "idle_w": idle_w,
        "mean_w": gross / (t1 - t0),
        "seconds": t1 - t0,
        "images": images,
        "joules": net,
        "joules_per_image": net / images,
        "latency_ms": dict(zip(("p50", "p90", "p99"), map(float, lat))),
        "samples": len(s.p),
    }


def _summary(repeats: list[dict]) -> dict:
    jpi = np.array([r["joules_per_image"] for r in repeats])
    return {
        "joules_per_image": {
            "mean": float(jpi.mean()),
            "sd": float(jpi.std(ddof=1)) if jpi.size > 1 else 0.0,
        },
        "latency_ms": {
            k: float(np.median([r["latency_ms"][k] for r in repeats]))
            for k in ("p50", "p90", "p99")
        },
        "repeats": repeats,
    }


def run(subjects: list[Subject], read, p: Protocol = SPEC) -> dict:
    """Every (arm, batch) `p.repeats` times, arms in a fresh random order per repeat."""
    rng = np.random.default_rng(p.order_seed)
    raw = {s.arm: {b: [] for b in p.batch_sizes} for s in subjects}
    orders = []
    for r in range(p.repeats):
        order = [subjects[i] for i in rng.permutation(len(subjects))]
        orders.append([s.arm for s in order])
        for position, s in enumerate(order):
            for b in p.batch_sizes:
                idle = idle_watts(read, p.idle_s, p.hz)
                m = measure(s, b, read, idle, p)
                raw[s.arm][b].append({"repeat": r, "position": position, **m})
                mj, p50 = m["joules_per_image"] * 1e3, m["latency_ms"]["p50"]
                logger.info(
                    f"repeat {r + 1}/{p.repeats} {s.arm} batch {b}: "
                    f"{mj:.3f} mJ/image, p50 {p50:.2f} ms"
                )
    return {
        "protocol": asdict(p),
        "arm_order": orders,
        "arms": {
            s.arm: {
                "run_id": s.run_id,
                "seed": s.seed,
                "bf16": s.bf16,
                "batches": {str(b): _summary(raw[s.arm][b]) for b in p.batch_sizes},
            }
            for s in subjects
        },
    }


def merge_into(path: Path, result: dict, session: dict) -> dict:
    """Add this session's arms to the energy summary at `path`, replacing earlier entries
    for the same arms. Each arm keeps the session (device, clocks, protocol, arm order) it
    was measured in."""
    out = json.loads(path.read_text()) if path.exists() else {"arms": {}}
    meta = {**session, "protocol": result["protocol"], "arm_order": result["arm_order"]}
    for arm, entry in result["arms"].items():
        out["arms"][arm] = {**entry, "session": meta}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out

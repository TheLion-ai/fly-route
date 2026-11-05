"""GPU power through NVML, sampled on a background thread, and fixed clocks via nvidia-smi.

Power comes from `nvmlDeviceGetPowerUsage` (the `nvidia-ml-py` package, imported as
`pynvml`), in milliwatts, sampled at a fixed rate. Energy over a window is the trapezoid
integral of the samples, with the power at the window's two ends interpolated, so a window
shorter than one sampling period still integrates correctly. Timestamps are
`time.perf_counter`, the same clock the protocol times its loop with.
"""

import subprocess
import threading
import time
from collections.abc import Callable

import numpy as np


def _text(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


class NvmlReader:
    """Board power of one GPU in watts. Call it to read; `info()` describes the device."""

    def __init__(self, index: int = 0):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.index = index
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)

    def __call__(self) -> float:
        return self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0

    def info(self) -> dict:
        n = self.nvml
        return {
            "gpu": _text(n.nvmlDeviceGetName(self.handle)),
            "gpu_index": self.index,
            "driver": _text(n.nvmlSystemGetDriverVersion()),
        }

    def default_graphics_clock(self) -> int | None:
        """The GPU's default applications graphics clock in MHz, if the driver reports it."""
        n = self.nvml
        try:
            return int(n.nvmlDeviceGetDefaultApplicationsClock(self.handle, n.NVML_CLOCK_GRAPHICS))
        except n.NVMLError:
            return None

    def close(self) -> None:
        self.nvml.nvmlShutdown()


class PowerSampler:
    """Context manager that reads `read()` (watts) every 1/`hz` seconds on a thread. One
    sample is taken on entry and one on exit, so every window has at least two."""

    def __init__(self, read: Callable[[], float], hz: float = 10.0):
        self.read, self.period = read, 1.0 / hz
        self.t: list[float] = []
        self.p: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        self.t.append(time.perf_counter())
        self.p.append(self.read())

    def _run(self) -> None:
        next_t = time.perf_counter() + self.period
        while not self._stop.wait(max(0.0, next_t - time.perf_counter())):
            self._sample()
            next_t += self.period

    def __enter__(self) -> "PowerSampler":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    def mean_watts(self) -> float:
        return float(np.mean(self.p))

    def joules(self, t0: float, t1: float) -> float:
        """Energy between t0 and t1: trapezoid over the samples inside, ends interpolated."""
        t, p = np.asarray(self.t), np.asarray(self.p)
        inside = (t > t0) & (t < t1)
        tt = np.concatenate([[t0], t[inside], [t1]])
        pp = np.concatenate([[np.interp(t0, t, p)], p[inside], [np.interp(t1, t, p)]])
        return float(np.sum((pp[1:] + pp[:-1]) / 2 * np.diff(tt)))


def lock_clocks(index: int, mhz: int | None) -> dict:
    """Try to fix the graphics clock with `nvidia-smi -lgc`; usually needs root. Returns
    what was asked and whether it worked, for the record."""
    out = {"requested_mhz": mhz, "locked": False, "message": ""}
    if mhz is None:
        out["message"] = "no clock to lock to (driver reports no default applications clock)"
        return out
    cmd = ["nvidia-smi", "-i", str(index), "-lgc", f"{mhz},{mhz}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        out["message"] = f"{' '.join(cmd)}: {e}"
        return out
    out["locked"] = r.returncode == 0
    out["message"] = (r.stdout + r.stderr).strip()
    return out


def reset_clocks(index: int) -> None:
    subprocess.run(["nvidia-smi", "-i", str(index), "-rgc"], capture_output=True, timeout=30)

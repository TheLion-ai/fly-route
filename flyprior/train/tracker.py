"""v3 run telemetry and persistence (SPEC_v3.md section 6).

Two layers per run:

1. Live telemetry through Hugging Face `trackio`: project `flyprior-v3`, run name
   `<grid>_<arm>_s<seed>`, a local SQLite database under `results/v3/trackio/`, optional sync
   to a Space. Disabled with `enabled=False` or `TRACKIO_MODE=disabled`.
2. A self-contained run directory `results/v3/<grid>/<arm>/seed_<seed>/` holding
   `manifest.json`, `history.parquet`, `predictions.npz`, `units.parquet`, `xai_probes.npz`,
   `best.pt` and `last.pt`. Every file is written to a temporary name and renamed into place.

Figures and statistics read only layer 2, through the loaders at the bottom of this module.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, ROOT
from flyprior.util.record import now

V3_ROOT = RESULTS / "v3"
TRACKIO_DIR = V3_ROOT / "trackio"
PROJECT = "flyprior-v3"
PREREG_LOCK = ROOT / "hypotheses_v3.lock"
PHASES = ("pilot", "confirm")
REGIMES = ("A1", "A2", "B1", "B2", "C1", "C2")
# history.parquet: one row per epoch; mech/ and grad/ columns are filled every 5 epochs.
METRIC_PREFIXES = ("train/", "val/", "sys/", "mech/", "grad/")
UNIT_COLUMNS = (
    "stage", "group", "role", "sign", "flow_layer", "eff_ch_w", "eff_ch_ig",
    "erf_t1", "erf_t2", "erf_t3", "erf_t4",
    "DSI", "OSI", "pref_angle", "FRI", "c50", "size_pref", "r_init_trained",
)  # fmt: skip
PREDICTION_FIELDS = ("y_true", "y_pred", "top1_logit", "margin")


def run_dir(grid: str, arm: str, seed: int, base_dir: Path = V3_ROOT) -> Path:
    return Path(base_dir) / grid / arm / f"seed_{seed}"


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def prereg_lock_path(principle: str | None = None, root: Path = ROOT) -> Path:
    """Return family-specific pre-registration lock if present, else the global lock."""
    if principle is not None:
        fam_lock = Path(root) / f"hypotheses_v3_{principle}.lock"
        if fam_lock.exists():
            return fam_lock
    return Path(root) / "hypotheses_v3.lock"


def prereg_hash(lock: Path | None = None, *, principle: str | None = None) -> str | None:
    """sha256 of the v3 pre-registration lock, or None before the lock exists (pilot phase)."""
    target = Path(lock) if lock is not None else prereg_lock_path(principle)
    return hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _atomic(path: Path, write) -> None:
    """Call `write(tmp_path)`, then rename the result onto `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _write_json(path: Path, data: dict) -> None:
    _atomic(path, lambda t: t.write_text(json.dumps(data, indent=1, default=float) + "\n"))


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    def write(tmp: Path) -> None:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)

    _atomic(path, write)


def _check_xai(key: str, a: np.ndarray) -> None:
    expect = None
    if key.startswith("rose") and (a.ndim != 4 or a.shape[1:] != (24, 2, 2)):
        expect = "[units, 24, 2, 2]"
    elif key.startswith("erf") and a.shape[-2:] != (33, 33):
        expect = "[..., 33, 33]"
    elif key == "R_traces" and (a.ndim != 4 or a.shape[0] != 64):
        expect = "[64, T, stage, kind]"
    elif key == "synergy_5x5" and a.shape != (5, 5):
        expect = "[5, 5]"
    if expect:
        raise ValueError(f"xai_probes `{key}`: shape {a.shape}, expected {expect}")


class V3RunTracker:
    """Telemetry and on-disk record of one (grid, arm, seed) run.

    Re-creating the tracker for an existing run directory resumes it: the manifest and the
    history are read back, and a re-logged epoch replaces its earlier row.
    """

    def __init__(
        self,
        grid: str,
        arm: str,
        seed: int,
        *,
        phase: str,
        principle: str,
        regime: str,
        config: dict | None = None,
        base_dir: Path = V3_ROOT,
        trackio_dir: Path = TRACKIO_DIR,
        space_id: str | None = None,
        enabled: bool = True,
        prereg_lock: Path | None = None,
    ):
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
        if regime not in REGIMES or regime[0] != principle:
            raise ValueError(f"regime {regime!r} does not belong to principle {principle!r}")
        self.grid, self.arm, self.seed = grid, arm, seed
        self.name = f"{grid}_{arm}_s{seed}"
        self.dir = run_dir(grid, arm, seed, base_dir)
        self.tags = {
            "phase": phase, "principle": principle, "regime": regime, "arm": arm, "seed": seed
        }  # fmt: skip
        self.config = dict(config or {})
        self.trackio_dir = Path(trackio_dir)
        self.space_id = space_id
        self.enabled = enabled and os.environ.get("TRACKIO_MODE", "").lower() != "disabled"
        self._run = None

        path = self.dir / "manifest.json"
        self.manifest = load_manifest(self.dir) if path.exists() else {}
        self.manifest.update(
            name=self.name, grid=grid, **self.tags, config=self.config,
            git_sha=git_sha(), prereg_hash=prereg_hash(prereg_lock, principle=principle),
        )  # fmt: skip
        self.manifest.setdefault("summary", {})
        self.manifest.setdefault("timestamps", {"started": now()})
        hist = self.dir / "history.parquet"
        self._history = load_history(self.dir).to_dict("records") if hist.exists() else []

    # Layer 1: trackio

    def _trackio(self):
        os.environ.setdefault("TRACKIO_DIR", str(self.trackio_dir))
        import trackio

        if Path(trackio.utils.TRACKIO_DIR).resolve() != self.trackio_dir.resolve():
            logger.warning(
                f"trackio writes to {trackio.utils.TRACKIO_DIR}, not {self.trackio_dir}: "
                "trackio was imported earlier or TRACKIO_DIR is set"
            )
        return trackio

    def start(self) -> "V3RunTracker":
        """Write the manifest and open the trackio run (resumed if the name exists)."""
        self._write_manifest()
        if self.enabled:
            self._run = self._trackio().init(
                project=PROJECT,
                name=self.name,
                group=self.arm,
                space_id=self.space_id,
                config={**self.config, **self.tags, "grid": self.grid},
                resume="allow",
            )
        return self

    def log_epoch(self, epoch: int, metrics: dict) -> None:
        """Record one epoch: a row of history.parquet and a trackio step."""
        bad = [k for k in metrics if not k.startswith(METRIC_PREFIXES)]
        if bad:
            raise KeyError(f"metric names must start with one of {METRIC_PREFIXES}: {bad}")
        row = {"epoch": int(epoch), **{k: float(_np(v)) for k, v in metrics.items()}}
        self._history = [r for r in self._history if r["epoch"] != row["epoch"]] + [row]
        self._history.sort(key=lambda r: r["epoch"])
        frame = pd.DataFrame(self._history)
        _atomic(self.dir / "history.parquet", lambda t: frame.to_parquet(t, index=False))
        if self._run is not None:
            self._run.log({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])

    def finish(
        self,
        summary: dict | None = None,
        *,
        params: int | None = None,
        flops: int | None = None,
        peak_vram_mb: float | None = None,
    ) -> None:
        """Write the final manifest and close the trackio run."""
        self.manifest["summary"].update(summary or {})
        for key, value in (("params", params), ("flops", flops), ("peak_vram_mb", peak_vram_mb)):
            if value is not None:
                self.manifest[key] = value
        self.manifest["timestamps"]["finished"] = now()
        self._write_manifest()
        if self._run is not None:
            self._run.finish()
            self._run = None

    def _write_manifest(self) -> None:
        _write_json(self.dir / "manifest.json", self.manifest)

    # Layer 2: run-directory artifacts

    def save_predictions(self, y_true, y_pred, top1_logit, margin, split_name: str = "test"):
        """Per-example predictions of one evaluation condition (`test`, an OOD set, a scale,
        a band dropout); conditions accumulate in predictions.npz as `<split_name>/<field>`."""
        arrays = dict(zip(PREDICTION_FIELDS, map(_np, (y_true, y_pred, top1_logit, margin))))
        if len({len(a) for a in arrays.values()}) != 1:
            raise ValueError(f"{split_name}: arrays differ in length")
        arrays["top1_logit"] = arrays["top1_logit"].astype(np.float16)
        arrays["margin"] = arrays["margin"].astype(np.float16)
        path = self.dir / "predictions.npz"
        stored = _flat(load_predictions(self.dir)) if path.exists() else {}
        stored.update({f"{split_name}/{k}": a for k, a in arrays.items()})
        _write_npz(path, stored)

    def save_units(self, units) -> None:
        """One row per channel or unit; every column of UNIT_COLUMNS is required (NaN where
        a probe does not apply), extra columns are kept after them."""
        frame = units if isinstance(units, pd.DataFrame) else pd.DataFrame(list(units))
        missing = [c for c in UNIT_COLUMNS if c not in frame.columns]
        if missing:
            raise KeyError(f"units: missing columns {missing}")
        extra = [c for c in frame.columns if c not in UNIT_COLUMNS]
        frame = frame[list(UNIT_COLUMNS) + extra]
        _atomic(self.dir / "units.parquet", lambda t: frame.to_parquet(t, index=False))

    def save_xai_probes(self, **arrays) -> None:
        """Probe arrays (`W_signed`, `W_ig`, `max_flow`, `rose*`, `erf_*`, `R_traces`,
        `synergy_5x5`, ...); merged into xai_probes.npz, float64 stored as float32."""
        new = {}
        for key, value in arrays.items():
            a = _np(value)
            _check_xai(key, a)
            new[key] = a.astype(np.float32) if a.dtype == np.float64 else a
        path = self.dir / "xai_probes.npz"
        stored = load_xai_probes(self.dir) if path.exists() else {}
        _write_npz(path, {**stored, **new})

    def save_best_checkpoint(self, state_dict: dict, **extra) -> None:
        checkpoint.save(self.dir / "best.pt", model=state_dict, **extra)

    def save_last_checkpoint(self, state_dict: dict, **extra) -> None:
        checkpoint.save(self.dir / "last.pt", model=state_dict, **extra)

    def load_checkpoint(self, which: str = "best", map_location="cpu") -> dict | None:
        return load_checkpoint(self.dir, which, map_location)


def _flat(nested: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {f"{s}/{k}": a for s, fields in nested.items() for k, a in fields.items()}


# Loaders for analysis and figures


def load_manifest(run: Path) -> dict:
    return json.loads((Path(run) / "manifest.json").read_text())


def load_history(run: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(run) / "history.parquet")


def load_units(run: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(run) / "units.parquet")


def load_predictions(run: Path) -> dict[str, dict[str, np.ndarray]]:
    """{split_name: {y_true, y_pred, top1_logit, margin}}."""
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(Path(run) / "predictions.npz") as z:
        for key in z.files:
            split, field = key.rsplit("/", 1)
            out.setdefault(split, {})[field] = z[key]
    return out


def load_xai_probes(run: Path) -> dict[str, np.ndarray]:
    with np.load(Path(run) / "xai_probes.npz") as z:
        return {k: z[k] for k in z.files}


def load_checkpoint(run: Path, which: str = "best", map_location="cpu") -> dict | None:
    if which not in ("best", "last"):
        raise ValueError(f"which must be 'best' or 'last', got {which!r}")
    return checkpoint.load(Path(run) / f"{which}.pt", map_location)


def find_runs(
    grid: str | None = None, arm: str | None = None, base_dir: Path = V3_ROOT
) -> list[Path]:
    """Run directories that have a manifest, sorted by grid, arm and seed."""
    pattern = f"{grid or '*'}/{arm or '*'}/seed_*/manifest.json"
    runs = [p.parent for p in Path(base_dir).glob(pattern)]
    return sorted(runs, key=lambda p: (p.parent.parent.name, p.parent.name, int(p.name[5:])))


def collect(
    table: str, grid: str | None = None, arm: str | None = None, base_dir: Path = V3_ROOT
) -> pd.DataFrame:
    """`history` or `units` of every matching run in one frame, with grid, arm and seed."""
    loader = {"history": load_history, "units": load_units}[table]
    frames = []
    for run in find_runs(grid, arm, base_dir):
        if (run / f"{table}.parquet").exists():
            frame = loader(run)
            frame.insert(0, "seed", int(run.name[5:]))
            frame.insert(0, "arm", run.parent.name)
            frame.insert(0, "grid", run.parent.parent.name)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

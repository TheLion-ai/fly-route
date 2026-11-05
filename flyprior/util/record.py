"""Run records: one JSON per run, written atomically after every epoch (SPEC appendix B)."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunRecord(dict):
    def __init__(self, path: Path, data: dict | None = None):
        super().__init__(data or {})
        self.path = Path(path)

    @classmethod
    def load(cls, path: Path) -> "RunRecord":
        return cls(path, json.loads(Path(path).read_text()))

    @classmethod
    def load_or_new(cls, path: Path, **fields) -> "RunRecord":
        if Path(path).exists():
            return cls.load(path)
        rec = cls(
            path,
            {
                "test": None,
                "segmentation": {"pet_miou": None},
                "connectome": None,
                "energy": None,
                "timestamps": {"started": now()},
            },
        )
        rec.update(fields)
        return rec

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self, indent=1, default=float) + "\n")
        os.replace(tmp, self.path)

    def set_once(self, key: str, value, sub: str | None = None) -> None:
        """Write a write-once field (`test`, `segmentation.pet_miou`) and save."""
        holder = self[sub] if sub else self
        if holder.get(key) is not None:
            where = f"{sub}.{key}" if sub else key
            raise RuntimeError(f"{self.path.name}: `{where}` is write-once and already set")
        holder[key] = value
        self.save()

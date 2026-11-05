"""A simple job queue: one job per GPU at a time, each job a list of commands run in order.

Used by run_grid.py, sweep_lr.py and smoke.py. Jobs that fail are reported, not retried; the
entrypoints resume from checkpoints, so re-running the same script continues where it stopped.
"""

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from flyprior.util.config import ROOT
from flyprior.util.record import now


@dataclass
class Job:
    name: str
    commands: list[list[str]]
    status: str = "pending"
    returncode: int | None = None
    log: str = ""
    started: str | None = None
    finished: str | None = None
    extra: dict = field(default_factory=dict)


def python(script: str, *args: str) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / script), *args]


def _launch(job: Job, gpu: str, log_dir: Path) -> subprocess.Popen:
    log_dir.mkdir(parents=True, exist_ok=True)
    job.log = str(log_dir / f"{job.name}.log")
    script = " && ".join(subprocess.list2cmdline(c) for c in job.commands)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    job.status, job.started = "running", now()
    logger.info(f"[gpu {gpu}] start {job.name}")
    return subprocess.Popen(
        script, shell=True, cwd=ROOT, env=env, stdout=open(job.log, "a"), stderr=subprocess.STDOUT
    )


def run(
    jobs: list[Job],
    gpus: list[str],
    log_dir: Path,
    status_file: Path | None = None,
    poll_s: float = 5.0,
) -> list[Job]:
    pending = [j for j in jobs if j.status == "pending"]
    running: dict[str, tuple[Job, subprocess.Popen]] = {}

    def write_status():
        if status_file is not None:
            status_file.parent.mkdir(parents=True, exist_ok=True)
            status_file.write_text(json.dumps([j.__dict__ for j in jobs], indent=1) + "\n")

    write_status()
    while pending or running:
        for gpu in gpus:
            if gpu not in running and pending:
                job = pending.pop(0)
                running[gpu] = (job, _launch(job, gpu, log_dir))
                write_status()
        for gpu, (job, proc) in list(running.items()):
            if proc.poll() is not None:
                job.returncode, job.finished = proc.returncode, now()
                job.status = "done" if proc.returncode == 0 else "failed"
                logger.info(f"[gpu {gpu}] {job.status} {job.name} (exit {proc.returncode})")
                del running[gpu]
                write_status()
        time.sleep(poll_s)
    return jobs

"""Collect the project's state into site/data.js for the progress site (site/index.html).

Usage: python scripts/make_site.py

Reads only what is in the repo and under results/: hypotheses and their lock, the
cross-check, the budget table (re-measured), the matched realizations, harness settings,
LR sweeps, smoke runs, the freeze lock, run records, verdicts, docs/decisions.md and the
git log. Run records live on the GPU machine; copy results/ back before running this to
show them. Commit authors are left out.
"""

import json
import math
import re
import subprocess
from datetime import UTC, date, datetime

import numpy as np
import yaml
from check_match import check
from dev_c_table import label as c_label
from dev_c_table import metrics as c_metrics
from loguru import logger

from flyprior.connectome.analysis import analyze
from flyprior.connectome.fly_reference import FLY
from flyprior.models.backbone import stage_widths
from flyprior.models.registry import build_model
from flyprior.report.records import load_runs
from flyprior.report.tables import principle_table, verdicts
from flyprior.stats.power import mdd
from flyprior.util.config import ARMS, CONFIG_DIR, FLY_ARM, RESULTS, ROOT, compose, to_run_cfg
from flyprior.util.freeze import read_lock
from flyprior.util.prereg import PreregError, verify
from flyprior.util.seed import SEEDS

OUT = ROOT / "site" / "data.js"
DEADLINE = "2026-11-20"


def clean(x):
    """JSON-safe: NaN and inf become null, numpy scalars become Python numbers."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def prereg() -> dict:
    lock = json.loads((ROOT / "hypotheses.lock").read_text())
    try:
        verify(ROOT / "hypotheses.yaml", ROOT / "hypotheses.lock")
        ok = True
    except PreregError:
        ok = False
    return {"verified": ok, "entries": len(lock), **lock[-1]}


def crosscheck() -> dict | None:
    for name in ("PASS", "FAIL"):
        rec = read_json(RESULTS / "crosscheck" / name)
        if rec is not None:
            break
    else:
        return None
    rows = (RESULTS / "crosscheck" / "layers.csv").read_text().splitlines()[1:]
    layers = [[r.split(",")[0], float(r.split(",")[1]), float(r.split(",")[2])] for r in rows]
    keep = (
        "passed",
        "spearman",
        "pearson",
        "shares",
        "target_shares",
        "sign_fractions",
        "theta",
        "n_steps",
        "margin",
        "n_neurons",
        "n_edges",
        "n_seed_neurons",
        "n_types_compared",
        "thresholds",
        "sensitivity",
        "utc",
    )
    return {**{k: rec.get(k) for k in keep}, "layers": layers}


def architecture() -> dict:
    """Per-arm model settings and the realization of every seed (structure only)."""
    out = {}
    for p, arms in ARMS.items():
        for arm in arms:
            seeds = []
            for seed in SEEDS:
                cfg = to_run_cfg(compose(arm, seed))
                real = build_model(cfg, seed).realization
                seeds.append(real)
                if seed == 0:
                    model, dataset = dict(cfg.model), cfg.dataset
            if model["type"] == "plain":
                model["widths"] = stage_widths(
                    model["base_width"], model.get("width_ratio", 2.0), model.get("n_stages", 3)
                )
            out[arm] = {"principle": p, "dataset": dataset, "model": model, "realization": seeds}
    return out


def init_shares() -> dict:
    """Block-level FF/lateral/FB share of A-fly and A-free at initialization, every seed."""
    out = {}
    for arm in ("A-fly", "A-free"):
        rows = []
        for seed in SEEDS:
            cfg = to_run_cfg(compose(arm, seed))
            c = analyze(build_model(cfg, seed), cfg)
            rows.append({"share": c["share"], "inhibitory_fraction": c["inhibitory_fraction"]})
        out[arm] = rows
    return out


def freeze() -> dict | None:
    lock = read_lock()
    return lock and {"utc": lock["utc"], "git_sha": lock["git_sha"]}


def run_entry(path) -> dict:
    rec = json.loads(path.read_text())
    tr = rec.get("train") or {}
    seg = rec.get("segmentation") or {}
    robust = read_json(RESULTS / "dev_robustness" / f"{rec.get('run_id')}.json") or {}
    return {
        "dataset": rec.get("dataset"),
        "overrides": [o for o in rec.get("overrides") or [] if o.startswith("++")],
        "epochs_done": len(tr.get("val_top1") or []),
        "robust": {k: v for k, v in robust.items() if isinstance(v, float)},
        "run_id": rec.get("run_id"),
        "arm": rec.get("arm"),
        "seed": rec.get("seed"),
        "kind": rec.get("kind"),
        "frozen": rec.get("frozen"),
        "post_freeze": rec.get("post_freeze"),
        "epochs": tr.get("epochs"),
        "val_top1": tr.get("val_top1") or [],
        "nan_events": tr.get("nan_events"),
        "wall_s": tr.get("wall_s"),
        "device": tr.get("device"),
        "started": (rec.get("timestamps") or {}).get("started"),
        "finished": (rec.get("timestamps") or {}).get("finished"),
        "test": bool(rec.get("test")),
        "connectome": bool(rec.get("connectome")),
        "segmentation": bool(seg.get("finished")),
        "budget": {k: (rec.get("budget") or {}).get(k) for k in ("params", "flops")},
    }


def runs() -> dict:
    out = {}
    for kind in ("runs", "dev", "sweeps", "smoke"):
        d = RESULTS / kind
        out[kind] = [run_entry(p) for p in sorted(d.glob("*.json"))] if d.exists() else []
    for kind in ("dev", "sweeps", "smoke"):  # curves only for grid runs
        for r in out[kind]:
            r["val_top1"] = r["val_top1"][-1:]
    return out


def dev_c() -> list[dict]:
    """Validation-split measurements of the C follow-up (scripts/dev_c.py), one row per run."""
    out = []
    for p in sorted((RESULTS / "dev_c").glob("*.json")):
        r = json.loads(p.read_text())
        m = c_metrics(r)
        out.append(
            {
                "label": c_label(r),
                "seed": r["seed"],
                "epochs": r["epochs"],
                "budget": r["budget"],
                **{k: m[k] for k in ("clean", "one", "worst1", "two", "bc")},
            }
        )
    return out


def grid_status() -> dict:
    out = {}
    for p in ARMS:
        jobs = read_json(RESULTS / "summary" / f"grid_{p}.json") or []
        out[p] = {j["name"]: j["status"] for j in jobs}
    return out


def decisions() -> list[dict]:
    entries, day = [], None
    for block in re.split(
        r"^(?=#{2,3} )", (ROOT / "docs" / "decisions.md").read_text(), flags=re.M
    ):
        head, _, body = block.partition("\n")
        if head.startswith("## "):
            day = head[3:].strip()
        elif head.startswith("### "):
            entries.append({"date": day, "title": head[4:].strip(), "body": body.strip()})
    return entries


def commits(n: int = 40) -> list[dict]:
    log = git("log", f"-n{n}", "--format=%h%x09%ad%x09%s", "--date=format:%Y-%m-%d %H:%M")
    return [dict(zip(("sha", "date", "subject"), line.split("\t"))) for line in log.splitlines()]


def milestones(state: dict) -> list[dict]:
    """The SPEC section 19 milestones, each with a status read from the repo."""
    finished = {r["run_id"] for r in state["runs"]["runs"] if r["finished"]}
    by_id = {r["run_id"]: r for r in state["runs"]["runs"]}

    def count(p, field=None):
        ids = [f"{a}-s{s}" for a in ARMS[p] for s in SEEDS]
        return sum(i in finished and (field is None or by_id[i][field]) for i in ids), len(ids)

    budget_ok = {p: all(r["ok"] for r in state["budget"][p]) for p in ARMS}
    lr = state["harness"]["lr"]
    smoke = state["smoke"] or {}
    smoke_arms = {v["arm"] for v in smoke.values() if v.get("status") == "done"}
    gate_runs = [k for k, v in smoke.items() if any("fb_inhibitory" in o for o in v["overrides"])]
    all_arms = [a for arms in ARMS.values() for a in arms]

    def frac(done, total, unit):
        return {"done": done, "total": total, "unit": unit}

    rows = [
        (
            "2026-11-02",
            "Repo, environment, pre-registration",
            "hypotheses.lock verifies",
            state["prereg"]["verified"],
            None,
            f"locked {state['prereg']['utc'][:16].replace('T', ' ')} UTC",
        ),
        (
            "2026-11-02",
            "EuroSAT band groups from the data",
            "group_eurosat_bands.py has run",
            not state["eurosat"].get("provisional", False),
            None,
            "provisional groups until the script runs on the downloaded data",
        ),
        (
            "2026-11-03",
            "Metric pipeline reproduces the fly",
            "results/crosscheck/PASS",
            bool(state["crosscheck"] and state["crosscheck"]["passed"]),
            None,
            state["crosscheck"] and f"Spearman {state['crosscheck']['spearman']:.4f}",
        ),
        (
            "2026-11-04",
            "A arms matched on CIFAR-100",
            "check_match.py --principle A passes",
            budget_ok["A"],
            None,
            "32 arm-seed budgets within tolerance",
        ),
        (
            "2026-11-05",
            "B and C arms matched",
            "check_match.py passes for B and C",
            budget_ok["B"] and budget_ok["C"],
            None,
            "56 arm-seed budgets within tolerance",
        ),
        (
            "2026-11-07",
            "Learning-rate sweeps",
            "harness.lr.yaml has all three datasets",
            len(lr) == 3,
            frac(len(lr), 3, "datasets"),
            ", ".join(f"{k} {v}" for k, v in lr.items()),
        ),
        (
            "2026-11-07",
            "Smoke runs of every arm",
            "results/summary/smoke.json",
            set(all_arms) <= smoke_arms,
            frac(len(smoke_arms & set(all_arms)), 11, "arms"),
            None,
        ),
        (
            "2026-11-07",
            "Gate-share sweep (A-fly)",
            "0.50, 0.69, 0.85 at 20 epochs",
            len(gate_runs) >= 3,
            frac(len(gate_runs), 3, "shares"),
            None,
        ),
        (
            "2026-11-08",
            "Design freeze (optional)",
            "configs/frozen.lock and tag design-freeze",
            state["freeze"] is not None,
            None,
            "opt-in; runs carry frozen: false until then",
        ),
        ("2026-11-08", "Grid A trained", "32 runs finished", *_grid(count("A"))),
        ("2026-11-10", "Grid C trained", "32 runs finished", *_grid(count("C"))),
        (
            "2026-11-10",
            "Grid B trained",
            "24 runs and Pet fine-tunes",
            *_grid(count("B", "segmentation")),
        ),
        (
            "2026-11-11",
            "A results: test, CIFAR-100-C, A3",
            "A records have test and connectome",
            *_grid(_both(count("A", "test"), count("A", "connectome"))),
        ),
        (
            "2026-11-12",
            "C results: band dropout, C2, C3",
            "C records have test and connectome",
            *_grid(_both(count("C", "test"), count("C", "connectome"))),
        ),
        (
            "2026-11-13",
            "B results: segmentation, ERF, B2",
            "B records have test and connectome",
            *_grid(_both(count("B", "test"), count("B", "connectome"))),
        ),
        (
            "2026-11-14",
            "Long-or-short gate",
            "make_tables.py --gate, decision logged",
            (RESULTS / "summary" / "verdicts.json").exists(),
            None,
            None,
        ),
        (
            "2026-11-18",
            "Figures, supplement, archive",
            "make_figures.py, archive.py",
            (RESULTS / "figures").exists() and any((RESULTS / "figures").iterdir()),
            None,
            None,
        ),
        ("2026-11-19", "Submit", "deadline 20 Nov", False, None, None),
    ]
    today = date.today().isoformat()
    out = []
    for due, title, check_, done, progress, detail in rows:
        started = bool(progress and progress["done"])
        status = "done" if done else "active" if started else "late" if due < today else "todo"
        out.append(
            {
                "due": due,
                "title": title,
                "check": check_,
                "status": status,
                "progress": progress,
                "detail": detail,
            }
        )
    return out


def _grid(c):
    done, total = c
    return done == total, {"done": done, "total": total, "unit": "runs"}, None


def _both(a, b):
    return min(a[0], b[0]), a[1]


def main() -> None:
    hyp = yaml.safe_load((ROOT / "hypotheses.yaml").read_text())
    harness = yaml.safe_load((CONFIG_DIR / "harness.yaml").read_text())
    lr = yaml.safe_load((CONFIG_DIR / "harness.lr.yaml").read_text())["train"]["lr"] or {}
    logger.info("measuring budgets")
    budget = {p: check(p) for p in ARMS}
    logger.info("building realizations and initial shares")
    loaded = load_runs()
    any_runs = any(loaded[a] for a in loaded)
    state = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": {
            "sha": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        },
        "deadline": DEADLINE,
        "today": date.today().isoformat(),
        "fly": FLY,
        "arms": ARMS,
        "fly_arm": FLY_ARM,
        "seeds": SEEDS,
        "prereg": prereg(),
        "hypotheses": hyp,
        "mdd_assumed": mdd(hyp["mdd"]["sd_assumed"], hyp["mdd"]["n"]),
        "crosscheck": crosscheck(),
        "budget": budget,
        "architecture": architecture(),
        "init_shares": init_shares(),
        "harness": {"train": {**harness["train"], "lr": lr}, "seg": harness["seg"], "lr": lr},
        "eurosat": yaml.safe_load((CONFIG_DIR / "eurosat_groups.yaml").read_text())["eurosat"],
        "connectome_cfg": yaml.safe_load((CONFIG_DIR / "connectome.yaml").read_text()),
        "lr_sweeps": {
            p.stem.removeprefix("lr_sweep_"): read_json(p)
            for p in sorted((RESULTS / "summary").glob("lr_sweep_*.json"))
        },
        "smoke": read_json(RESULTS / "summary" / "smoke.json"),
        "freeze": freeze(),
        "runs": runs(),
        "dev_c": dev_c(),
        "grid": grid_status(),
        "verdicts": verdicts(hyp, loaded),
        "tables": {p: principle_table(p, loaded) for p in ARMS} if any_runs else None,
        "decisions": decisions(),
        "commits": commits(),
    }
    state["milestones"] = milestones(state)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.SITE = " + json.dumps(clean(state), allow_nan=False) + ";\n")
    logger.info(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()

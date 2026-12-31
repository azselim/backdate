"""An experiment: several models, several independent runs of each, on a simulated date.

The date is a parameter. One experiment file can be run on any number of dates; each date gets its
own results directory.
"""

from __future__ import annotations

import json
import re
import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from . import agent, prompts
from .clock import AsOf
from .http import Http
from .models import Model, resolve
from .tools import Session, build_toolset

MANDATE_KEYS = {"capital", "horizon_months", "objective", "universe", "theme", "min_positions", "max_positions",
                "max_position_pct", "max_cash_pct", "allow_short", "instructions"}
FINAL = {"submitted", "refused", "budget_exhausted", "no_submission"}


@dataclass
class Experiment:
    name: str
    as_of: AsOf
    models: list[Model]
    runs: int = 5
    mandate: dict = field(default_factory=dict)
    budget: agent.Budget = field(default_factory=agent.Budget)
    exclude_tools: list[str] = field(default_factory=list)
    concurrency: int = 4
    benchmarks: list[str] = field(default_factory=lambda: ["SPY", "QQQ"])
    horizons_days: list[int] = field(default_factory=lambda: [30, 91, 182, 365])
    judge: str = "claude-opus-5-6"
    root: Path = Path("results")

    @classmethod
    def load(cls, path: Path, root: Path = Path("results"), as_of: str | None = None) -> Experiment:
        """`as_of` overrides the date in the file."""
        raw = yaml.safe_load(path.read_text())
        known = set(cls.__dataclass_fields__) - {"root"}
        if unknown := set(raw) - known:
            raise ValueError(f"{path}: unknown settings {sorted(unknown)}. Known: {sorted(known)}")
        if unknown := set(raw.get("mandate") or {}) - MANDATE_KEYS:
            raise ValueError(f"{path}: unknown mandate settings {sorted(unknown)}. Known: {sorted(MANDATE_KEYS)}")
        if not raw.get("models"):
            raise ValueError(f"{path}: 'models' is required")
        raw["as_of"] = as_of or raw.get("as_of")
        if not raw["as_of"]:
            raise ValueError(f"no date given: pass --as-of or set as_of in {path}")
        raw.setdefault("name", path.stem)
        raw["as_of"] = AsOf.parse(raw["as_of"])
        raw["models"] = [resolve(m) for m in raw["models"]]
        raw["mandate"] = raw.get("mandate") or {}
        raw["budget"] = agent.Budget(**(raw.get("budget") or {}))
        return cls(**raw, root=root)

    @property
    def dir(self) -> Path:
        local = self.as_of.local
        whole_day = AsOf.parse(self.as_of.date.isoformat()).instant == self.as_of.instant
        return self.root / slug(self.name) / (f"{local:%Y-%m-%d}" if whole_day else f"{local:%Y-%m-%dT%H%M}")

    def problems(self) -> list[str]:
        out = []
        if self.as_of.instant > AsOf.now().instant:
            out.append(f"as_of {self.as_of.date} is in the future")
        for m in self.models:
            ok, why = m.eligibility(self.as_of)
            if not ok:
                out.append(f"{m.name} can't be simulated on {self.as_of.date}: {why}")
        return out

    def fingerprint(self) -> dict:
        """Settings that must match for runs to be comparable."""
        return {"as_of": self.as_of.instant.isoformat(), "mandate": self.mandate, "budget": asdict(self.budget),
                "exclude_tools": self.exclude_tools}

    def workdirs(self) -> list[tuple[Model, int, Path]]:
        return [(m, i, self.dir / slug(m.name) / f"run-{i}") for i in range(1, self.runs + 1) for m in self.models]


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-")


def execute(exp: Experiment, retry_failed: bool = False, say=print) -> None:
    if problems := exp.problems():
        raise ValueError("\n".join(problems))
    marker = exp.dir / "experiment.json"
    if marker.exists() and json.loads(marker.read_text()) != json.loads(json.dumps(exp.fingerprint())):
        raise ValueError(f"{exp.dir} holds runs made with different settings. Give this experiment a new name.")
    exp.dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(exp.fingerprint(), indent=2))

    todo = []
    for model, i, workdir in exp.workdirs():
        result = workdir / "result.json"
        if result.exists():
            status = json.loads(result.read_text())["outcome"]["status"]
            if status == "submitted" or (status in FINAL and not retry_failed):
                continue
        todo.append((model, i, workdir))
    say(f"{exp.name}: {len(todo)} run(s) to do, {len(exp.workdirs()) - len(todo)} already done. "
        f"Simulated date {exp.as_of.describe()}.")

    http = Http(cache_dir(exp.root) / "http.sqlite")
    with ThreadPoolExecutor(max_workers=exp.concurrency) as pool:
        futures = {pool.submit(run_one, exp, m, i, d, http): (m, i, d) for m, i, d in todo}
        for f in as_completed(futures):
            model, i, workdir = futures[f]
            try:
                o = f.result()
                say(f"  {model.name} run {i}: {o.status}, {o.turns} turns, {o.tool_calls} tool calls, "
                    f"${o.cost_usd:.2f}, {o.seconds / 60:.0f} min")
            except Exception as e:
                (workdir / "error.txt").write_text(traceback.format_exc())
                say(f"  {model.name} run {i}: FAILED, {type(e).__name__}: {str(e)[:300]} (see {workdir}/error.txt)")


def cache_dir(root: Path) -> Path:
    return root.parent / ".cache"


def run_one(exp: Experiment, model: Model, index: int, workdir: Path, http: Http, connect=None) -> agent.Outcome:
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    session = Session(exp.as_of, cache_dir(exp.root), workdir, http=http, mandate=exp.mandate)
    toolset = build_toolset(session, exclude=exp.exclude_tools)
    outcome = agent.run(
        model, prompts.system(exp.as_of), prompts.task(exp.mandate), toolset, exp.budget,
        done=lambda: session.submission is not None, **({"connect": connect} if connect else {}),
    )
    (workdir / "result.json").write_text(json.dumps(
        {"model": model.name, "model_id": model.id, "run": index, "outcome": asdict(outcome),
         "submission": session.submission}, indent=2))
    return outcome

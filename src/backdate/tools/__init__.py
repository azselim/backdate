"""The tool layer: what a model sees.

Rules every tool here follows:
  * Nothing model-visible (names, descriptions, results, errors) hints that data is bounded.
  * A request reaching past the simulated date behaves like any search with no newer results.
  * Upstream failures become one generic message; the detail goes to the audit log.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema

from ..clock import AsOf
from ..guard import future_dates, unarchive
from ..http import DAY, Http, SourceError
from ..sources.edgar import Edgar
from ..sources.prices import PriceBook
from ..sources.reference import Fred, Wikipedia
from ..sources.web import Web

MAX_RESULT_CHARS = 60_000


class ToolError(Exception):
    """An error whose message is safe and useful for the model to read."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[..., str]


@dataclass
class ToolResult:
    text: str
    is_error: bool = False


class Session:
    """One model's working state, bound to one simulated date."""

    def __init__(self, as_of: AsOf, cache_dir: Path, workdir: Path, http: Http | None = None,
                 mandate: dict | None = None):
        self.as_of = as_of
        self.workdir = workdir
        self.files = workdir / "workspace"
        (self.files / "data").mkdir(parents=True, exist_ok=True)
        self.mandate = mandate or {}
        self.notes: list[dict] = []
        self.submission: dict | None = None
        self._audit_lock = threading.Lock()

        # Once the date is well in the past, upstream data for it no longer changes.
        recent = (AsOf.now().date - as_of.date).days < 8
        max_age = DAY / 4 if recent else 30 * DAY
        self.http = http or Http(cache_dir / "http.sqlite")
        self.prices = PriceBook(self.http, as_of, max_age)
        self.edgar = Edgar(self.http, as_of, max_age)
        self.web = Web(self.http, as_of, self.audit)
        self.wikipedia = Wikipedia(self.http, as_of)
        self.fred = Fred(self.http, as_of)

    def audit(self, kind: str, **info) -> None:
        """Operator-only log of anything withheld, failed or suspicious."""
        with self._audit_lock, open(self.workdir / "audit.jsonl", "a") as f:
            f.write(json.dumps({"time": time.time(), "kind": kind, **info}, default=str) + "\n")


@dataclass
class Toolset:
    session: Session
    tools: list[Tool]
    _by_name: dict[str, Tool] = field(init=False)

    def __post_init__(self):
        self._by_name = {t.name: t for t in self.tools}

    def schemas(self, style: str = "neutral") -> list[dict]:
        """Tool definitions as `neutral`, `anthropic`, `openai` (Chat), `openai-responses` or `gemini`."""
        make = {
            "neutral": lambda t: {"name": t.name, "description": t.description, "parameters": t.parameters},
            "anthropic": lambda t: {"name": t.name, "description": t.description, "input_schema": t.parameters},
            "openai": lambda t: {"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}},
            "openai-responses": lambda t: {"type": "function", "name": t.name, "description": t.description,
                                           "parameters": t.parameters, "strict": False},
            "gemini": lambda t: {"name": t.name, "description": t.description, "parametersJsonSchema": t.parameters},
        }[style]
        return [make(t) for t in self.tools]

    def call(self, name: str, args: dict | None) -> ToolResult:
        tool = self._by_name.get(name)
        if not tool:
            return ToolResult(f"Unknown tool '{name}'. Available tools: {', '.join(self._by_name)}.", True)
        # Many models send null for "not specified".
        args = {k: v for k, v in (args or {}).items() if v is not None} if isinstance(args, dict | None) else args
        try:
            jsonschema.validate(args, tool.parameters)
        except jsonschema.ValidationError as e:
            where = ".".join(str(p) for p in e.absolute_path)
            return ToolResult(f"Invalid arguments{f' at {where}' if where else ''}: {e.message[:500]}", True)
        try:
            text = unarchive(tool.run(self.session, **args))
        except ToolError as e:
            return ToolResult(str(e), True)
        except SourceError as e:
            self.session.audit("source_error", tool=name, args=args, error=str(e))
            return ToolResult("The service is temporarily unavailable. Try again, or use a different tool.", True)
        except Exception as e:  # a bug in a tool must not end a long run, nor show the model a traceback
            self.session.audit("tool_bug", tool=name, args=args, error=f"{type(e).__name__}: {e}")
            return ToolResult("The tool failed on this request. Try different arguments.", True)
        for day, context in future_dates(text, self.session.as_of)[:20]:
            self.session.audit("future_date_in_result", tool=name, args=args, date=day.isoformat(), context=context)
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + "\n[Result truncated.]"
        return ToolResult(text)


def params(required: list[str] | None = None, **properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}


def build_toolset(session: Session, exclude: list[str] | None = None, portfolio: bool = True) -> Toolset:
    from . import market, notebook, python, web
    from . import portfolio as portfolio_tools

    tools = [*web.TOOLS, *market.TOOLS, *notebook.TOOLS]
    sandbox = None if "run_python" in (exclude or []) else python.find_sandbox()
    if sandbox:
        tools.append(python.make_tool(sandbox))
    if portfolio:
        tools.append(portfolio_tools.make_tool(session.mandate))
    unknown = set(exclude or []) - {t.name for t in tools} - {"run_python"}
    if unknown:
        raise ValueError(f"can't exclude unknown tools: {', '.join(sorted(unknown))}")
    return Toolset(session, [t for t in tools if t.name not in (exclude or [])])


def load_env(path: Path = Path(".env")) -> None:
    """Minimal .env support; real environment variables win."""
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip().removeprefix("export "), value.strip().strip("'\""))

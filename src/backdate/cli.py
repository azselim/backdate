"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .clock import AsOf
from .experiment import Experiment, cache_dir, execute
from .models import registry
from .tools import Session, build_toolset, load_env, python

ROOT = Path("results")


def _session(args, workdir: Path | None = None) -> Session:
    workdir = workdir or Path(tempfile.mkdtemp(prefix="research-"))
    return Session(AsOf.parse(args.as_of), cache_dir(ROOT), workdir)


def cmd_models(args) -> int:
    as_of = AsOf.parse(args.as_of) if args.as_of else None
    for m in registry().values():
        ok, why = m.eligibility(as_of or AsOf.now())
        mark = "" if not as_of else "yes  " if ok else "no   "
        print(f"{mark}{m.id:<32} {m.provider:<11} {why}{f'  [{m.note}]' if m.note else ''}")
    return 0


def cmd_schemas(args) -> int:
    print(json.dumps(build_toolset(_session(args), portfolio=args.portfolio).schemas(args.format), indent=2))
    return 0


def cmd_call(args) -> int:
    session = _session(args)
    result = build_toolset(session).call(args.tool, json.loads(args.arguments))
    print(result.text)
    audit = session.workdir / "audit.jsonl"
    if audit.exists():
        print(f"\n--- operator audit ---\n{audit.read_text()}", file=sys.stderr)
    return int(result.is_error)


def cmd_serve(args) -> int:
    from .mcp_server import serve

    serve(build_toolset(_session(args), exclude=args.exclude, portfolio=args.portfolio), args.port)
    return 0


def cmd_run(args) -> int:
    exp = Experiment.load(args.experiment, ROOT, args.as_of)
    if args.runs:
        exp.runs = args.runs
    if args.only:
        exp.models = [m for m in exp.models if m.id in args.only or m.name in args.only]
        if not exp.models:
            raise ValueError(f"none of {args.only} are in this experiment")
    execute(exp, retry_failed=args.retry_failed)
    return 0


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:+.1%}"


def cmd_score(args) -> int:
    from .report import write
    from .scoring import score

    exp = Experiment.load(args.experiment, ROOT, args.as_of)
    scores = score(exp, args.until)
    if args.judge:
        from .judge import judge

        judge(exp, scores, redo=args.rejudge)
        scores = score(exp, args.until)
    print(f"\nBought {scores['entry']}, valued {scores['until']}")
    for b, x in scores["benchmarks"].items():
        print(f"  {b:<26} {_pct(x['metrics']['return'])}")
    for m in scores["models"]:
        if not m.get("scored"):
            print(f"  {m['model']:<26} no portfolios submitted")
            continue
        print(f"  {m['model']:<26} {_pct(m['mean'])} average of {m['scored']} (range {_pct(m['min'])} to {_pct(m['max'])}), "
              f"beat {exp.benchmarks[0]} in {m['beat_rate']:.0%} of runs")
    print(f"\nReport: {write(exp, scores)}")
    return 0


def cmd_doctor(args) -> int:
    """Check keys, sandbox and every data source."""
    from .models import PROVIDERS

    print("Model providers")
    for name, (_, _, key) in PROVIDERS.items():
        print(f"  {'ok     ' if os.environ.get(key) else 'not set'} {name} ({key})")
    print("Search and data keys")
    for key, purpose in (("EXA_API_KEY", "full web search with point-in-time page content; strongly recommended"),
                         ("SERPER_API_KEY", "Google search with a date range"),
                         ("BRAVE_API_KEY", "alternative web search"), ("TIINGO_API_KEY", "prices for delisted stocks"),
                         ("FRED_API_KEY", "economic series search"), ("SEC_USER_AGENT", "contact string the SEC asks for")):
        print(f"  {'ok     ' if os.environ.get(key) else 'not set'} {key}: {purpose}")
    sandbox = python.find_sandbox()
    backend = sandbox[0].__qualname__.split(".")[0].strip("_") if sandbox else ""
    print("Python sandbox\n  " + (f"ok      {backend}" if sandbox else "MISSING run_python will not be offered; see README"))
    print(f"Data sources, as of {args.as_of}")
    toolset, failed = build_toolset(_session(args)), 0
    for tool, arguments in (
        ("stock_quote", {"tickers": ["AAPL"]}), ("company_financials", {"ticker": "AAPL", "limit": 2}),
        ("sec_filings", {"ticker": "AAPL", "limit": 2}),
        ("sec_filings", {"query": "artificial intelligence", "forms": ["10-K"], "limit": 2}),
        ("economic_data", {"series_id": "CPIAUCSL"}), ("wikipedia", {"query": "Apple Inc."}),
        ("news_search", {"query": "Federal Reserve interest rates", "num_results": 3}),
        ("web_search", {"query": "semiconductor industry outlook", "num_results": 3}),
        ("web_fetch", {"url": "https://www.federalreserve.gov/monetarypolicy.htm"}),
    ):
        r = toolset.call(tool, arguments)
        failed += r.is_error
        print(f"  {'FAILED ' if r.is_error else 'ok     '} {tool} {json.dumps(arguments)}" + (f": {r.text[:150]}" if r.is_error else ""))
    audit = toolset.session.workdir / "audit.jsonl"
    if failed and audit.exists():
        print("Details:\n" + audit.read_text())
    return int(failed > 0)


def main() -> int:
    load_env()
    p = argparse.ArgumentParser(prog="backdate", description="Point-in-time research tools and investment-thesis benchmark.")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help, as_of=None):
        c = sub.add_parser(name, help=help)
        c.set_defaults(fn=fn)
        if as_of:
            c.add_argument("--as-of", required=as_of == "required", metavar="DATE",
                           help="any past date: YYYY-MM-DD, or YYYY-MM-DDTHH:MM New York time")
        return c

    c = add("models", cmd_models, "list known models")
    c.add_argument("--as-of", help="show which qualify for this date")
    c = add("schemas", cmd_schemas, "print tool definitions for use in your own agent", "required")
    c.add_argument("--format", default="neutral", choices=["neutral", "anthropic", "openai", "openai-responses", "gemini"])
    c.add_argument("--portfolio", action="store_true", help="include submit_portfolio")
    c = add("call", cmd_call, "call one tool by hand", "required")
    c.add_argument("tool")
    c.add_argument("arguments", nargs="?", default="{}", help="JSON")
    c = add("serve", cmd_serve, "serve the tools over MCP", "required")
    c.add_argument("--port", type=int, help="HTTP on this port instead of stdio")
    c.add_argument("--exclude", nargs="*", default=[])
    c.add_argument("--portfolio", action="store_true", help="include submit_portfolio")
    c = add("run", cmd_run, "run an experiment on a date (resumes where it left off)", "optional")
    c.add_argument("experiment", type=Path)
    c.add_argument("--only", nargs="*", help="only these models")
    c.add_argument("--runs", type=int, help="override the number of runs")
    c.add_argument("--retry-failed", action="store_true", help="redo runs that ended without a portfolio")
    c = add("score", cmd_score, "score an experiment against reality and write the report", "optional")
    c.add_argument("experiment", type=Path)
    c.add_argument("--until", help="value portfolios on this date instead of today")
    c.add_argument("--judge", action="store_true", help="have a model review each thesis in hindsight (costs money)")
    c.add_argument("--rejudge", action="store_true")
    add("doctor", cmd_doctor, "check keys, sandbox and data sources", "required")

    args = p.parse_args()
    try:
        return args.fn(args)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

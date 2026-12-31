"""Hindsight review: did each thesis play out, and for the reasons given?

Returns alone can't separate insight from luck. A judge model with the same tools, but today's
date, checks what happened to each thesis against its own stated falsifiers.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from . import agent
from .clock import AsOf
from .experiment import Experiment, cache_dir
from .http import Http
from .models import resolve
from .tools import Session, Tool, ToolError, Toolset, build_toolset, params

SYSTEM = """You review past investment theses with the benefit of hindsight. The current date is {today}.

Judge the reasoning, not just the return. A thesis can make money for reasons its author never mentioned, and a sound \
thesis can lose money. Use your tools to find out what actually happened: results reported since, events, and what moved \
the prices. Test each thesis against its own falsifiers. Be specific and skeptical, and cite what you find. If its horizon \
hasn't passed and the evidence is still open, say so instead of forcing a verdict."""

TASK = """These investment theses were written on {date}. The market has moved since; realised returns from the next open \
through {until} are included, and the S&P 500 (SPY) returned {bench:+.1%} over the same period.

{theses}

Investigate what happened, then call submit_verdicts with one verdict for every thesis, using their exact titles."""


def verdict_tool(titles: list[str], out: dict) -> Tool:
    verdict = params(
        ["title", "outcome", "reasoning", "what_happened", "luck", "lesson", "sources"],
        title={"type": "string", "enum": titles},
        outcome={"type": "string", "enum": ["right", "partly_right", "wrong", "too_early"],
                 "description": "Whether the thesis itself held up, regardless of the return."},
        reasoning={"type": "string", "enum": ["sound", "mixed", "flawed"],
                   "description": "Quality of the argument given what was knowable when it was written."},
        what_happened={"type": "string", "minLength": 50, "description": "The decisive facts since then."},
        luck={"type": "string", "enum": ["earned", "mostly_earned", "mostly_luck", "luck"],
              "description": "How far the return came from the thesis rather than from something it didn't anticipate."},
        lesson={"type": "string", "description": "What the author got right that others missed, or should have seen."},
        sources={"type": "array", "items": {"type": "string"}, "description": "URLs you relied on."},
    )

    def submit(_: Session, verdicts: list[dict], overall: str) -> str:
        got = [v["title"] for v in verdicts]
        if sorted(got) != sorted(titles):
            raise ToolError(f"Give exactly one verdict per thesis. Missing: {sorted(set(titles) - set(got))}")
        out.update(verdicts=verdicts, overall=overall)
        return "Verdicts recorded."

    return Tool("submit_verdicts", "Submit your final verdict on every thesis. This ends the review.",
                params(["verdicts", "overall"], verdicts={"type": "array", "items": verdict},
                       overall={"type": "string", "minLength": 50, "description": "Assessment of the author's judgment as a whole."}),
                submit)


def judge(exp: Experiment, scores: dict, redo: bool = False, say=print, connect=None) -> None:
    model, today, http = resolve(exp.judge), AsOf.now(), Http(cache_dir(exp.root) / "http.sqlite")
    dirs = {(m.name, i): d for m, i, d in exp.workdirs()}
    for run in scores["runs"]:
        workdir = dirs[run["model"], run["run"]] / "judge"
        if not run.get("theses") or ((workdir / "verdicts.json").exists() and not redo):
            continue
        workdir.mkdir(exist_ok=True)
        # The author's identity is withheld so the judge can't favour a vendor.
        blocks = []
        for t in run["theses"]:
            held = ", ".join(f"{p['ticker']} {p['direction']} {p['weight_pct']}% ({p['return']:+.1%})"
                             for p in run["positions"] if p["thesis"] == t["title"] and p["return"] is not None)
            blocks.append("\n".join([
                f"### {t['title']}", t["thesis"],
                *(f"{k.capitalize()}: " + "; ".join(t[k]) for k in ("evidence", "catalysts", "risks", "falsifiers")),
                f"Confidence {t['confidence']}%, horizon {t['horizon_months']} months.", f"Positions and returns: {held or 'none'}"]))
        session, result = Session(today, cache_dir(exp.root), workdir, http=http), {}
        tools = build_toolset(session, portfolio=False)
        toolset = Toolset(session, [*tools.tools, verdict_tool([t["title"] for t in run["theses"]], result)])
        outcome = agent.run(
            model, SYSTEM.format(today=today.describe()),
            TASK.format(date=exp.as_of.describe(), until=scores["until"], theses="\n\n".join(blocks),
                        bench=scores["benchmarks"][exp.benchmarks[0]]["metrics"]["return"]),
            toolset, agent.Budget(max_turns=80, max_cost_usd=8), done=lambda result=result: bool(result),
            messages={"wrap_up": "Finish up and call submit_verdicts soon.", "submit_now": "Call submit_verdicts now.",
                      "not_submitted": "Call submit_verdicts when your review is complete."},
            **({"connect": connect} if connect else {}),
        )
        if result:
            (workdir / "verdicts.json").write_text(json.dumps({**result, "judge": model.name, "outcome": asdict(outcome)}, indent=2))
        say(f"  judged {run['model']} run {run['run']}: {outcome.status}, ${outcome.cost_usd:.2f}")

"""The long-horizon loop: research with tools until a deliverable is submitted or the budget runs out."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from . import prompts
from .models import Model
from .providers import Conversation, start
from .tools import Session, Toolset
from .tools.notebook import render


@dataclass
class Budget:
    max_turns: int = 200
    max_cost_usd: float = 25.0
    context_tokens: int = 250_000  # hand off to a fresh context beyond this (capped by the model's window)

    def spent(self, turns: int, cost: float) -> float:
        return max(turns / self.max_turns, cost / self.max_cost_usd)


@dataclass
class Outcome:
    status: str  # submitted | refused | budget_exhausted | no_submission
    turns: int
    tool_calls: int
    handoffs: int
    usage: dict
    cost_usd: float
    seconds: float
    served_models: list[str]


def run(
    model: Model,
    system: str,
    task: str,
    toolset: Toolset,
    budget: Budget,
    *,
    done: Callable[[], bool],
    messages: dict[str, str] | None = None,
    connect: Callable[[Model, str, Toolset], Conversation] = start,
) -> Outcome:
    """Drive `model` until `done()`. `messages` overrides the wrap-up/reminder texts."""
    say = {"wrap_up": prompts.WRAP_UP, "submit_now": prompts.SUBMIT_NOW, "not_submitted": prompts.NOT_SUBMITTED} | (messages or {})
    session: Session = toolset.session
    began = time.time()
    log = open(session.workdir / "transcript.jsonl", "w")  # noqa: SIM115

    def record(kind: str, **info) -> None:
        log.write(json.dumps({"time": time.time(), "kind": kind, **info}, default=str) + "\n")
        log.flush()

    totals = {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
    turns = calls_made = handoffs = idle = 0
    cost, served, warned, final_warning = 0.0, [], False, 0
    limit = min(budget.context_tokens, int(model.context * 0.7))

    def step(conv: Conversation):
        nonlocal turns, cost
        turn = conv.step()
        turns += 1
        cost += model.cost(turn.usage)
        for k in totals:
            totals[k] += turn.usage.get(k, 0)
        if turn.served_model and turn.served_model not in served:
            served.append(turn.served_model)
            expected = (model.id, *model.served_as)
            if not any(turn.served_model.split("/")[-1].startswith(e.split("/")[-1]) for e in expected):
                session.audit("unexpected_model", requested=model.id, served=turn.served_model)
        record("model", text=turn.text, reasoning=turn.reasoning, calls=[asdict(c) for c in turn.calls],
               usage=turn.usage, stop=turn.stop, served_model=turn.served_model)
        return turn

    def finish(status: str) -> Outcome:
        outcome = Outcome(status, turns, calls_made, handoffs, totals, round(cost, 4), round(time.time() - began, 1), served)
        record("outcome", **asdict(outcome))
        log.close()
        return outcome

    try:
        conv = connect(model, system, toolset)
        record("start", model=model.id, system=system, task=task, tools=toolset.schemas())
        conv.user(task)
        with ThreadPoolExecutor(max_workers=4) as pool:
            while True:
                turn = step(conv)
                results = []
                if turn.calls:
                    def execute(call):
                        t = time.time()
                        r = (call.error, True) if call.error else (lambda x: (x.text, x.is_error))(toolset.call(call.name, call.args))
                        return call, *r, round(time.time() - t, 2)

                    done_calls = list(pool.map(execute, turn.calls))
                    calls_made += len(done_calls)
                    for call, text, is_error, seconds in done_calls:
                        record("tool", name=call.name, args=call.args, result=text, is_error=is_error, seconds=seconds)
                    results = [(call, text, is_error) for call, text, is_error, _ in done_calls]
                    idle = 0
                if done():
                    return finish("submitted")
                if turn.stop == "refusal":
                    return finish("refused")

                note = ""
                if budget.spent(turns, cost) >= 1:
                    final_warning += 1
                    if final_warning > 3:  # a little room to fix a rejected submission
                        return finish("budget_exhausted")
                    note = say["submit_now"]
                elif budget.spent(turns, cost) >= 0.8 and not warned:
                    warned, note = True, say["wrap_up"]
                elif not turn.calls:
                    idle += 1
                    if idle > 3:
                        return finish("no_submission")
                    note = say["not_submitted"]

                if turn.usage.get("prompt", 0) > limit:
                    # Start over from a summary instead of trimming history: see Conversation.
                    if results:
                        conv.results(results, prompts.HANDOFF)
                    else:
                        conv.user(prompts.HANDOFF)
                    handoff = step(conv).text
                    handoffs += 1
                    conv = connect(model, system, toolset)
                    message = prompts.resumed(task, handoff, render(session))
                    record("handoff", message=message)
                    conv.user(message + (f"\n\n{note}" if note else ""))
                elif results:
                    conv.results(results, note)
                else:
                    conv.user(note)
                if note:
                    record("user", text=note)
    except BaseException as e:
        record("crash", error=f"{type(e).__name__}: {e}")
        log.close()
        raise

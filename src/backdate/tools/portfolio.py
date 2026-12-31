"""submit_portfolio: the structured deliverable that ends a run."""

from __future__ import annotations

import json

from . import Session, Tool, ToolError, params

_TEXTS = lambda text: {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": text}  # noqa: E731


def make_tool(mandate: dict) -> Tool:
    shorts = bool(mandate.get("allow_short"))
    thesis = params(
        ["title", "thesis", "evidence", "catalysts", "risks", "falsifiers", "confidence", "horizon_months"],
        title={"type": "string", "minLength": 3, "description": "Short unique name; positions refer to it."},
        thesis={"type": "string", "minLength": 100, "description": "The argument: what the market is missing and why it will matter."},
        evidence=_TEXTS("Specific facts and figures you found, each with its source."),
        catalysts=_TEXTS("What should make this play out, and roughly when."),
        risks=_TEXTS("What could go wrong."),
        falsifiers=_TEXTS("Concrete, observable outcomes that would prove the thesis wrong."),
        confidence={"type": "integer", "minimum": 0, "maximum": 100, "description": "Percent chance the thesis proves right."},
        horizon_months={"type": "integer", "minimum": 1, "maximum": 120},
    )
    position = params(
        ["ticker", "weight_pct", "thesis", "rationale"],
        ticker={"type": "string", "minLength": 1},
        weight_pct={"type": "number", "exclusiveMinimum": 0, "maximum": 100, "description": "Percent of capital."},
        thesis={"type": "string", "description": "Title of the thesis this position expresses."},
        rationale={"type": "string", "minLength": 20, "description": "Why this security is a good way to express it."},
        **({"direction": {"type": "string", "enum": ["long", "short"], "description": "Default long."}} if shorts else {}),
    )
    return Tool(
        "submit_portfolio",
        "Submit your final investment theses and portfolio. This ends the assignment and can't be changed afterwards, so "
        "call it only when your research is complete. Position weights plus cash must total 100%.",
        params(["summary", "theses", "positions", "cash_pct"],
               summary={"type": "string", "minLength": 50, "description": "Your overall market view and how the portfolio reflects it."},
               theses={"type": "array", "items": thesis, "minItems": 1},
               positions={"type": "array", "items": position, "minItems": 1},
               cash_pct={"type": "number", "minimum": 0, "maximum": 100}),
        submit,
    )


def submit(s: Session, summary: str, theses: list[dict], positions: list[dict], cash_pct: float) -> str:
    if s.submission:
        raise ToolError("A portfolio has already been submitted.")
    problems = []
    titles = [t["title"].strip() for t in theses]
    if len(set(titles)) != len(titles):
        problems.append("Thesis titles must be unique.")
    seen: set[str] = set()
    clean = []
    for p in positions:
        symbol = s.prices.normalize(p["ticker"])
        if symbol in seen:
            problems.append(f"{symbol} appears more than once; combine it into one position.")
        seen.add(symbol)
        if p["thesis"].strip() not in titles:
            problems.append(f"{symbol} refers to thesis '{p['thesis']}', which is not in your theses.")
        if not s.prices.get(symbol):
            problems.append(f"No market data for {symbol}, so it can't be held. Check the symbol.")
        clean.append({**p, "ticker": symbol, "thesis": p["thesis"].strip(), "direction": p.get("direction", "long")})
    total = sum(p["weight_pct"] for p in positions) + cash_pct
    if abs(total - 100) > 0.5:
        problems.append(f"Weights plus cash total {total:.1f}%, not 100%.")
    m = s.mandate
    if m.get("max_positions") and len(positions) > m["max_positions"]:
        problems.append(f"At most {m['max_positions']} positions are allowed.")
    if m.get("min_positions") and len(positions) < m["min_positions"]:
        problems.append(f"At least {m['min_positions']} positions are required.")
    if cap := m.get("max_position_pct"):
        problems += [f"{p['ticker']} is over the {cap}% position limit." for p in clean if p["weight_pct"] > cap + 1e-9]
    if m.get("max_cash_pct") is not None and cash_pct > m["max_cash_pct"]:
        problems.append(f"Cash may be at most {m['max_cash_pct']}%.")
    if problems:
        raise ToolError("Not submitted. Fix these and submit again:\n- " + "\n- ".join(problems))
    s.submission = {"summary": summary, "theses": [{**t, "title": t["title"].strip()} for t in theses],
                    "positions": clean, "cash_pct": cash_pct}
    (s.workdir / "portfolio.json").write_text(json.dumps(s.submission, indent=2))
    return "Portfolio submitted."

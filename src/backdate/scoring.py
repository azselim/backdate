"""What each portfolio actually did after the simulated date.

Positions are bought at the first market open after the simulated moment (so the model never
trades on a price it could already see) and held. Returns include dividends and splits.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from itertools import combinations
from statistics import mean, median, stdev
from zoneinfo import ZoneInfo

from .clock import AsOf
from .experiment import Experiment, cache_dir
from .http import DAY, Http
from .sources.prices import PriceBook

TRADING_DAYS = 252


def growth(book: PriceBook, symbol: str, as_of: AsOf) -> tuple[date, dict[date, float], bool] | None:
    """(entry day, value of $1 at each close from entry on, still trading?)"""
    series = book.get(symbol)
    if not series:
        return None
    tz = ZoneInfo(series.timezone)
    held = [b for b in series.adjusted(dividends=True) if datetime.combine(b.date, time(9, 30), tz) > as_of.instant]
    if not held or held[0].open <= 0:
        return None
    alive = (book.as_of.date - held[-1].date).days <= 10
    return held[0].date, {b.date: b.close / held[0].open for b in held}, alive


def at(series: dict[date, float], days: list[date], day: date) -> float | None:
    """Value on the last observation at or before `day`."""
    i = bisect_right(days, day) - 1
    return series[days[i]] if i >= 0 else None


def metrics(nav: list[float], days: list[date], horizons: list[int], bench: list[float] | None) -> dict:
    daily = [b / a - 1 for a, b in zip([1.0, *nav], nav)]
    peak, drawdown = 1.0, 0.0
    for v in nav:
        peak = max(peak, v)
        drawdown = min(drawdown, v / peak - 1)
    out = {
        "return": nav[-1] - 1,
        "horizons": {str(h): (nav[bisect_right(days, days[0] + timedelta(days=h)) - 1] - 1
                              if days[-1] >= days[0] + timedelta(days=h) else None) for h in horizons},
        "max_drawdown": drawdown,
        "volatility": stdev(daily) * TRADING_DAYS**0.5 if len(daily) > 2 else None,
    }
    if bench:
        b = [y / x - 1 for x, y in zip([1.0, *bench], bench)]
        out["excess"] = nav[-1] - bench[-1]
        out["horizon_excess"] = {
            k: None if v is None else v - (bench[bisect_right(days, days[0] + timedelta(days=int(k))) - 1] - 1)
            for k, v in out["horizons"].items()}
        if len(b) > 2 and (var := stdev(b) ** 2):
            mb, mp = mean(b), mean(daily)
            out["beta"] = sum((x - mb) * (y - mp) for x, y in zip(b, daily)) / (len(b) - 1) / var
    return out


def score_run(submission: dict, book: PriceBook, as_of: AsOf, days: list[date], bench: list[float], horizons: list[int]) -> dict:
    positions, paths = [], []
    for p in submission["positions"]:
        w, sign = p["weight_pct"] / 100, -1 if p.get("direction") == "short" else 1
        g = growth(book, p["ticker"], as_of)
        if g is None:
            # Counted as cash rather than dropped, so the weights still add up; flagged for the reader.
            positions.append({**p, "return": None, "contribution": 0.0, "note": "no price data after the date"})
            paths.append([w] * len(days))
            continue
        _, series, alive = g
        own = sorted(series)
        path = [w * (1 + sign * ((at(series, own, d) or 1.0) - 1)) for d in days]
        paths.append(path)
        ret = sign * (series[own[-1]] - 1)
        note = "" if alive else f"stopped trading {own[-1]}; last price held"
        positions.append({**p, "return": ret, "contribution": w * ret, "excess": ret - (bench[-1] - 1), "note": note})
    # Residual absorbs rounding in the submitted weights.
    cash = 1 - sum(p["weight_pct"] for p in submission["positions"]) / 100
    nav = [cash + sum(path[i] for path in paths) for i in range(len(days))]

    theses = []
    for t in submission["theses"]:
        mine = [p for p in positions if p["thesis"] == t["title"] and p["return"] is not None]
        weight = sum(p["weight_pct"] for p in mine)
        ret = sum(p["weight_pct"] * p["return"] for p in mine) / weight if weight else None
        theses.append({**t, "weight_pct": weight, "return": ret, "contribution": sum(p["contribution"] for p in mine),
                       "beat_benchmark": None if ret is None else ret > bench[-1] - 1})
    return {"nav": nav, "metrics": metrics(nav, days, horizons, bench), "positions": positions, "theses": theses,
            "summary": submission["summary"], "cash_pct": submission["cash_pct"]}


def summarize(name: str, runs: list[dict]) -> dict:
    scored = [r for r in runs if r.get("metrics")]
    out: dict = {"model": name, "runs": len(runs), "scored": len(scored), "cost_usd": sum(r["outcome"]["cost_usd"] for r in runs)}
    if not scored:
        return out
    returns = [r["metrics"]["return"] for r in scored]
    held = [{p["ticker"] for p in r["positions"]} for r in scored]
    weights: dict[str, float] = defaultdict(float)
    count: Counter = Counter()
    for r in scored:
        for p in r["positions"]:
            count[p["ticker"]] += 1
            weights[p["ticker"]] += p["weight_pct"] * (-1 if p["direction"] == "short" else 1)
    judged = [t["beat_benchmark"] for r in scored for t in r["theses"] if t["beat_benchmark"] is not None]
    return out | {
        "mean": mean(returns), "median": median(returns), "min": min(returns), "max": max(returns),
        "stdev": stdev(returns) if len(returns) > 1 else None,
        "mean_excess": mean(r["metrics"]["excess"] for r in scored),
        "beat_rate": mean(r["metrics"]["excess"] > 0 for r in scored),
        "mean_beta": mean(r["metrics"].get("beta") or 0 for r in scored),
        "worst_drawdown": min(r["metrics"]["max_drawdown"] for r in scored),
        # How alike the runs are: average share of tickers two runs have in common.
        "overlap": mean(len(a & b) / len(a | b) for a, b in combinations(held, 2)) if len(held) > 1 else None,
        "thesis_beat_rate": mean(judged) if judged else None,
        "mean_confidence": mean(t["confidence"] for r in scored for t in r["theses"]),
        "favorites": [{"ticker": t, "runs": n, "avg_weight_pct": weights[t] / len(scored)}
                      for t, n in sorted(count.items(), key=lambda x: (-x[1], -abs(weights[x[0]])))[:12]],
    }


def score(exp: Experiment, until: str | None = None, book: PriceBook | None = None) -> dict:
    end = AsOf.parse(until) if until else AsOf.now()
    if not book:
        book = PriceBook(Http(cache_dir(exp.root) / "http.sqlite"), end, max_age=DAY / 4, active_only=False)
    benches = {b: growth(book, b, exp.as_of) for b in exp.benchmarks}
    if missing := [b for b, g in benches.items() if not g]:
        raise ValueError(f"no prices after {exp.as_of.date} for benchmark(s) {', '.join(missing)}")
    lead = benches[exp.benchmarks[0]]
    days = sorted(lead[1])
    lines = {b: [at(g[1], sorted(g[1]), d) or 1.0 for d in days] for b, g in benches.items()}
    bench = lines[exp.benchmarks[0]]

    runs = []
    for model, i, workdir in exp.workdirs():
        path = workdir / "result.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        row = {"model": model.name, "run": i, "outcome": r["outcome"], "dir": str(workdir)}
        if r["submission"]:
            row |= score_run(r["submission"], book, exp.as_of, days, bench, exp.horizons_days)
        if (verdicts := workdir / "judge" / "verdicts.json").exists():
            row["verdicts"] = json.loads(verdicts.read_text())
        runs.append(row)
    names = [m.name for m in exp.models]
    out = {
        "experiment": exp.name, "as_of": exp.as_of.instant.isoformat(), "entry": days[0].isoformat(),
        "until": days[-1].isoformat(), "days": [d.isoformat() for d in days], "mandate": exp.mandate,
        "benchmarks": {b: {"nav": nav, "metrics": metrics(nav, days, exp.horizons_days, None)} for b, nav in lines.items()},
        "models": [summarize(n, [r for r in runs if r["model"] == n]) for n in names if any(r["model"] == n for r in runs)],
        "runs": runs,
    }
    (exp.dir / "scores.json").write_text(json.dumps(out, indent=1))
    return out

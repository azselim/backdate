"""Fakes: a synthetic internet and a scripted model."""

import json
import re
from datetime import UTC, date, datetime, time, timedelta
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

import httpx
import pytest

from backdate.clock import AsOf
from backdate.http import Http
from backdate.providers import ToolCall, Turn
from backdate.tools import Session

NY = ZoneInfo("America/New_York")


def weekdays(start: date, end: date) -> list[date]:
    return [d for i in range((end - start).days + 1) if (d := start + timedelta(days=i)).weekday() < 5]


def yahoo(prices: dict[date, float], splits=None, dividends=None, kind="EQUITY") -> dict:
    """A chart payload. `prices` are as Yahoo publishes them: already adjusted for every later split."""
    stamp = lambda d: int(datetime.combine(d, time(9, 30), NY).timestamp())  # noqa: E731
    days = sorted(prices)
    column = [prices[d] for d in days]
    events = {
        "splits": {str(stamp(d)): {"date": stamp(d), "numerator": r, "denominator": 1} for d, r in (splits or {}).items()},
        "dividends": {str(stamp(d)): {"date": stamp(d), "amount": a} for d, a in (dividends or {}).items()},
    }
    return {"chart": {"result": [{
        "meta": {"currency": "USD", "instrumentType": kind, "exchangeTimezoneName": "America/New_York"},
        "timestamp": [stamp(d) for d in days], "events": events,
        "indicators": {"quote": [{"open": column, "high": column, "low": column, "close": column, "volume": [100] * len(days)}]},
    }]}}


class Internet:
    """Routes requests to handlers by URL pattern and records them. Unrouted requests are a 404."""

    def __init__(self):
        self.routes, self.requests = [], []

    def on(self, pattern: str, reply) -> None:
        self.routes.insert(0, (re.compile(pattern), reply))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        for pattern, reply in self.routes:
            if pattern.search(str(request.url)):
                out = reply(request) if callable(reply) else reply
                if isinstance(out, httpx.Response):
                    return out
                return httpx.Response(200, json=out) if not isinstance(out, str) else httpx.Response(200, html=out)
        return httpx.Response(404, text="not found")


def query(request: httpx.Request) -> dict:
    return {k: v[0] for k, v in parse_qs(urlsplit(str(request.url)).query).items()}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("EXA_API_KEY", "BRAVE_API_KEY", "SERPER_API_KEY", "TIINGO_API_KEY", "FRED_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SEC_USER_AGENT", "test test@example.com")
    monkeypatch.setattr("backdate.http.PACING", {})
    monkeypatch.setattr("backdate.http.time.sleep", lambda s: None)


@pytest.fixture
def net():
    return Internet()


@pytest.fixture
def http(net):
    return Http(None, transport=httpx.MockTransport(net))


@pytest.fixture
def session(tmp_path, http):
    def make(as_of="2026-03-03", **kw):
        return Session(AsOf.parse(as_of), tmp_path / "cache", tmp_path, http=http, **kw)
    return make


class Script:
    """A model that plays back fixed turns: each is text, or a list of (tool, args) calls."""

    def __init__(self, turns, prompt_tokens=1000, stop=None):
        self.turns, self.prompt_tokens, self.stop = list(turns), prompt_tokens, stop
        self.seen: list[str] = []
        self.conversations = 0

    def connect(self, model, system, toolset):
        self.conversations += 1
        self.seen.append(system)
        return self

    def user(self, text):
        self.seen.append(text)

    def results(self, results, note=""):
        self.seen += [text for _, text, _ in results] + ([note] if note else [])

    def step(self):
        turn = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        calls = [ToolCall(f"c{i}", n, json.loads(json.dumps(a)), None) for i, (n, a) in enumerate(turn)] if isinstance(turn, list) else []
        usage = {"input": self.prompt_tokens, "output": 100, "cache_read": 0, "cache_write": 0, "prompt": self.prompt_tokens}
        return Turn(turn if isinstance(turn, str) else "", "", calls, usage, self.stop or ("tools" if calls else "end"), "")


def portfolio(positions, theses=("Growth",), cash=0):
    return {
        "summary": "A deliberately simple portfolio used to check that the machinery works.",
        "theses": [{"title": t, "thesis": "The market underestimates how long this trend lasts. " * 3, "evidence": ["Revenue rose."],
                    "catalysts": ["Next results."], "risks": ["Recession."], "falsifiers": ["Revenue falls."],
                    "confidence": 70, "horizon_months": 6} for t in theses],
        "positions": [{"ticker": t, "weight_pct": w, "thesis": theses[0], "rationale": "The most direct way to own the trend.", **x}
                      for t, w, x in positions],
        "cash_pct": cash,
    }


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)

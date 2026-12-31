"""Daily price history, reconstructed as it looked on the simulated date.

Vendors publish history adjusted for every split and dividend up to *today*. Served
as-is, a March price would silently encode a June split. So vendor data is first
converted back to as-traded prices plus a list of corporate actions, then re-adjusted
using only the actions known on the simulated date.
"""

from __future__ import annotations

import os
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from math import prod
from zoneinfo import ZoneInfo

from ..clock import NY, AsOf
from ..http import DAY, Http

HISTORY_START = date(2000, 1, 1)


@dataclass(frozen=True)
class Bar:
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class Series:
    symbol: str
    currency: str
    kind: str  # EQUITY, ETF, INDEX, CRYPTOCURRENCY, FUTURE, CURRENCY, ...
    timezone: str
    bars: list[Bar]  # as traded, never adjusted
    splits: list[tuple[date, float]] = field(default_factory=list)  # (ex-date, new shares per old)
    dividends: list[tuple[date, float]] = field(default_factory=list)  # (ex-date, per share as paid)

    def known_at(self, day: date) -> datetime:
        """When the daily bar for `day` is final."""
        if self.kind in ("EQUITY", "ETF", "INDEX", "MUTUALFUND"):
            if self.timezone.startswith("America/"):
                return datetime.combine(day, time(16, 15), NY)
            return datetime.combine(day, time(17, 30), ZoneInfo(self.timezone))
        return datetime.combine(day + timedelta(days=1), time(0), UTC)

    def visible(self, as_of: AsOf) -> Series:
        bars = [b for b in self.bars if self.known_at(b.date) <= as_of.instant]
        today = as_of.date
        return replace(
            self,
            bars=bars,
            splits=[s for s in self.splits if s[0] <= today],
            dividends=[d for d in self.dividends if d[0] <= today],
        )

    def adjusted(self, dividends: bool = False) -> list[Bar]:
        """Bars restated on today's share basis; with `dividends`, a total-return series."""
        closes = {b.date: b.close for b in self.bars}
        days = [b.date for b in self.bars]
        factors: list[tuple[date, float]] = [(d, 1 / ratio) for d, ratio in self.splits]
        if dividends:
            for ex, amount in self.dividends:
                i = bisect_right(days, ex - timedelta(days=1)) - 1
                if i >= 0 and closes[days[i]] > amount:
                    factors.append((ex, 1 - amount / closes[days[i]]))
        out = []
        for b in self.bars:
            k = prod(f for d, f in factors if d > b.date)
            shares = prod(r for d, r in self.splits if d > b.date)
            out.append(Bar(b.date, b.open * k, b.high * k, b.low * k, b.close * k, b.volume * shares))
        return out

    def split_factor_since(self, day: date) -> float:
        return prod(r for d, r in self.splits if d > day)


class Yahoo:
    """Yahoo's chart endpoint. No key. Drops most tickers once they are delisted."""

    def __init__(self, http: Http, max_age: float = DAY):
        self.http, self.max_age = http, max_age

    def fetch(self, symbol: str) -> Series | None:
        start = int(datetime.combine(HISTORY_START, time(0), UTC).timestamp())
        params = {"interval": "1d", "events": "div,splits", "period1": start,
                  "period2": int(datetime.now(UTC).timestamp())}
        r = self.http.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params=params, cache_key_params={"interval": "1d", "period1": start}, max_age=self.max_age,
        )
        if r.status >= 400:
            return None
        result = (r.json().get("chart") or {}).get("result")
        return self.parse(symbol, result[0]) if result else None

    @staticmethod
    def parse(symbol: str, data: dict) -> Series | None:
        meta, stamps = data["meta"], data.get("timestamp") or []
        tz_name = meta.get("exchangeTimezoneName") or "America/New_York"
        tz = ZoneInfo(tz_name)
        day = lambda ts: datetime.fromtimestamp(ts, tz).date()  # noqa: E731
        events = data.get("events") or {}
        splits = sorted(
            (day(s["date"]), s["numerator"] / s["denominator"])
            for s in (events.get("splits") or {}).values() if s.get("numerator") and s.get("denominator")
        )
        later_splits = lambda d: prod(r for ex, r in splits if ex > d)  # noqa: E731
        dividends = sorted(
            (day(v["date"]), v["amount"] * later_splits(day(v["date"])))
            for v in (events.get("dividends") or {}).values() if v.get("amount")
        )
        q = data["indicators"]["quote"][0]
        bars: dict[date, Bar] = {}
        for i, ts in enumerate(stamps):
            op, hi, lo, c = (q[k][i] for k in ("open", "high", "low", "close"))
            if c is None:
                continue
            d = day(ts)
            k = later_splits(d)
            op, hi, lo = (x if x else c for x in (op, hi, lo))
            bars[d] = Bar(d, op * k, hi * k, lo * k, c * k, (q["volume"][i] or 0) / k)
        if not bars:
            return None
        return Series(symbol, meta.get("currency") or "USD", meta.get("instrumentType") or "EQUITY",
                      tz_name, [bars[d] for d in sorted(bars)], splits, dividends)


class Tiingo:
    """US equities and ETFs including delisted ones. Needs TIINGO_API_KEY."""

    def __init__(self, http: Http, key: str, max_age: float = DAY):
        self.http, self.key, self.max_age = http, key, max_age

    def fetch(self, symbol: str) -> Series | None:
        if not symbol.replace("-", "").isalnum():
            return None  # indices, futures, FX and crypto are not on this endpoint
        params = {"startDate": HISTORY_START.isoformat(), "format": "json"}
        r = self.http.get(f"https://api.tiingo.com/tiingo/daily/{symbol}/prices", params=params,
                          headers={"Authorization": f"Token {self.key}"}, max_age=self.max_age)
        if r.status >= 400:
            return None
        rows = r.json()
        return self.parse(symbol, rows) if rows else None

    @staticmethod
    def parse(symbol: str, rows: list[dict]) -> Series:
        day = lambda row: date.fromisoformat(row["date"][:10])  # noqa: E731
        return Series(
            symbol, "USD", "EQUITY", "America/New_York",
            [Bar(day(r), r["open"], r["high"], r["low"], r["close"], r["volume"]) for r in rows],
            [(day(r), r["splitFactor"]) for r in rows if r.get("splitFactor", 1) not in (0, 1)],
            [(day(r), r["divCash"]) for r in rows if r.get("divCash")],
        )


class PriceBook:
    """All price access goes through here, bound to one simulated date."""

    def __init__(self, http: Http, as_of: AsOf, max_age: float = DAY, active_only: bool = True):
        self.as_of, self.active_only = as_of, active_only
        self.vendors = [Yahoo(http, max_age)]
        if key := os.environ.get("TIINGO_API_KEY"):
            self.vendors.append(Tiingo(http, key, max_age))
        self._memo: dict[str, Series | None] = {}

    @staticmethod
    def normalize(symbol: str) -> str:
        s = symbol.strip().upper().lstrip("$")
        # Class shares: BRK.B -> BRK-B. Leave exchange suffixes such as 7203.T or SAP.DE alone.
        if s.endswith((".A", ".B", ".C")):
            s = s[:-2] + "-" + s[-1]
        return s

    def get(self, symbol: str) -> Series | None:
        """History up to the simulated date, or None if nothing was trading then."""
        s = self.normalize(symbol)
        if s not in self._memo:
            self._memo[s] = None
            for vendor in self.vendors:
                full = vendor.fetch(s)
                view = full.visible(self.as_of) if full else None
                # A symbol whose history stopped long before the simulated date is a dead or
                # reassigned ticker, not something you could have traded.
                stale = view and view.bars and (self.as_of.date - view.bars[-1].date).days > 10
                if view and view.bars and not (stale and self.active_only):
                    self._memo[s] = view
                    break
        return self._memo[s]

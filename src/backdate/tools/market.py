"""Stocks, company financials, SEC filings and economic data."""

from __future__ import annotations

import csv
from datetime import date, timedelta

from ..sources.edgar import CONCEPTS, PER_SHARE, Fact, Facts
from ..sources.prices import Bar, Series
from . import Session, Tool, ToolError, params
from .web import _DATE, _check_date


def _num(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "n/a"
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(x) >= size:
            return f"{x / size:,.{digits}f}{unit}"
    return f"{x:,.{digits}f}"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.1%}"


def _series(s: Session, ticker: str) -> Series:
    series = s.prices.get(ticker)
    if not series:
        raise ToolError(f"No market data found for '{ticker}'. Check the symbol with find_ticker.")
    return series


def _change(bars: list[Bar], since: date) -> float | None:
    """Return from the last close on or before `since`."""
    base = next((b for b in reversed(bars) if b.date <= since), None)
    return bars[-1].close / base.close - 1 if base else None


def _fundamentals(s: Session, ticker: str, series: Series | None) -> tuple[int | None, Facts | None]:
    cik = s.edgar.cik(ticker)
    if not cik:
        return None, None
    return cik, s.edgar.facts(cik, series.split_factor_since) if series else s.edgar.facts(cik)


def stock_quote(s: Session, tickers: list[str]) -> str:
    out = []
    for ticker in tickers:
        series = s.prices.get(ticker)
        if not series:
            out.append(f"{ticker.upper()}: no market data found. Check the symbol with find_ticker.")
            continue
        bars, total = series.adjusted(), series.adjusted(dividends=True)
        last, year = bars[-1], [b for b in bars if b.date > bars[-1].date - timedelta(days=365)]
        d = last.date
        spans = {"1 week": d - timedelta(days=7), "1 month": d - timedelta(days=30), "3 months": d - timedelta(days=91),
                 "6 months": d - timedelta(days=182), "YTD": date(d.year - 1, 12, 31), "1 year": d - timedelta(days=365),
                 "3 years": d - timedelta(days=1096), "5 years": d - timedelta(days=1826)}
        cik, facts = _fundamentals(s, ticker, series) if series.kind == "EQUITY" else (None, None)
        name = s.edgar.name(cik) if cik else ""
        lines = [
            f"{series.symbol}{f' - {name}' if name else ''} ({series.kind.lower()}, {series.currency})",
            f"Last close: {last.close:,.2f} on {d}"
            + (f" ({_pct(last.close / bars[-2].close - 1)} on the day)" if len(bars) > 1 else ""),
            f"52-week range: {min(b.low for b in year):,.2f} - {max(b.high for b in year):,.2f}",
            f"Volume: {_num(last.volume, 1)} (3-month average {_num(sum(b.volume for b in bars[-63:]) / len(bars[-63:]), 1)})",
            "Total return: " + ", ".join(f"{k} {_pct(_change(total, v))}" for k, v in spans.items()),
        ]
        paid = [amount / series.split_factor_since(ex) for ex, amount in series.dividends if ex > d - timedelta(days=365)]
        if paid:
            lines.append(f"Dividends, last 12 months: {sum(paid):.2f} per share ({sum(paid) / last.close:.2%} yield)")
        if facts and facts.foreign_issuer:
            lines.append("Valuation: not calculated for foreign issuers, whose US-traded unit may represent several shares")
        elif facts and facts.currency == series.currency:
            lines += _valuation(facts, last.close)
        out.append("\n".join(lines))
    return "\n\n".join(out)


def _valuation(facts: Facts, price: float) -> list[str]:
    shares, eps = facts.shares_outstanding(), facts.trailing("Diluted EPS", "income")
    if not shares:
        return []
    cap = price * shares.value
    parts = [f"Market cap: {_num(cap)}"]
    if eps:
        parts.append(f"trailing P/E {price / eps.value:.1f} (EPS {eps.value:.2f})" if eps.value > 0
                     else f"trailing EPS {eps.value:.2f}")
    if (revenue := facts.trailing("Revenue", "income")) and revenue.value > 0:
        parts.append(f"P/S {cap / revenue.value:.1f}")
    cash, capex = facts.trailing("Operating cash flow", "cashflow"), facts.trailing("Capital expenditure", "cashflow")
    if cash and capex and cash.end == capex.end:
        parts.append(f"free cash flow yield {(cash.value - capex.value) / cap:.1%}")
    return [", ".join(parts)]


def stock_history(s: Session, ticker: str, start_date: str | None = None, end_date: str | None = None,
                  interval: str = "auto") -> str:
    series = _series(s, ticker)
    _check_date(start_date), _check_date(end_date)
    end = date.fromisoformat(end_date) if end_date else series.bars[-1].date
    start = date.fromisoformat(start_date) if start_date else min(end, series.bars[-1].date) - timedelta(days=365)
    price = {b.date: b for b in series.adjusted()}
    total = {b.date: b.close for b in series.adjusted(dividends=True)}
    days = [d for d in price if start <= d <= end]
    if not days:
        raise ToolError(f"No trading data for {series.symbol} between {start} and {end}. "
                        f"Available from {series.bars[0].date} to {series.bars[-1].date}.")

    path = s.files / "data" / f"{series.symbol.replace('=', '_').replace('^', '')}_daily.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "open", "high", "low", "close", "volume", "total_return_close"])
        for d in days:
            b = price[d]
            w.writerow([d, *(round(x, 4) for x in (b.open, b.high, b.low, b.close)), int(b.volume), round(total[d], 4)])

    if interval == "auto":
        interval = "daily" if len(days) <= 70 else "weekly" if len(days) <= 380 else "monthly"
    key = {"daily": lambda d: d, "weekly": lambda d: d.isocalendar()[:2], "monthly": lambda d: (d.year, d.month)}[interval]
    groups: dict = {}
    for d in days:
        groups.setdefault(key(d), []).append(price[d])
    rows = ["period_end,open,high,low,close,volume"]
    for g in groups.values():
        rows.append(f"{g[-1].date},{g[0].open:.2f},{max(b.high for b in g):.2f},{min(b.low for b in g):.2f},"
                    f"{g[-1].close:.2f},{sum(b.volume for b in g):.0f}")
    if len(rows) > 400:
        rows = [rows[0], *rows[-399:]]
    first, last = price[days[0]], price[days[-1]]
    return (f"{series.symbol} {interval} prices ({series.currency}, split-adjusted), {days[0]} to {days[-1]}. "
            f"Price change {_pct(last.close / first.close - 1)}, with dividends {_pct(total[days[-1]] / total[days[0]] - 1)}, "
            f"high {max(price[d].high for d in days):.2f}, low {min(price[d].low for d in days):.2f}.\n"
            f"Daily data saved to data/{path.name} for run_python.\n\n" + "\n".join(rows))


def find_ticker(s: Session, query: str) -> str:
    rows = []
    for ticker, cik in s.edgar.search_companies(query, limit=12):
        if s.prices.get(ticker):
            industry = (s.edgar.submissions(cik) or {}).get("sicDescription") or ""
            rows.append(f"{ticker}: {s.edgar.name(cik)}" + (f" ({industry})" if industry else ""))
    if not rows:
        return f"No US-listed company found for '{query}'. ETFs, indices and non-US listings can be queried by symbol directly."
    return "\n".join(rows[:8])


def company_financials(s: Session, ticker: str, statement: str = "all", period: str = "quarterly", limit: int = 8) -> str:
    cik, facts = _fundamentals(s, ticker, s.prices.get(ticker))
    if not facts:
        raise ToolError(f"No SEC financial data for '{ticker}'. It may be a fund or not file with the SEC.")
    sections = []
    for name in CONCEPTS if statement == "all" else [statement]:
        lines = {item: facts.line(item, concepts, "instant" if name == "balance" else period)
                 for item, concepts in CONCEPTS[name].items()}
        lines = {k: v for k, v in lines.items() if v}
        if name == "balance" and period == "annual":
            year_ends = set(facts.line("Net income", CONCEPTS["income"]["Net income"], "annual"))
            lines = {k: {e: f for e, f in v.items() if e in year_ends} for k, v in lines.items()}
        if name == "cashflow" and {"Operating cash flow", "Capital expenditure"} <= lines.keys():
            ocf, capex = lines["Operating cash flow"], lines["Capital expenditure"]
            lines["Free cash flow"] = {e: Fact(f.start, e, f.value - capex[e].value, f.filed)
                                       for e, f in ocf.items() if e in capex}
        # Anchor the columns on periods where several items are reported, to skip stray one-off dates.
        counts: dict[date, int] = {}
        for v in lines.values():
            for e in v:
                counts[e] = counts.get(e, 0) + 1
        ends = sorted((e for e, n in counts.items() if n >= max(1, len(lines) // 3)), reverse=True)[:limit]
        if not ends:
            continue
        table = [f"{'item':<30}" + "".join(f"{e.isoformat():>13}" for e in ends)]
        for item, v in lines.items():
            cells = []
            for e in ends:
                f = v.get(e)
                if f is None:
                    cells.append("-")
                else:
                    cells.append(f"{f.value:.2f}" if item in PER_SHARE else _num(f.value))
            table.append(f"{item:<30}" + "".join(f"{c:>13}" for c in cells))
        if name == "income" and "Revenue" in lines:
            rev = lines["Revenue"]
            for label, item in (("Gross margin", "Gross profit"), ("Operating margin", "Operating income"), ("Net margin", "Net income")):
                if item in lines:
                    table.append(f"{label:<30}" + "".join(
                        f"{lines[item][e].value / rev[e].value:>13.1%}" if e in lines[item] and e in rev and rev[e].value
                        else f"{'-':>13}" for e in ends))
            growth = []
            for e in ends:
                prior = next((f for x, f in rev.items() if 350 <= (e - x).days <= 380), None)
                growth.append(f"{rev[e].value / prior.value - 1:>13.1%}" if e in rev and prior and prior.value else f"{'-':>13}")
            table.append(f"{'Revenue growth (YoY)':<30}" + "".join(growth))
        title = {"income": "Income statement", "balance": "Balance sheet", "cashflow": "Cash flow"}[name]
        sections.append(f"{title}\n" + "\n".join(table))
    if not sections:
        raise ToolError(f"No {period} {statement} data reported for '{ticker}'.")
    head = f"{ticker.upper()} - {s.edgar.name(cik)}, {period}, {facts.currency}, columns are period end dates"
    return head + "\n\n" + "\n\n".join(sections)


def sec_filings(s: Session, ticker: str | None = None, query: str | None = None, forms: list[str] | None = None,
                start_date: str | None = None, limit: int = 15) -> str:
    _check_date(start_date)
    if query:
        q = query
        if ticker:
            cik = s.edgar.cik(ticker)
            if not cik:
                raise ToolError(f"'{ticker}' was not found among SEC filers. Check it with find_ticker.")
            q = f'{query} "{s.edgar.name(cik)}"'
        rows = s.edgar.full_text_search(q, forms, start_date, s.as_of.last_full_day, limit)
        lines = [f"{r['filed']}  {r['form']}  {r['company']}  {r['description']}\n  {r['url']}" for r in rows]
    elif ticker:
        cik = s.edgar.cik(ticker)
        if not cik:
            raise ToolError(f"'{ticker}' was not found among SEC filers. Check it with find_ticker.")
        rows = [f for f in s.edgar.filings(cik, forms, limit) if not start_date or f.filed >= start_date]
        lines = [f"{f.filed}  {f.form}  {f.description}{f' (period {f.period})' if f.period else ''}\n  {f.url}" for f in rows]
    else:
        raise ToolError("Give a ticker, a query, or both.")
    return "\n".join(lines) if lines else "No matching filings found."


def economic_data(s: Session, series_id: str | None = None, search: str | None = None, start_date: str | None = None) -> str:
    _check_date(start_date)
    if not series_id:
        if not search:
            raise ToolError("Give a series_id or a search phrase.")
        found = s.fred.search(search)
        if not found:
            return f"Search is unavailable or found nothing. Commonly used series: {COMMON_SERIES}"
        return "\n".join(f"{x['id']}: {x['title']} ({x['frequency_short']}, {x['units_short']})" for x in found)
    sid = series_id.strip().upper()
    data = s.fred.series(sid)
    if not data:
        raise ToolError(f"No data found for series '{sid}'. Commonly used series: {COMMON_SERIES}")
    chosen = [x for x in data if not start_date or x[0] >= date.fromisoformat(start_date)]
    path = s.files / "data" / f"{sid}.csv"
    path.write_text("date,value\n" + "\n".join(f"{d},{v}" for d, v in chosen))
    shown = chosen[-60:]
    last_day, last = data[-1]
    year_ago = next((v for d, v in reversed(data) if d <= last_day - timedelta(days=364)), None)
    change = f", {last / year_ago - 1:+.2%} vs a year earlier" if year_ago else ""
    return (f"{sid}: latest {last:g} ({last_day}){change}. Showing {len(shown)} of {len(chosen)} observations; "
            f"all saved to data/{path.name} for run_python.\n\ndate,value\n" + "\n".join(f"{d},{v:g}" for d, v in shown))


COMMON_SERIES = (
    "CPIAUCSL (CPI), PCEPILFE (core PCE), UNRATE (unemployment), PAYEMS (payrolls), GDPC1 (real GDP), FEDFUNDS, DGS2 and "
    "DGS10 (Treasury yields), T10Y2Y (yield curve), BAMLH0A0HYM2 (high-yield spread), DTWEXBGS (dollar index), DCOILWTICO "
    "(WTI oil), INDPRO (industrial production), HOUST (housing starts), UMCSENT (consumer sentiment), M2SL (money supply)"
)
_TICKER = {"type": "string", "minLength": 1, "description": "Stock symbol, e.g. NVDA."}

TOOLS = [
    Tool("find_ticker", "Look up the stock symbol for a US-listed company by name.",
         params(["query"], query={"type": "string", "minLength": 1, "description": "Company name or symbol."}),
         find_ticker),
    Tool("stock_quote",
         "Get the latest closing price, trailing returns, 52-week range, volume, dividend yield and valuation (market "
         "cap, P/E, P/S, free cash flow yield) for one or more symbols. Also accepts ETFs (SPY), indices (^GSPC, ^VIX), "
         "crypto (BTC-USD), currencies (EURUSD=X) and commodity futures (GC=F, CL=F).",
         params(["tickers"], tickers={"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 15,
                                      "description": "Symbols, e.g. [\"NVDA\", \"AMD\"]."}),
         stock_quote),
    Tool("stock_history",
         "Get historical prices for a symbol. Defaults to the past year. Accepts the same symbols as stock_quote.",
         params(["ticker"], ticker=_TICKER,
                start_date={**_DATE, "description": "First day, YYYY-MM-DD. Default: one year back."},
                end_date={**_DATE, "description": "Last day, YYYY-MM-DD. Default: latest."},
                interval={"type": "string", "enum": ["auto", "daily", "weekly", "monthly"],
                          "description": "Row spacing. Default auto, based on the length of the range."}),
         stock_history),
    Tool("company_financials",
         "Get a company's reported income statement, balance sheet and cash flow from its SEC filings, with margins and "
         "growth. US-listed companies only.",
         params(["ticker"], ticker=_TICKER,
                statement={"type": "string", "enum": ["all", "income", "balance", "cashflow"], "description": "Default all."},
                period={"type": "string", "enum": ["quarterly", "annual"], "description": "Default quarterly."},
                limit={"type": "integer", "minimum": 1, "maximum": 12, "description": "Number of periods. Default 8."}),
         company_financials),
    Tool("sec_filings",
         "List a company's SEC filings, newest first, or search the full text of all filings. Returns URLs to read with "
         "web_fetch. Useful forms: 10-K (annual report), 10-Q (quarterly), 8-K (material events and earnings releases), "
         "DEF 14A (proxy), 4 (insider trades), 13F-HR (fund holdings), S-1 (IPO).",
         params(None, ticker={**_TICKER, "description": "Company whose filings to list."},
                query={"type": "string", "minLength": 2, "description": "Full-text search; put exact phrases in quotes."},
                forms={"type": "array", "items": {"type": "string"}, "description": "Only these form types, e.g. [\"10-K\", \"8-K\"]."},
                start_date={**_DATE, "description": "Only filings on or after this date (YYYY-MM-DD)."},
                limit={"type": "integer", "minimum": 1, "maximum": 50, "description": "Default 15."}),
         sec_filings),
    Tool("economic_data",
         f"Get US and global economic time series from FRED. Common series: {COMMON_SERIES}.",
         params(None, series_id={"type": "string", "minLength": 1, "description": "FRED series ID."},
                search={"type": "string", "minLength": 2, "description": "Find series IDs by keyword, if you don't know the ID."},
                start_date={**_DATE, "description": "First observation date (YYYY-MM-DD)."}),
         economic_data),
]

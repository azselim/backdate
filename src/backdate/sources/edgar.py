"""SEC EDGAR: company identity, filings and XBRL financials, filtered by when they were filed."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from ..clock import NY, AsOf
from ..http import DAY, Http, Response, SourceError

ARCHIVE = re.compile(r"sec\.gov/(?:ix\?doc=/)?Archives/edgar/data/(\d+)/(\d{18})/(.*)", re.I)

# Line item -> XBRL concepts, most specific first. For each period the first concept with data wins.
CONCEPTS: dict[str, dict[str, list[str]]] = {
    "income": {
        "Revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                    "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense", "Revenue"],
        "Cost of revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfSales"],
        "Gross profit": ["GrossProfit"],
        "R&D expense": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
        "SG&A expense": ["SellingGeneralAndAdministrativeExpense"],
        "Operating income": ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],
        "Interest expense": ["InterestExpense", "InterestExpenseNonoperating"],
        "Income tax": ["IncomeTaxExpenseBenefit", "IncomeTaxExpenseContinuingOperations"],
        "Net income": ["NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent", "ProfitLoss"],
        "Diluted EPS": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "DilutedEarningsLossPerShare"],
        "Diluted shares": ["WeightedAverageNumberOfDilutedSharesOutstanding", "AdjustedWeightedAverageShares"],
    },
    "balance": {
        "Cash & equivalents": ["CashAndCashEquivalentsAtCarryingValue", "CashAndCashEquivalents",
                               "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
        "Short-term investments": ["MarketableSecuritiesCurrent", "ShortTermInvestments",
                                   "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
        "Receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
        "Inventory": ["InventoryNet", "Inventories"],
        "Current assets": ["AssetsCurrent", "CurrentAssets"],
        "Total assets": ["Assets"],
        "Current liabilities": ["LiabilitiesCurrent", "CurrentLiabilities"],
        "Long-term debt": ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"],
        "Total liabilities": ["Liabilities"],
        "Shareholders' equity": ["StockholdersEquity", "EquityAttributableToOwnersOfParent",
                                 "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    },
    "cashflow": {
        "Operating cash flow": ["NetCashProvidedByUsedInOperatingActivities",
                                "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
                                "CashFlowsFromUsedInOperatingActivities"],
        "Capital expenditure": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
                                "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"],
        "Depreciation & amortization": ["DepreciationDepletionAndAmortization",
                                        "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization"],
        "Stock-based compensation": ["ShareBasedCompensation"],
        "Share repurchases": ["PaymentsForRepurchaseOfCommonStock"],
        "Dividends paid": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    },
}
PER_SHARE = {"Diluted EPS"}
SHARE_COUNT = {"Diluted shares"}


@dataclass(frozen=True)
class Fact:
    start: date | None
    end: date
    value: float
    filed: date

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1 if self.start else 0


@dataclass(frozen=True)
class Filing:
    cik: int
    accession: str
    form: str
    filed: str
    accepted: str
    period: str
    document: str
    description: str

    @property
    def url(self) -> str:
        return (f"https://www.sec.gov/Archives/edgar/data/{self.cik}/{self.accession.replace('-', '')}/{self.document}")


class Edgar:
    def __init__(self, http: Http, as_of: AsOf, max_age: float = DAY):
        self.http, self.as_of, self.max_age = http, as_of, max_age

    def _get(self, url: str, max_age: float | None = None, **kw) -> Response:
        # The SEC refuses automated clients that don't identify themselves with a contact address.
        contact = os.environ.get("SEC_USER_AGENT")
        if not contact:
            raise SourceError("SEC_USER_AGENT is not set. The SEC requires one, e.g. 'Your Name you@example.com'.")
        return self.http.get(url, headers={"User-Agent": contact}, max_age=self.max_age if max_age is None else max_age, **kw)

    # -- identity ---------------------------------------------------------------

    def _tickers(self) -> list[dict]:
        r = self._get("https://www.sec.gov/files/company_tickers.json")
        return list(r.json().values()) if r.status == 200 else []

    def cik(self, symbol: str) -> int | None:
        s = symbol.strip().upper().replace(".", "-")
        return next((t["cik_str"] for t in self._tickers() if t["ticker"] == s), None)

    def search_companies(self, query: str, limit: int = 10) -> list[tuple[str, int]]:
        """(ticker, cik) pairs matching a name or ticker, best first."""
        q = query.strip().lower()
        words = re.findall(r"[a-z0-9]+", q)
        scored = []
        for rank, t in enumerate(self._tickers()):  # the file is ordered by market cap
            title, ticker = t["title"].lower(), t["ticker"].lower()
            if ticker == q:
                score = 0
            elif title.startswith(q):
                score = 1
            elif words and all(w in title for w in words):
                score = 2
            else:
                continue
            scored.append((score, rank, t["ticker"], t["cik_str"]))
        return [(ticker, cik) for _, _, ticker, cik in sorted(scored)[:limit]]

    def submissions(self, cik: int) -> dict | None:
        r = self._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        return r.json() if r.status == 200 else None

    def name(self, cik: int) -> str:
        """The company's name on the simulated date, even if it was renamed later."""
        sub = self.submissions(cik)
        if not sub:
            return ""
        for former in sorted(sub.get("formerNames") or [], key=lambda f: f.get("to") or ""):
            if not self.as_of.allows((former.get("to") or "")[:10]):
                return former["name"]
        return sub["name"]

    # -- filings ----------------------------------------------------------------

    def filings(self, cik: int, forms: list[str] | None, limit: int) -> list[Filing]:
        sub = self.submissions(cik)
        if not sub:
            return []
        wanted = {f.upper() for f in forms or []}
        out: list[Filing] = []

        def take(cols: dict) -> bool:
            for i, accession in enumerate(cols["accessionNumber"]):
                f = Filing(cik, accession, cols["form"][i], cols["filingDate"][i], cols["acceptanceDateTime"][i],
                           cols["reportDate"][i], cols["primaryDocument"][i],
                           cols["primaryDocDescription"][i] or cols["items"][i])
                if not self.as_of.allows(f.accepted or f.filed) or not self.as_of.allows(f.filed):
                    continue
                if wanted and f.form.upper().removesuffix("/A") not in wanted and f.form.upper() not in wanted:
                    continue
                out.append(f)
                if len(out) >= limit:
                    return True
            return False

        if not take(sub["filings"]["recent"]):
            for extra in sub["filings"].get("files") or []:
                r = self._get(f"https://data.sec.gov/submissions/{extra['name']}")
                if r.status == 200 and take(r.json()):
                    break
        return out

    def full_text_search(self, query: str, forms: list[str] | None, start: str | None, end: date, limit: int) -> list[dict]:
        params = {"q": query, "dateRange": "custom", "startdt": start or "2001-01-01", "enddt": end.isoformat()}
        if forms:
            params["forms"] = ",".join(forms)
        r = self._get("https://efts.sec.gov/LATEST/search-index", params=params)
        if r.status != 200:
            return []
        hits = []
        for h in r.json().get("hits", {}).get("hits", []):
            src, (accession, _, filename) = h["_source"], h["_id"].partition(":")
            if not self.as_of.allows(src.get("file_date")) or not src.get("ciks"):
                continue
            cik = int(src["ciks"][0])
            hits.append({
                "form": src.get("form") or (src.get("root_forms") or [""])[0],
                "filed": src["file_date"],
                "company": re.sub(r"\s+\(CIK \d+\)", "", (src.get("display_names") or [""])[0]),
                "description": src.get("file_description") or src.get("file_type") or "",
                "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{filename}",
            })
        return hits[:limit]

    def accepted_at(self, cik: int, accession: str) -> str | datetime | None:
        """When a filing became public."""
        dashed = f"{accession[:10]}-{accession[10:12]}-{accession[12:]}"
        if sub := self.submissions(cik):
            cols = sub["filings"]["recent"]
            if dashed in cols["accessionNumber"]:
                return cols["acceptanceDateTime"][cols["accessionNumber"].index(dashed)]
        r = self._get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{dashed}-index.htm")
        m = re.search(r"Accepted</div>\s*<div class=\"info\">(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", r.text)
        return datetime.fromisoformat(m[1]).replace(tzinfo=NY) if m else None

    def document(self, url: str) -> Response | None:
        """An archived filing document, if it had been filed by the simulated date."""
        m = ARCHIVE.search(url)
        if not m or not self.as_of.allows(self.accepted_at(int(m[1]), m[2])):
            return None
        # Filed documents never change, so they can be cached indefinitely.
        r = self._get(f"https://www.sec.gov/Archives/edgar/data/{int(m[1])}/{m[2]}/{m[3]}", max_age=10**9)
        return r if r.status == 200 else None

    # -- financials ---------------------------------------------------------------

    def facts(self, cik: int, split_factor_since: Callable[[date], float] = lambda day: 1.0) -> Facts | None:
        r = self._get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        return Facts(r.json(), self.as_of, split_factor_since) if r.status == 200 else None


class Facts:
    """A company's reported numbers as known on the simulated date.

    When a period has been restated, the value from the latest filing *visible at that date* is used.
    Share counts and per-share figures are restated for splits that happened after they were filed, so
    figures from different filings can be compared and added up.
    """

    def __init__(self, raw: dict, as_of: AsOf, split_factor_since: Callable[[date], float] = lambda day: 1.0):
        self.as_of, self._splits = as_of, split_factor_since
        self._raw = raw.get("facts") or {}
        self.currency = self._currency()

    def _currency(self) -> str:
        for name in CONCEPTS["income"]["Revenue"] + ["Assets"]:
            for taxonomy in ("us-gaap", "ifrs-full"):
                if units := (self._raw.get(taxonomy, {}).get(name) or {}).get("units"):
                    return "USD" if "USD" in units else next(iter(units))
        return "USD"

    def concept(self, name: str, unit: str) -> dict[tuple[date | None, date], Fact]:
        latest: dict[tuple[date | None, date], Fact] = {}
        for taxonomy in ("us-gaap", "ifrs-full", "dei"):
            units = (self._raw.get(taxonomy, {}).get(name) or {}).get("units") or {}
            for row in units.get(unit, []):
                if not self.as_of.allows(row["filed"]):
                    continue
                start = date.fromisoformat(row["start"]) if row.get("start") else None
                filed, value = date.fromisoformat(row["filed"]), row["val"]
                if unit == "shares":
                    value *= self._splits(filed)
                elif unit.endswith("/shares"):
                    value /= self._splits(filed)
                f = Fact(start, date.fromisoformat(row["end"]), value, filed)
                key = (f.start, f.end)
                if key not in latest or f.filed >= latest[key].filed:
                    latest[key] = f
        return latest

    def _unit(self, item: str) -> str:
        return f"{self.currency}/shares" if item in PER_SHARE else "shares" if item in SHARE_COUNT else self.currency

    def line(self, item: str, concepts: list[str], period: str) -> dict[date, Fact]:
        """Values keyed by period end. `period` is annual, quarterly or instant."""
        merged: dict[date, Fact] = {}
        for name in concepts:
            facts = self.concept(name, self._unit(item))
            if period == "instant":
                found = {f.end: f for f in facts.values() if f.start is None}
            elif period == "annual":
                found = {f.end: f for f in facts.values() if 340 <= f.days <= 385}
            else:
                found = self._quarters(facts, derive=item not in SHARE_COUNT)
            for end, f in found.items():
                merged.setdefault(end, f)
        return merged

    @staticmethod
    def _quarters(facts: dict, derive: bool) -> dict[date, Fact]:
        out = {f.end: f for f in facts.values() if 75 <= f.days <= 105}
        if not derive:
            return out
        # Cash-flow items and fourth quarters are only reported cumulatively: difference them.
        by_start: dict[date, list[Fact]] = defaultdict(list)
        for f in facts.values():
            if f.start and f.days <= 385:
                by_start[f.start].append(f)
        for run in by_start.values():
            run.sort(key=lambda f: f.end)
            for prev, cur in zip(run, run[1:]):
                gap = (cur.end - prev.end).days
                if 75 <= gap <= 105 and cur.end not in out:
                    out[cur.end] = Fact(prev.end + timedelta(days=1), cur.end, cur.value - prev.value,
                                        max(cur.filed, prev.filed))
        return out

    def trailing(self, item: str, statement: str) -> Fact | None:
        """Sum of the last four quarters, or the last fiscal year when quarters are not reported."""
        concepts = CONCEPTS[statement][item]
        q = self.line(item, concepts, "quarterly")
        ends = sorted(q)[-4:]
        if len(ends) == 4 and 260 <= (ends[-1] - ends[0]).days <= 290:
            return Fact(q[ends[0]].start, ends[-1], sum(q[e].value for e in ends), max(q[e].filed for e in ends))
        annual = self.line(item, concepts, "annual")
        return annual[max(annual)] if annual else None

    @property
    def foreign_issuer(self) -> bool:
        """Files 20-F: what trades in the US is often a receipt worth several (or part of a) share."""
        rows = [r for name in ("Assets", "EntityCommonStockSharesOutstanding") for taxonomy in self._raw.values()
                for unit in (taxonomy.get(name) or {}).get("units", {}).values() for r in unit if self.as_of.allows(r["filed"])]
        return bool(rows) and max(rows, key=lambda r: r["filed"]).get("form", "").startswith("20-F")

    def shares_outstanding(self) -> Fact | None:
        for name in ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"):
            if facts := self.concept(name, "shares"):
                newest = max(facts.values(), key=lambda f: f.end)
                if (self.as_of.date - newest.end).days < 500 and newest.value > 0:
                    return newest
        diluted = self.line("Diluted shares", CONCEPTS["income"]["Diluted shares"], "quarterly")
        return diluted[max(diluted)] if diluted else None

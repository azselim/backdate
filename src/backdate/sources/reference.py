"""Wikipedia (by revision) and FRED/ALFRED economic data (by vintage)."""

from __future__ import annotations

import csv
import io
import os
import re
from datetime import date, datetime

import mwparserfromhell

from ..clock import AsOf, local_day
from ..http import DAY, Http, SourceError


class Wikipedia:
    """Articles exactly as they read on the simulated date.

    Works from the revision's wikitext rather than rendered HTML, because rendering an old
    revision pulls in today's version of every template it uses.
    """

    API = "https://en.wikipedia.org/w/api.php"

    def __init__(self, http: Http, as_of: AsOf):
        self.http, self.as_of = http, as_of

    def _query(self, **params) -> dict:
        r = self.http.get(self.API, params={"action": "query", "format": "json", "formatversion": "2", **params},
                          max_age=30 * DAY)
        if r.status != 200:
            raise SourceError(f"wikipedia: HTTP {r.status}")
        return r.json().get("query") or {}

    def article(self, title: str) -> tuple[str, str, str] | None:
        """(title, revision date, text) of the newest revision at or before the date."""
        pages = self._query(prop="revisions", titles=title, redirects="1", rvlimit="1", rvdir="older",
                            rvstart=self.as_of.utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            rvprop="timestamp|content", rvslots="main").get("pages") or []
        if not pages or not pages[0].get("revisions"):
            return None
        rev = pages[0]["revisions"][0]
        if not self.as_of.allows(rev["timestamp"]):
            return None
        return pages[0]["title"], local_day(rev["timestamp"]), self.to_text(rev["slots"]["main"]["content"])

    def search(self, query: str, limit: int = 6) -> list[str]:
        return [h["title"] for h in self._query(list="search", srsearch=query, srlimit=str(limit)).get("search", [])]

    @staticmethod
    def to_text(wikitext: str) -> str:
        wikitext = re.sub(r"<ref[^>/]*/>|<ref.*?</ref>|<!--.*?-->", "", wikitext, flags=re.S)
        code = mwparserfromhell.parse(wikitext)
        facts = []
        for t in code.filter_templates(recursive=False):
            if str(t.name).strip().lower().startswith("infobox"):
                for p in t.params:
                    value = " ".join(re.sub(r"[{}|]+", " ", p.value.strip_code(keep_template_params=True)).split())
                    if value and len(value) < 300:
                        facts.append(f"{str(p.name).strip()}: {value}")
        body = re.sub(r"\n{3,}", "\n\n", code.strip_code()).strip()
        body = "\n".join(line for line in body.splitlines() if not re.match(r"(Category|File|Image):", line.strip()))
        return ("\n".join(facts) + "\n\n" if facts else "") + body


class Fred:
    """US economic data as first published, before later revisions."""

    def __init__(self, http: Http, as_of: AsOf):
        self.http, self.as_of, self.key = http, as_of, os.environ.get("FRED_API_KEY")

    def series(self, series_id: str) -> list[tuple[date, float]] | None:
        # A vintage includes everything released that day, so mid-day clocks use the day before.
        vintage = self.as_of.last_full_day.isoformat()
        if self.key:
            r = self.http.get("https://api.stlouisfed.org/fred/series/observations", params={
                "series_id": series_id, "realtime_start": vintage, "realtime_end": vintage,
                "file_type": "json", "api_key": self.key,
            }, cache_key_params={"series_id": series_id, "vintage": vintage})
            rows = [(o["date"], o["value"]) for o in r.json().get("observations", [])] if r.status == 200 else []
        else:
            r = self.http.get("https://alfred.stlouisfed.org/graph/alfredgraph.csv",
                              params={"id": series_id, "vintage_date": vintage})
            rows = [tuple(row[:2]) for row in csv.reader(io.StringIO(r.text))][1:] if r.status == 200 else []
        out = []
        for day, value in rows:
            try:
                out.append((datetime.strptime(day, "%Y-%m-%d").date(), float(value)))
            except ValueError:
                continue  # "." marks a missing observation
        return [o for o in out if self.as_of.allows(o[0])] or None

    def search(self, query: str, limit: int = 10) -> list[dict]:
        if not self.key:
            return []
        r = self.http.get("https://api.stlouisfed.org/fred/series/search", params={
            "search_text": query, "limit": limit, "order_by": "popularity", "sort_order": "desc",
            "file_type": "json", "api_key": self.key,
        }, cache_key_params={"search": query, "limit": limit}, max_age=30 * DAY)
        return r.json().get("seriess", []) if r.status == 200 else []

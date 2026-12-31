"""Web search and page retrieval as of a past date.

Two independent archives are used: Exa's versioned index (needs EXA_API_KEY) and the
Internet Archive (no key). Whatever an archive claims, the capture timestamp it returns
is re-checked here, and a capture without a usable timestamp is refused.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from urllib.parse import urljoin, urlsplit

from ..clock import AsOf
from ..guard import future_dates, unarchive, url_date
from ..http import FOREVER, Http, SourceError


@dataclass(frozen=True)
class Hit:
    title: str
    url: str
    published: str | None
    snippet: str = ""


@dataclass(frozen=True)
class Page:
    url: str
    captured: datetime
    content_type: str
    body: bytes = b""
    text: str = ""  # already-extracted text, when the archive supplies it
    title: str = ""


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


class Exa:
    """Exa search with `snapshotAsOf`: content comes from the newest crawl at or before the date.

    The snapshot bounds content, not ranking. Publication date is bounded separately.
    """

    def __init__(self, http: Http, as_of: AsOf, key: str):
        self.http, self.as_of, self.headers = http, as_of, {"x-api-key": key}

    def search(self, query: str, count: int, start: str | None, end: str, domains: list[str] | None,
               news: bool) -> list[Hit]:
        body: dict = {
            "query": query, "type": "auto", "numResults": count, "endPublishedDate": end,
            "contents": {"highlights": True, "snapshotAsOf": _iso(self.as_of.instant)},
        }
        if start:
            body["startPublishedDate"] = start
        if domains:
            body["includeDomains"] = domains
        if news:
            body["category"] = "news"
        r = self.http.post("https://api.exa.ai/search", body, headers=self.headers)
        if r.status != 200:
            raise SourceError(f"exa search: HTTP {r.status} {r.text[:300]}")
        hits = []
        for x in r.json().get("results", []):
            captured = self.as_of.allows(x.get("snapshotAt"))
            snippet = " … ".join(x.get("highlights") or []) if captured else ""
            published = x.get("publishedDate")
            if published is None and captured:
                published = x["snapshotAt"]  # undated page, proven to exist by its capture
            hits.append(Hit(x.get("title") or "", x["url"], published, snippet))
        return hits

    def fetch(self, url: str) -> Page | None:
        body = {"urls": [url], "text": True, "snapshotAsOf": _iso(self.as_of.instant)}
        r = self.http.post("https://api.exa.ai/contents", body, headers=self.headers)
        if r.status != 200:
            raise SourceError(f"exa contents: HTTP {r.status} {r.text[:300]}")
        for x in r.json().get("results", []):
            if x.get("text") and self.as_of.allows(x.get("snapshotAt")):
                captured = datetime.fromisoformat(x["snapshotAt"].replace("Z", "+00:00"))
                return Page(url, captured, "text/plain", text=x["text"], title=x.get("title") or "")
        return None


class Brave:
    """Brave Search. Bounds publication date only, so snippets go through the text guard."""

    def __init__(self, http: Http, as_of: AsOf, key: str):
        self.http, self.as_of = http, as_of
        self.headers = {"X-Subscription-Token": key, "Accept": "application/json"}

    def search(self, query: str, count: int, start: str | None, end: str, domains: list[str] | None,
               news: bool) -> list[Hit]:
        if domains:
            query += " (" + " OR ".join(f"site:{d}" for d in domains) + ")"
        kind = "news" if news else "web"
        params = {"q": query, "count": min(count, 20), "freshness": f"{start or '1995-01-01'}to{end}"}
        r = self.http.get(f"https://api.search.brave.com/res/v1/{kind}/search", params=params, headers=self.headers)
        if r.status != 200:
            raise SourceError(f"brave: HTTP {r.status} {r.text[:300]}")
        data = r.json()
        rows = data.get("results", []) if news else (data.get("web") or {}).get("results", [])
        return [Hit(_strip_tags(x.get("title", "")), x["url"], x.get("page_age"), _strip_tags(x.get("description", "")))
                for x in rows]


class Google:
    """Google results through Serper, using Google's own custom date range.

    Google bounds the date it believes a page was published. It does not bound what the page says
    today, so snippets go through the text guard and pages are always read from an archive.
    """

    def __init__(self, http: Http, as_of: AsOf, key: str):
        self.http, self.as_of, self.headers = http, as_of, {"X-API-KEY": key}

    def search(self, query: str, count: int, start: str | None, end: str, domains: list[str] | None,
               news: bool) -> list[Hit]:
        us = lambda day: f"{day[5:7]}/{day[8:10]}/{day[:4]}"  # noqa: E731
        if domains:
            query += " (" + " OR ".join(f"site:{d}" for d in domains) + ")"
        body = {"q": query, "num": count, "tbs": f"cdr:1,cd_min:{us(start or '1995-01-01')},cd_max:{us(end)}"}
        kind = "news" if news else "search"
        r = self.http.post(f"https://google.serper.dev/{kind}", body, headers=self.headers)
        if r.status != 200:
            raise SourceError(f"google: HTTP {r.status} {r.text[:300]}")
        return [Hit(x.get("title", ""), x["link"], _spelled_date(x.get("date")), x.get("snippet", ""))
                for x in r.json().get("news" if news else "organic", [])]


def _spelled_date(text: str | None) -> str | None:
    """'Mar 3, 2026' as ISO. Relative dates ("2 days ago") count from the real today, so they are refused."""
    for pattern in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y"):
        try:
            return datetime.strptime(text or "", pattern).date().isoformat()
        except ValueError:
            continue
    return None


class Gdelt:
    """GDELT's global news index. No key. `seendate` is when GDELT itself first saw the article."""

    def __init__(self, http: Http, as_of: AsOf):
        self.http, self.as_of = http, as_of

    def search(self, query: str, count: int, start: str | None, end: str, domains: list[str] | None,
               news: bool) -> list[Hit]:
        stop = min(datetime.fromisoformat(end).replace(hour=23, minute=59, second=59, tzinfo=UTC), self.as_of.utc)
        begin = datetime.fromisoformat(start).replace(tzinfo=UTC) if start else stop - timedelta(days=90)
        q = re.sub(r"[^\w\s\"'.&-]", " ", query)
        q = " ".join(w for w in q.split() if len(w) > 2 or w.isupper())
        q += " sourcelang:english"
        if domains:
            sites = " OR ".join(f"domainis:{d}" for d in domains)
            q += f" ({sites})" if len(domains) > 1 else f" {sites}"
        params = {"query": q, "mode": "ArtList", "format": "json", "sort": "HybridRel", "maxrecords": min(count * 3, 75),
                  "startdatetime": begin.strftime("%Y%m%d%H%M%S"), "enddatetime": stop.strftime("%Y%m%d%H%M%S")}
        r = self.http.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params)
        if r.status != 200 or not r.text.lstrip().startswith("{"):
            raise SourceError(f"gdelt: HTTP {r.status} {r.text[:200]}")
        hits, titles = [], set()
        for a in r.json().get("articles", []):
            seen = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
            title = re.sub(r"\s+([,.:;?!%'’])", r"\1", " ".join(a["title"].split()))
            if title.lower() not in titles:  # the index carries many syndicated copies
                titles.add(title.lower())
                hits.append(Hit(title, a["url"], seen.isoformat()))
        return hits


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s)


class Wayback:
    """The Internet Archive's newest capture at or before the simulated date."""

    CDX = "https://web.archive.org/cdx/search/cdx"
    _SNAPSHOT = re.compile(r"web\.archive\.org/web/(\d{14})(?:[a-z]{2}_)?/(.+)", re.I)

    def __init__(self, http: Http, as_of: AsOf):
        self.http, self.as_of = http, as_of

    def _latest(self, url: str) -> tuple[str, str] | None:
        params = {"url": url, "to": self.as_of.utc.strftime("%Y%m%d%H%M%S"), "filter": "statuscode:200",
                  "fl": "timestamp,original", "output": "json", "limit": "-1"}
        r = self.http.get(self.CDX, params=params)
        rows = r.json() if r.status == 200 and r.body.strip() else []
        return (rows[-1][0], rows[-1][1]) if len(rows) > 1 else None

    def fetch(self, url: str) -> Page | None:
        for _ in range(4):
            found = self._latest(url)
            if not found:
                return None
            stamp, original = found
            target = f"https://web.archive.org/web/{stamp}id_/{original}"
            for _ in range(4):
                captured = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
                # The archive serves the *nearest* capture and redirects freely in both
                # directions in time, so every hop is checked, not just the first.
                if captured > self.as_of.instant:
                    return None
                r = self.http.get(target, max_age=FOREVER)
                if r.status == 200:
                    return Page(unarchive(original), captured, r.content_type, r.body)
                if not (300 <= r.status < 400 and r.location):
                    return None
                target = urljoin(target, r.location)
                hop = self._SNAPSHOT.search(target)
                if not hop:
                    break
                stamp = hop[1]
            else:
                return None
            url = unarchive(target)  # redirected to a live address: look that address up in the archive
        return None


class Web:
    """Search and fetch across the configured backends, with every result re-verified."""

    def __init__(self, http: Http, as_of: AsOf, audit=lambda kind, **info: None):
        self.as_of, self.audit = as_of, audit
        self.wayback = Wayback(http, as_of)
        keyed = [cls(http, as_of, os.environ[name]) if os.environ.get(name) else None
                 for cls, name in ((Exa, "EXA_API_KEY"), (Google, "SERPER_API_KEY"), (Brave, "BRAVE_API_KEY"))]
        self.exa = keyed[0]
        self.engines = [e for e in (*keyed, Gdelt(http, as_of)) if e]

    def search(self, query: str, count: int, start: str | None, end: str | None, domains: list[str] | None,
               news: bool = False) -> list[Hit]:
        last_day = self.as_of.date.isoformat()
        end = min(end, last_day) if end else last_day
        if start and start > end:
            return []
        failures = []
        for engine in self.engines:
            name = type(engine).__name__
            try:
                raw = engine.search(query, count, start, end, domains, news)
            except SourceError as e:
                failures.append(str(e))
                self.audit("engine_failed", engine=name, error=str(e))
                continue
            hits = [h for h in map(self._admit, raw) if h]
            if len(hits) < len(raw):
                self.audit("results_withheld", engine=name, query=query, count=len(raw) - len(hits))
            if hits:
                return hits[:count]
        if len(failures) == len(self.engines):
            raise SourceError("; ".join(failures))
        return []

    def _admit(self, hit: Hit) -> Hit | None:
        if not self.as_of.allows(hit.published):
            return None
        in_path = url_date(hit.url)
        if in_path and not self.as_of.allows(in_path):
            return None
        if future_dates(hit.title, self.as_of):
            return None
        if future_dates(hit.snippet, self.as_of):
            self.audit("snippet_withheld", url=hit.url)
            return replace(hit, snippet="")
        return hit

    def fetch(self, url: str) -> Page | None:
        for archive in (self.exa, self.wayback):
            if archive is None:
                continue
            try:
                page = archive.fetch(url)
            except SourceError as e:
                self.audit("archive_failed", archive=type(archive).__name__, url=url, error=str(e))
                continue
            if page and page.captured <= self.as_of.instant:
                return page
        self.audit("no_capture", url=url, host=urlsplit(url).hostname)
        return None

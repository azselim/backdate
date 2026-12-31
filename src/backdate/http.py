"""HTTP access for data sources: retries, per-host pacing and an on-disk cache.

The cache is shared between runs, so every model in an experiment sees byte-identical
upstream data and repeated queries are free. It holds raw upstream responses, some of
which contain post-cutoff data; it must never be readable from the model's sandbox.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

FOREVER = 10 * 365 * 86400
DAY = 86400

# Minimum seconds between requests, per host.
PACING = {
    "api.gdeltproject.org": 5.5,
    "web.archive.org": 1.0,
    "www.sec.gov": 0.15,
    "data.sec.gov": 0.15,
    "efts.sec.gov": 0.15,
    "query1.finance.yahoo.com": 0.3,
    "en.wikipedia.org": 0.2,
    "alfred.stlouisfed.org": 0.5,
}


# Some services reject the HTTP library's default name and others reject anything else.
USER_AGENTS = {
    "query1.finance.yahoo.com": "Mozilla/5.0",
    "en.wikipedia.org": "backdate/0.1 (point-in-time research tool)",
}


class SourceError(Exception):
    """An upstream service failed. The message is for operators, never for the model."""


@dataclass
class Response:
    status: int
    url: str
    content_type: str
    location: str
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self):
        try:
            return json.loads(self.body)
        except ValueError as e:
            raise SourceError(f"{self.url}: expected JSON, got {self.text[:200]!r}") from e


class Http:
    def __init__(self, cache_path: Path | None, transport: httpx.BaseTransport | None = None):
        self._client = httpx.Client(timeout=40, transport=transport)
        self._pace_locks: dict[str, threading.Lock] = {}
        self._last_hit: dict[str, float] = {}
        self._lock = threading.Lock()
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path or ":memory:", check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, fetched REAL, status INTEGER,"
            " url TEXT, content_type TEXT, location TEXT, body BLOB)"
        )
        self._db.commit()

    def get(self, url: str, params: dict | None = None, **kw) -> Response:
        return self.request("GET", url, params=params, **kw)

    def post(self, url: str, body: dict, **kw) -> Response:
        return self.request("POST", url, body=body, **kw)

    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict | None = None,
        body: dict | None = None,
        headers: dict | None = None,
        max_age: float = FOREVER,
        cache_key_params: dict | None = None,
        attempts: int = 4,
    ) -> Response:
        """`cache_key_params` replaces `params` in the cache key, for params that vary per call
        without changing meaning (API keys, "now" timestamps)."""
        key_params = params if cache_key_params is None else cache_key_params
        key = hashlib.sha256(json.dumps([method, url, key_params, body], sort_keys=True).encode()).hexdigest()
        if cached := self._read(key, max_age):
            return cached

        host = urlsplit(url).hostname or ""
        error = "no attempt made"
        for attempt in range(attempts):
            if attempt:
                time.sleep(3 * 2 ** (attempt - 1))
            self._pace(host)
            agent = {"User-Agent": USER_AGENTS[host]} if host in USER_AGENTS else {}
            try:
                r = self._client.request(method, url, params=params, json=body, headers={**agent, **(headers or {})})
            except httpx.HTTPError as e:
                error = f"{type(e).__name__}: {e}"
                continue
            if r.status_code == 429 or r.status_code >= 500:
                error = f"HTTP {r.status_code}"
                continue
            response = Response(
                r.status_code, str(r.url).split("?")[0], r.headers.get("content-type", ""), r.headers.get("location", ""), r.content
            )
            if r.status_code < 400 or r.status_code == 404:
                self._write(key, response)
            if r.status_code in (401, 402, 403):
                raise SourceError(f"{method} {host}{urlsplit(url).path}: HTTP {r.status_code} {response.text[:300]}")
            return response
        raise SourceError(f"{method} {host}{urlsplit(url).path}: {error} after {attempts} attempts")

    def _pace(self, host: str) -> None:
        gap = PACING.get(host)
        if not gap:
            return
        with self._lock:
            lock = self._pace_locks.setdefault(host, threading.Lock())
        with lock:
            wait = self._last_hit.get(host, 0) + gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_hit[host] = time.monotonic()

    def _read(self, key: str, max_age: float) -> Response | None:
        with self._lock:
            row = self._db.execute(
                "SELECT fetched, status, url, content_type, location, body FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row and time.time() - row[0] <= max_age:
            return Response(*row[1:])
        return None

    def _write(self, key: str, r: Response) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO responses VALUES (?,?,?,?,?,?,?)",
                (key, time.time(), r.status, r.url, r.content_type, r.location, r.body),
            )
            self._db.commit()

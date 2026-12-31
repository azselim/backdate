"""Leak detection on text.

Structured timestamps are enforced by `AsOf`. This module is the second line: it looks
for explicit calendar dates between the simulated date and the real present inside free
text. Such a date is not proof of a leak (a March article may say "the Fed meets on
April 29, 2026"), so callers choose: search snippets that contain one are withheld,
everything else is delivered and flagged in the operator's audit log.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from urllib.parse import unquote

from .clock import AsOf

_MONTHS = {
    m: i
    for i, names in enumerate(
        ["jan january", "feb february", "mar march", "apr april", "may", "jun june", "jul july",
         "aug august", "sep sept september", "oct october", "nov november", "dec december"], start=1)
    for m in names.split()
}
_MONTH = r"(?P<mon>" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_PATTERNS = [
    re.compile(rf"\b{_MONTH}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>20\d\d)\b", re.I),
    re.compile(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH},?\s+(?P<year>20\d\d)\b", re.I),
    re.compile(r"\b(?P<year>20\d\d)-(?P<num>\d{2})-(?P<day>\d{2})(?!\d)"),
    re.compile(r"\b(?P<num>\d{1,2})/(?P<day>\d{1,2})/(?P<year>20\d\d)\b"),
]
_URL_DATE = re.compile(r"/(20\d\d)[/-](\d{1,2})(?:[/-](\d{1,2}))?(?=[/\-_.]|$)")
_ARCHIVE_PREFIX = re.compile(r"(?:https?:)?//web\.archive\.org/web/\d+(?:[a-z]{2}_)?/|/web/\d{14}(?:[a-z]{2}_)?/", re.I)


def future_dates(text: str, as_of: AsOf, now: AsOf | None = None) -> list[tuple[date, str]]:
    """Explicit dates in `text` that fall after `as_of` and not after the real present."""
    start, end = as_of.date, (now or AsOf.now()).date + timedelta(days=1)
    found = []
    for pattern in _PATTERNS:
        for m in pattern.finditer(text):
            g = m.groupdict()
            month = _MONTHS[g["mon"].lower()] if g.get("mon") else int(g["num"])
            try:
                d = date(int(g["year"]), month, int(g["day"]))
            except ValueError:
                continue
            if start < d <= end:
                context = " ".join(text[max(0, m.start() - 80) : m.end() + 80].split())
                found.append((d, context))
    return found


def url_date(url: str) -> str | None:
    """The publication date many news sites embed in the path, e.g. /2026/03/05/."""
    m = _URL_DATE.search(url)
    if not m or not 1 <= int(m[2]) <= 12:
        return None
    # A month-only path says nothing more precise than the month, which is not evidence
    # against a page published earlier in that same month, so report only full dates.
    if not m[3] or not 1 <= int(m[3]) <= 31:
        return None
    return f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}"


def unarchive(text: str) -> str:
    """Rewrite archive-mirror links back to the original URLs."""
    return _ARCHIVE_PREFIX.sub("", text)


def clean_url(url: str) -> str:
    return unquote(unarchive(url.strip())).replace(" ", "%20")

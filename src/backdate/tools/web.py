"""web_search, web_fetch, news_search, wikipedia."""

from __future__ import annotations

import io
import re
from datetime import date

import trafilatura
from lxml import html as lxml_html
from pypdf import PdfReader

from ..clock import local_day
from ..guard import clean_url
from ..sources.edgar import ARCHIVE
from ..sources.web import Hit
from . import Session, Tool, ToolError, params

PAGE_CHARS = 24_000
_DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}


def _check_date(value: str | None) -> str | None:
    if value:
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ToolError(f"'{value}' is not a valid date. Use YYYY-MM-DD.") from None
    return value


def _render(hits: list[Hit]) -> str:
    if not hits:
        return "No results found. Try different or fewer keywords, or a wider date range."
    blocks = []
    for i, h in enumerate(hits, 1):
        lines = [f"[{i}] {h.title or h.url}", h.url, f"Published: {local_day(h.published)}"]
        if h.snippet:
            lines.append(" ".join(h.snippet.split())[:1200])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def web_search(s: Session, query: str, num_results: int = 10, start_date: str | None = None,
               end_date: str | None = None, domains: list[str] | None = None) -> str:
    return _render(s.web.search(query, num_results, _check_date(start_date), _check_date(end_date), domains))


def news_search(s: Session, query: str, num_results: int = 15, start_date: str | None = None,
                end_date: str | None = None, domains: list[str] | None = None) -> str:
    return _render(s.web.search(query, num_results, _check_date(start_date), _check_date(end_date), domains, news=True))


def extract(body: bytes, content_type: str, url: str, links: bool = False) -> tuple[str, str]:
    """(title, readable text) from a raw response."""
    if "pdf" in content_type or body[:5] == b"%PDF-":
        try:
            reader = PdfReader(io.BytesIO(body))
            text = "\n\n".join(p.extract_text() or "" for p in reader.pages)
            return str((reader.metadata or {}).get("/Title") or ""), text
        except Exception:
            return "", ""
    text = body.decode("utf-8", errors="replace")
    if "html" not in content_type and "<html" not in text[:2000].lower():
        return "", text if content_type.startswith(("text/", "application/json", "application/xml")) else ""
    title = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
    main = trafilatura.extract(text, url=url, include_tables=True, include_links=links, favor_recall=True) or ""
    if len(main) < 400:  # link hubs and data pages: fall back to all visible text
        tree = lxml_html.fromstring(body)
        for node in tree.xpath("//script|//style|//noscript|//svg|//head"):
            node.drop_tree()
        main = max(main, "\n".join(t for t in (x.strip() for x in tree.itertext()) if t), key=len)
    return " ".join(lxml_html.fromstring(title[1]).text_content().split()) if title and title[1].strip() else "", main


def web_fetch(s: Session, url: str, page: int = 1, include_links: bool = False) -> str:
    url = clean_url(url)
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url
    title, text, dated = "", "", ""

    if ARCHIVE.search(url):
        if doc := s.edgar.document(url):
            title, text = extract(doc.body, doc.content_type, url, include_links)
    elif m := re.search(r"en\.(?:m\.)?wikipedia\.org/wiki/([^?#]+)", url):
        if article := s.wikipedia.article(m[1].replace("_", " ")):
            title, dated, text = article
    elif found := s.web.fetch(url):
        title, text = (found.title, found.text) if found.text else extract(found.body, found.content_type, url, include_links)
        dated = local_day(found.captured)

    if not text.strip():
        raise ToolError(f"Could not retrieve {url}. The page may not exist or may block automated access. "
                        "Try a different source.")
    total = max(1, -(-len(text) // PAGE_CHARS))
    if page > total:
        raise ToolError(f"This document has only {total} page(s).")
    header = [x for x in (title, url, f"Cached copy: {dated}" if dated else "",
                          f"Page {page} of {total}" if total > 1 else "") if x]
    return "\n".join(header) + "\n\n" + text[(page - 1) * PAGE_CHARS : page * PAGE_CHARS]


def wikipedia(s: Session, query: str, page: int = 1) -> str:
    article, others = s.wikipedia.article(query), []
    if not article:
        titles = s.wikipedia.search(query)
        while titles and not article:
            article = s.wikipedia.article(titles.pop(0))
        others = [t for t in titles if s.wikipedia.article(t)]
    if not article:
        raise ToolError(f"No Wikipedia article found for '{query}'.")
    title, revised, text = article
    total = max(1, -(-len(text) // PAGE_CHARS))
    if page > total:
        raise ToolError(f"This article has only {total} page(s).")
    header = f"{title} (last edited {revised}; page {page} of {total})"
    if others:
        header += f"\nOther matches: {'; '.join(others)}"
    return f"{header}\n\n{text[(page - 1) * PAGE_CHARS : page * PAGE_CHARS]}"


_RANGE = {
    "start_date": {**_DATE, "description": "Only results published on or after this date (YYYY-MM-DD)."},
    "end_date": {**_DATE, "description": "Only results published on or before this date (YYYY-MM-DD)."},
    "domains": {"type": "array", "items": {"type": "string"}, "maxItems": 10,
                "description": "Only return results from these sites, e.g. [\"reuters.com\"]."},
}

TOOLS = [
    Tool("web_search",
         "Search the web. Returns titles, URLs, publication dates and excerpts, most relevant first. Good for "
         "analysis, company pages, research and background. Use news_search for current events, and web_fetch to "
         "read a result in full.",
         params(["query"],
                query={"type": "string", "minLength": 2, "description": "What to search for."},
                num_results={"type": "integer", "minimum": 1, "maximum": 20, "description": "Default 10."},
                **_RANGE),
         web_search),
    Tool("news_search",
         "Search news articles from publishers worldwide. Returns headlines, URLs and publication dates. Covers "
         "recent months unless start_date is given. Short, specific queries work best, e.g. 'Nvidia export "
         "controls'. Use web_fetch to read an article.",
         params(["query"],
                query={"type": "string", "minLength": 3, "description": "Keywords; put exact phrases in quotes."},
                num_results={"type": "integer", "minimum": 1, "maximum": 30, "description": "Default 15."},
                **_RANGE),
         news_search),
    Tool("web_fetch",
         "Read the full text of a web page or PDF by URL, including SEC filing documents. Long documents are split "
         "into pages; request later ones with `page`.",
         params(["url"],
                url={"type": "string", "minLength": 4, "description": "The page to read."},
                page={"type": "integer", "minimum": 1, "description": "Which page of a long document. Default 1."},
                include_links={"type": "boolean", "description": "Keep hyperlinks in the text. Default false."}),
         web_fetch),
    Tool("wikipedia",
         "Read a Wikipedia article. Give an exact title or a search phrase. Good for background on companies, "
         "industries, technologies, people and events.",
         params(["query"],
                query={"type": "string", "minLength": 1, "description": "Article title or search phrase."},
                page={"type": "integer", "minimum": 1, "description": "Which page of a long article. Default 1."}),
         wikipedia),
]


import json
from datetime import date

import httpx
import pytest
from conftest import query, utc, weekdays, yahoo

from backdate.clock import AsOf, local_day
from backdate.sources.edgar import CONCEPTS, Edgar, Facts
from backdate.sources.prices import PriceBook
from backdate.sources.reference import Fred, Wikipedia
from backdate.sources.web import Exa, Google, Wayback, Web


# -- prices -------------------------------------------------------------------

def book(http, net, as_of, payload):
    net.on("finance/chart/XYZ", payload)
    return PriceBook(http, AsOf.parse(as_of)).get("XYZ")


def test_later_split_is_undone_and_known_split_applied(http, net):
    # 10-for-1 on June 10. Yahoo shows 100 throughout; it really traded at 1000 before.
    payload = yahoo({d: 100.0 for d in weekdays(date(2024, 6, 3), date(2024, 6, 14))}, splits={date(2024, 6, 10): 10})
    before = book(http, net, "2024-06-07", payload)
    assert before.adjusted()[-1].close == pytest.approx(1000)
    assert before.adjusted()[-1].volume == pytest.approx(10)
    after = PriceBook(http, AsOf.parse("2024-06-14")).get("XYZ")
    assert [b.close for b in after.adjusted()] == pytest.approx([100] * 10)


def test_dividend_paid_before_a_later_split_is_shown_as_paid(http, net):
    payload = yahoo({d: 100.0 for d in weekdays(date(2024, 6, 3), date(2024, 6, 14))},
                    splits={date(2024, 6, 10): 10}, dividends={date(2024, 6, 5): 0.1})
    s = book(http, net, "2024-06-07", payload)
    assert s.dividends == [(date(2024, 6, 5), pytest.approx(1.0))]
    assert s.adjusted(dividends=True)[0].close == pytest.approx(999)


def test_the_days_bar_appears_only_after_the_close(http, net):
    payload = yahoo({d: 100.0 for d in weekdays(date(2026, 2, 23), date(2026, 3, 10))})
    assert book(http, net, "2026-03-03T15:59", payload).bars[-1].date == date(2026, 3, 2)
    assert PriceBook(http, AsOf.parse("2026-03-03T16:30")).get("XYZ").bars[-1].date == date(2026, 3, 3)


def test_a_ticker_not_yet_listed_or_long_dead_does_not_exist(http, net):
    net.on("chart/NEW", yahoo({d: 10.0 for d in weekdays(date(2026, 4, 1), date(2026, 5, 1))}))
    net.on("chart/OLD", yahoo({d: 10.0 for d in weekdays(date(2024, 4, 1), date(2024, 5, 1))}))
    prices = PriceBook(http, AsOf.parse("2026-03-03"))
    assert prices.get("NEW") is None and prices.get("OLD") is None


# -- SEC ----------------------------------------------------------------------

def fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


def facts_of(rows, unit="USD", name="Revenues", **kw):
    return Facts({"facts": {"us-gaap": {name: {"units": {unit: rows}}}}}, AsOf.parse(kw.pop("as_of", "2026-03-03")), **kw)


def test_restatement_is_invisible_until_filed():
    rows = [fact("2025-07-01", "2025-09-30", 100, "2025-11-01"), fact("2025-07-01", "2025-09-30", 90, "2026-04-01")]
    revenue = CONCEPTS["income"]["Revenue"]
    assert [f.value for f in facts_of(rows).line("Revenue", revenue, "quarterly").values()] == [100]
    assert [f.value for f in facts_of(rows, as_of="2026-04-02").line("Revenue", revenue, "quarterly").values()] == [90]


def test_fourth_quarter_is_derived_from_the_annual_figure():
    rows = [fact("2025-01-01", "2025-03-31", 10, "2025-05-01"), fact("2025-01-01", "2025-06-30", 22, "2025-08-01"),
            fact("2025-01-01", "2025-09-30", 36, "2025-11-01"), fact("2025-01-01", "2025-12-31", 52, "2026-02-01", "10-K")]
    f = facts_of(rows)
    assert [x.value for _, x in sorted(f.line("Revenue", CONCEPTS["income"]["Revenue"], "quarterly").items())] == [10, 12, 14, 16]
    assert f.trailing("Revenue", "income").value == 52


def test_per_share_figures_from_before_and_after_a_split_add_up():
    # 10-for-1 between the third-quarter report and the annual report.
    rows = [fact("2025-01-01", "2025-09-30", 30.0, "2025-11-01"), fact("2025-01-01", "2025-12-31", 4.0, "2026-02-01", "10-K")]
    f = facts_of(rows, "USD/shares", "EarningsPerShareDiluted", split_factor_since=lambda d: 10 if d < date(2026, 1, 1) else 1)
    q = f.line("Diluted EPS", CONCEPTS["income"]["Diluted EPS"], "quarterly")
    assert q[date(2025, 12, 31)].value == pytest.approx(1.0)


def test_company_goes_by_the_name_it_had(http, net):
    net.on("submissions/CIK", {"name": "New Name", "formerNames": [{"name": "Old Name", "to": "2026-05-01T04:00:00.000Z"}]})
    assert Edgar(http, AsOf.parse("2026-03-03")).name(1) == "Old Name"
    assert Edgar(http, AsOf.parse("2026-06-03")).name(1) == "New Name"


def test_filing_document_is_refused_before_it_was_accepted(http, net):
    net.on("submissions/CIK", {"filings": {"recent": {
        "accessionNumber": ["0000000001-26-000001"], "acceptanceDateTime": ["2026-03-04T21:05:00.000Z"]}}})
    net.on("Archives/edgar", "<html>results</html>")
    url = "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/x.htm"
    assert Edgar(http, AsOf.parse("2026-03-03")).document(url) is None
    assert Edgar(http, AsOf.parse("2026-03-04")).document(url).text == "<html>results</html>"


def test_sec_contact_is_required_not_invented(http, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT")
    with pytest.raises(Exception, match="SEC_USER_AGENT"):
        Edgar(http, AsOf.parse("2026-03-03")).cik("AAPL")


# -- web ----------------------------------------------------------------------

def test_wayback_rejects_a_redirect_into_the_future(http, net):
    net.on("cdx", [["timestamp", "original"], ["20260301000000", "http://a.com/"]])
    net.on("/web/20260301000000id_", httpx.Response(302, headers={"location": "https://web.archive.org/web/20260901000000id_/http://a.com/"}))
    net.on("/web/20260901000000id_", "from the future")
    assert Wayback(http, AsOf.parse("2026-03-03")).fetch("http://a.com/") is None
    assert not any("20260901" in str(r.url) for r in net.requests)


def test_wayback_follows_a_redirect_to_another_page_from_before(http, net):
    def cdx(request):
        assert query(request)["to"] == "20260304045959"
        return [["timestamp", "original"], ["20260301000000", query(request)["url"]]]
    net.on("cdx", cdx)
    net.on(r"id_/http://a\.com", httpx.Response(301, headers={"location": "https://b.com/"}))
    net.on(r"id_/https://b\.com", "<html>moved</html>")
    page = Wayback(http, AsOf.parse("2026-03-03")).fetch("http://a.com/")
    assert page.body == b"<html>moved</html>" and page.captured == utc(2026, 3, 1)


def exa_result(**kw):
    return {"results": [{"title": "T", "url": "https://a.com/x", "publishedDate": "2026-02-01T00:00:00.000Z",
                         "snapshotAt": "2026-02-10T00:00:00.000Z", "highlights": ["Sales grew."], **kw}]}


@pytest.mark.parametrize("change,kept,snippet", [
    ({}, True, "Sales grew."),
    ({"publishedDate": "2026-03-04T12:00:00.000Z"}, False, None),
    ({"url": "https://a.com/2026/03/09/x"}, False, None),
    ({"title": "What happened on April 2, 2026"}, False, None),
    ({"snapshotAt": "2026-05-01T00:00:00.000Z"}, True, ""),
    ({"snapshotAt": None}, True, ""),
    ({"highlights": ["Updated April 29, 2026: sales fell."]}, True, ""),
    ({"publishedDate": None}, True, "Sales grew."),
    ({"publishedDate": None, "snapshotAt": None}, False, None),
])
def test_search_results_are_checked_again(http, net, monkeypatch, change, kept, snippet):
    monkeypatch.setenv("EXA_API_KEY", "k")
    net.on("api.exa.ai/search", exa_result(**change))
    net.on("gdeltproject", {"articles": []})
    hits = Web(http, AsOf.parse("2026-03-03")).search("sales", 5, None, "2026-12-31", None)
    assert [h.snippet for h in hits] == ([snippet] if kept else [])
    body = json.loads(net.requests[0].content)
    assert body["endPublishedDate"] == "2026-03-03"
    assert body["contents"]["snapshotAsOf"] == "2026-03-04T04:59:59.000Z"


def test_exa_page_without_an_old_enough_snapshot_is_refused(http, net):
    exa = Exa(http, AsOf.parse("2026-03-03"), "k")
    net.on("exa.ai/contents", {"results": [{"text": "new", "snapshotAt": "2026-06-01T00:00:00.000Z"}]})
    assert exa.fetch("https://a.com") is None


def test_google_uses_a_date_range_and_refuses_relative_dates(http, net, monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "k")
    net.on("serper.dev/search", {"organic": [
        {"title": "Old", "link": "https://a.com/1", "date": "Feb 3, 2026", "snippet": "fine"},
        {"title": "Relative", "link": "https://a.com/2", "date": "2 days ago", "snippet": "?"},
        {"title": "Undated", "link": "https://a.com/3", "snippet": "?"}]})
    web = Web(http, AsOf.parse("2026-03-03"))
    assert isinstance(web.engines[0], Google)
    assert [h.title for h in web.search("x", 5, "2026-01-01", None, None)] == ["Old"]
    assert json.loads(net.requests[0].content)["tbs"] == "cdr:1,cd_min:01/01/2026,cd_max:03/03/2026"


def test_next_engine_is_used_when_one_fails(http, net, monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "k")
    net.on("exa.ai", httpx.Response(402, text="no credits"))
    net.on("gdeltproject", {"articles": [{"title": "Fed holds", "url": "https://a.com/fed", "seendate": "20260302T120000Z"}]})
    assert [h.title for h in Web(http, AsOf.parse("2026-03-03")).search("fed", 5, None, None, None, news=True)] == ["Fed holds"]


# -- reference ----------------------------------------------------------------

def test_wikipedia_asks_for_the_revision_of_the_day(http, net):
    net.on("wikipedia.org", {"query": {"pages": [{"title": "Fed", "revisions": [{
        "timestamp": "2026-03-04T02:00:00Z",
        "slots": {"main": {"content": "{{Infobox bank|chair=[[Jerome Powell]]}}The '''Fed'''<ref>x</ref> is a bank."}}}]}]}})
    title, revised, text = Wikipedia(http, AsOf.parse("2026-03-03")).article("Fed")
    assert revised == "2026-03-03"  # 9 pm in New York, though already the 4th in UTC
    assert "chair: Jerome Powell" in text and "The Fed is a bank." in text
    assert query(net.requests[0])["rvstart"] == "2026-03-04T04:59:59Z"


def test_fred_requests_the_vintage(http, net):
    net.on("alfredgraph", lambda r: httpx.Response(200, text="observation_date,CPI_20260303\n2026-01-01,326.5\n2026-02-01,.\n"))
    assert Fred(http, AsOf.parse("2026-03-03")).series("CPI") == [(date(2026, 1, 1), 326.5)]
    assert "2026-03-03" in str(net.requests[0].url)


def test_local_day():
    assert local_day("2026-03-04T02:00:00Z") == "2026-03-03"
    assert local_day("2026-03-04T00:00:00.000Z") == "2026-03-04"  # midnight UTC means "that date"

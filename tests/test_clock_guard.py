from datetime import UTC, date, datetime

import pytest

from backdate.clock import AsOf
from backdate.guard import future_dates, unarchive, url_date

EOD = AsOf.parse("2026-03-03")
NOON = AsOf.parse("2026-03-03T12:00")


@pytest.mark.parametrize("value,eod,noon", [
    ("2026-03-02", True, True),
    ("2026-03-03", True, False),                     # date-only: could be later that day
    ("2026-03-03T00:00:00.000Z", True, False),       # midnight UTC is really date-only
    ("2026-03-03T16:59:00Z", True, True),            # 11:59 ET
    ("2026-03-03T17:01:00Z", True, False),           # 12:01 ET
    ("2026-03-04T04:59:00Z", True, False),           # still March 3 in New York
    ("2026-03-04T05:01:00Z", False, False),
    ("2026-03-04", False, False),
    ("2026-02", True, True),
    ("2026-03", False, False),
    ("2026", False, False),
    (None, False, False),
    ("yesterday", False, False),
])
def test_allows(value, eod, noon):
    assert EOD.allows(value) is eod
    assert NOON.allows(value) is noon


def test_last_full_day():
    assert EOD.last_full_day == date(2026, 3, 3)
    assert NOON.last_full_day == date(2026, 3, 2)


def test_future_dates():
    now = AsOf(datetime(2026, 12, 31, tzinfo=UTC))
    text = ("On March 3, 2026 X. Updated Apr. 7th, 2026. 5 June 2026; 2026-07-01T10:00; 8/9/2026. "
            "Notes due March 1, 2031. Filed February 2, 2026.")
    assert [d for d, _ in future_dates(text, EOD, now)] == [
        date(2026, 4, 7), date(2026, 6, 5), date(2026, 7, 1), date(2026, 8, 9)]


def test_url_date_and_unarchive():
    assert url_date("https://x.com/2026/03/05/nvidia-soars") == "2026-03-05"
    assert url_date("https://x.com/2026/3/nvidia") is None
    assert url_date("https://x.com/a-2026-model") is None
    assert unarchive('<a href="https://web.archive.org/web/20260301120000id_/https://a.com/b">') == '<a href="https://a.com/b">'

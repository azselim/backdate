"""The simulated clock. Every piece of data is admitted or refused by `AsOf.allows`.

The rule for imprecise dates is always the conservative one: a timestamp that only
names a day (or month, or year) is treated as the *last* instant of that period,
and a missing timestamp is refused.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
_END_OF_DAY = time(23, 59, 59)


def _end_of(d: date) -> datetime:
    return datetime.combine(d, _END_OF_DAY, NY)


def latest_instant(value: datetime | date | str | None) -> datetime | None:
    """The latest moment `value` could refer to, or None if it can't be understood."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, date):
        return _end_of(value)

    s = value.strip()
    if m := re.fullmatch(r"(\d{4})(?:-(\d{2}))?", s):
        year, month = int(m[1]), int(m[2] or 12)
        if not 1 <= month <= 12:
            return None
        return _end_of(date(year, month, calendar.monthrange(year, month)[1]))
    try:
        parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    # APIs routinely encode "some time that day" as midnight UTC.
    if parsed.time() == time(0) and (parsed.tzinfo is None or parsed.utcoffset() == timedelta(0)):
        return _end_of(parsed.date())
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def local_day(value: datetime | date | str) -> str:
    """The New York calendar day to show for a timestamp.

    Anything stamped in UTC during the New York evening would otherwise appear to come from tomorrow.
    """
    moment = latest_instant(value)
    if moment is None:
        raise ValueError(f"not a date: {value!r}")
    return moment.astimezone(NY).date().isoformat()


@dataclass(frozen=True)
class AsOf:
    instant: datetime

    @classmethod
    def parse(cls, value: str | date | datetime) -> AsOf:
        """A bare date means the end of that day in New York; naive times are New York time."""
        if isinstance(value, datetime):
            return cls(value if value.tzinfo else value.replace(tzinfo=NY))
        if isinstance(value, date):
            return cls(_end_of(value))
        s = value.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return cls(_end_of(date.fromisoformat(s)))
        parsed = datetime.fromisoformat(s)
        return cls(parsed if parsed.tzinfo else parsed.replace(tzinfo=NY))

    @classmethod
    def now(cls) -> AsOf:
        return cls(datetime.now(UTC))

    @property
    def local(self) -> datetime:
        return self.instant.astimezone(NY)

    @property
    def date(self) -> date:
        return self.local.date()

    @property
    def utc(self) -> datetime:
        return self.instant.astimezone(UTC)

    def allows(self, value: datetime | date | str | None) -> bool:
        moment = latest_instant(value)
        return moment is not None and moment <= self.instant

    @property
    def last_full_day(self) -> date:
        """Latest day whose date-only records are all admissible."""
        return self.date if self.allows(self.date) else self.date - timedelta(days=1)

    def describe(self) -> str:
        d = self.local
        return f"{d:%A}, {d:%B} {d.day}, {d.year}"

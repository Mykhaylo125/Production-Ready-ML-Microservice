"""Custom column types."""

from datetime import UTC, datetime

from sqlalchemy import DateTime, TypeDecorator
from sqlalchemy.engine import Dialect


class UTCDateTime(TypeDecorator[datetime]):
    """A DateTime that is stored as naive UTC (SQLite has no zone type) but always read as aware.

    Writes must be timezone-aware, so a local-time value can never be stored by accident; reads
    carry tzinfo=UTC, so application code never has to guess what a naive value means. The DDL is
    a plain DATETIME: the conversion is purely Python-side.
    """

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError(f"Naive datetime {value!r}: pass a timezone-aware one, e.g. UTC now")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        return None if value is None else value.replace(tzinfo=UTC)

"""Clock utility for consistent runtime and frozen test timestamps."""

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

_clock_override: Optional[datetime] = None


def get_current_datetime() -> datetime:
    """
    Return the current datetime (UTC), or the overridden frozen datetime if set.
    """
    if _clock_override is not None:
        return _clock_override
    return datetime.now(timezone.utc)


def get_current_date_str() -> str:
    """Return the current date formatted as 'Month Day, Year' (e.g. 'October 16, 2026')."""
    return get_current_datetime().strftime("%B %d, %Y")


def set_clock_override(dt: Optional[datetime]) -> None:
    """Set or clear a global clock override for offline tests."""
    global _clock_override
    _clock_override = dt


@contextmanager
def frozen_clock(dt: datetime):
    """Context manager for freezing the clock during tests."""
    global _clock_override
    prev = _clock_override
    try:
        _clock_override = dt
        yield
    finally:
        _clock_override = prev

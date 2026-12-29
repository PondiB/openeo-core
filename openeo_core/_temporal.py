"""Shared handling of openEO temporal extents."""

from __future__ import annotations

from typing import Any

import pandas as pd

from openeo_core.exceptions import TemporalExtentEmpty


def to_utc_naive(value: Any) -> pd.Timestamp:
    """Convert a date/time to a naive UTC timestamp (no offset means UTC)."""
    ts = pd.Timestamp(value)
    return ts if ts.tzinfo is None else ts.tz_convert("UTC").tz_localize(None)


def parse_temporal_extent(extent: Any) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Parse a left-closed ``[start, end)`` extent; ``None`` means unbounded.

    Raises
    ------
    TemporalExtentEmpty
        If the end is not later than the start.
    """
    start, end = (None if value is None else to_utc_naive(value) for value in extent)
    if start is not None and end is not None and end <= start:
        raise TemporalExtentEmpty(
            f"The temporal extent {tuple(extent)} is empty. "
            "The end is excluded, so it must be later than the start."
        )
    return start, end

"""Portable JSON values: undefined numerical metrics are null, never NaN/Infinity."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date
from numbers import Integral, Real
from typing import Any


def json_safe(value: Any) -> Any:
    """Recursively normalize values for strict JSON without mutating the input.

    Besides plain Python containers and numbers, this accepts what numerical code
    tends to hand over by accident: numpy scalars (including ``numpy.bool_``, which
    is neither ``bool`` nor a registered number), numpy arrays, pandas Series and
    Index objects, and dates/Timestamps. Non-finite numbers and ``NaT`` become
    ``None``; dates become ISO-8601 strings.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, date):  # also datetime and pandas.Timestamp
        # NaT is a datetime that is not equal to itself, like NaN.
        return value.isoformat() if value == value else None
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    # numpy scalars and arrays, pandas Series/Index: convert through Python objects.
    # Checked last so the builtin types above never take this path; the result is
    # always a builtin scalar or list, so the recursion terminates.
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        converted = tolist()
        if type(converted) is not type(value):
            return json_safe(converted)
    return value

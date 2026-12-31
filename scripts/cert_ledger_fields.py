"""Strict scalar validators shared by the cert ledger modules."""

from __future__ import annotations

import math
from typing import Any


def _opt_int(val: Any, field: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field}: expected integer or null, got {val!r}")
    return val


def _opt_num(val: Any, field: str) -> int | float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field}: expected number or null, got {val!r}")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"{field}: non-finite float {val!r}")
    return val


def _opt_str(val: Any, field: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{field}: expected string or null, got {val!r}")
    return val


def _opt_bool(val: Any, field: str) -> bool | None:
    if val is None:
        return None
    if not isinstance(val, bool):
        raise ValueError(f"{field}: expected boolean or null, got {val!r}")
    return val


def _opt_nonneg_int(val: Any, field: str) -> int | None:
    num = _opt_int(val, field)
    if num is not None and num < 0:
        raise ValueError(f"{field}: expected non-negative integer, got {num!r}")
    return num


def _opt_nonneg_num(val: Any, field: str) -> int | float | None:
    num = _opt_num(val, field)
    if num is not None and num < 0:
        raise ValueError(f"{field}: expected non-negative number, got {num!r}")
    return num


def _opt_pos_int(val: Any, field: str) -> int | None:
    num = _opt_int(val, field)
    if num is not None and num <= 0:
        raise ValueError(f"{field}: expected positive integer, got {num!r}")
    return num

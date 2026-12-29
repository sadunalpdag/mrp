"""Daily one-third trade NOTIONAL, based on the existing paper observer.

This module NEVER calls Binance, never sends orders and never changes trading
state itself. The executor alone commits one immutable size per Paris day.
"""
import json
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, ROUND_CEILING
from pathlib import Path
from zoneinfo import ZoneInfo

PARIS = ZoneInfo("Europe/Paris")
MAX_STALENESS_SECONDS = 600
MIN_USDT = Decimal("1")
MAX_USDT = Decimal("1000")


def decimal(value):
    try:
        num = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError("INVALID_EQUITY_NUMBER") from exc
    if not num.is_finite() or num <= 0:
        raise ValueError("INVALID_EQUITY_NUMBER")
    return num


def read_equity(path, now):
    """Return (equity, Paris_day, epoch_seconds) or None if not fresh.

    Strictly require observed equity to be recent. No balance extrapolation,
    no use of all-time high, and no setting a day from stale 23:59 data.
    """
    try:
        with Path(path).open("r", encoding="utf8") as handle:
            payload = json.load(handle)
        if payload.get("mode") != "PAPER_ONLY":
            return None
        sampled = datetime.fromisoformat(payload["sampled_at"])
        if sampled.tzinfo is None:
            return None
        observed_at = sampled.timestamp()
        if not 0 <= float(now) - observed_at <= MAX_STALENESS_SECONDS:
            return None
        eq = decimal(payload["last_equity"])
        return eq, datetime.fromtimestamp(observed_at, PARIS).date().isoformat(), observed_at
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def proportional_amount(previous_amount, previous_equity, current_equity):
    """Round the new entire-order budget to the nearest integer (HALF_UP).

    500 USDT x 1.03 = 515, x 0.97 = 485.
    Clamps to the executor's preexisting 1–1000 USDT entry budget range.
    """
    value = decimal(previous_amount) * decimal(current_equity) / decimal(previous_equity)
    integer = value.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return min(MAX_USDT, max(MIN_USDT, integer))


def one_third_amount(equity):
    """Entire new-order notional: ceil(fresh observed equity / 3) USDT.

    Never silently clamp a higher equity value to an unrelated order size.
    """
    value = (decimal(equity) / Decimal("3")).to_integral_value(rounding=ROUND_CEILING)
    if value < MIN_USDT:
        raise ValueError("EQUITY_THIRD_OUT_OF_BOUNDS")
    return value


def verified_budget_limit(amount, sizing):
    """Keep the old manual ceiling; authorize a larger saved budget only
    when it exactly matches a recorded one-third equity calculation."""
    value = decimal(amount)
    if value <= MAX_USDT:
        return MAX_USDT
    if not isinstance(sizing, dict):
        raise ValueError("UNVERIFIED_LARGE_AUTO_BUDGET")
    if (value != one_third_amount(sizing.get("baseline_equity"))
            or value != decimal(sizing.get("last_amount"))
            or not sizing.get("baseline_at")):
        raise ValueError("UNVERIFIED_LARGE_AUTO_BUDGET")
    return value


def previous_day_closing_equity(path, now):
    """Use the last observed equity from the previous Paris date.

    The hourly paper observer commonly records near 23:12. Only a sample
    in the final two hours of yesterday is eligible for the midnight roll.
    """
    try:
        with Path(path).open("r", encoding="utf8") as handle:
            payload = json.load(handle)
        if payload.get("mode") != "PAPER_ONLY":
            return None
        sampled = datetime.fromisoformat(payload["sampled_at"])
        if sampled.tzinfo is None:
            return None
        at = sampled.timestamp()
        today = datetime.fromtimestamp(now, PARIS).date()
        at_day = datetime.fromtimestamp(at, PARIS).date()
        from datetime import timedelta
        if at_day != today - timedelta(days=1):
            return None
        midnight = datetime.combine(today, datetime.min.time(), PARIS).timestamp()
        if not midnight - 7200 <= at < midnight or at > now:
            return None
        return decimal(payload["last_equity"]), at
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None

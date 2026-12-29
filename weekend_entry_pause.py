"""Shared weekly gate for new real Binance Futures orders.

No change to existing orders, close/TP requests or paper signals.
Türkiye local time: Friday 17:00 inclusive to Sunday 17:00 exclusive.
"""
from datetime import datetime
from zoneinfo import ZoneInfo
import time

WEEKEND_BLOCK_REASON = "WEEKEND_ENTRY_PAUSE"
_ZONE = ZoneInfo("Europe/Istanbul")

def entry_paused(now=None):
    local = datetime.fromtimestamp(time.time() if now is None else now, _ZONE)
    weekday, hour = local.weekday(), local.hour
    return (weekday == 4 and hour >= 17) or weekday == 5 or (weekday == 6 and hour < 17)

def _flag(value):
    return value is True or str(value).lower() == "true"

def opening_order(method, path, params):
    """True for a new exposure-increasing futures order, never a verified close."""
    if method.upper() != "POST" or path not in ("/fapi/v1/order", "/fapi/v1/algoOrder"):
        return False
    if _flag(params.get("reduceOnly")) or _flag(params.get("closePosition")):
        return False
    side = str(params.get("side", "")).upper()
    position = str(params.get("positionSide", "BOTH")).upper()
    if (side, position) in (("SELL", "LONG"), ("BUY", "SHORT")):
        return False
    return True

def request_paused(method, path, params, now=None):
    return opening_order(method, path, params) and entry_paused(now)

"""Bull Flag signal-only policy; no exchange calls or executor imports.

Default OFF. The owner must explicitly change the switch and deploy.
Only the immutable first observation of a new 15m Bull Flag can qualify.
"""
import math
import re
from decimal import Decimal

BULL_REAL_TRADING_ENABLED = 0
STRATEGY = "BULL_FLAG_15M_V1"
FRESH_SECONDS = 120
_SUBMITTER = None


def enabled():
    return type(BULL_REAL_TRADING_ENABLED) is int and BULL_REAL_TRADING_ENABLED == 1


def fraction(record, now):
    if not isinstance(record, dict) or record.get("strategy") != STRATEGY:
        return None
    if record.get("pattern") != "bull-flag" or record.get("tf") != "15m":
        return None
    ident = record.get("signal_id")
    if not isinstance(ident, str) or not re.fullmatch(r"bull:[0-9a-f]{32}", ident):
        return None
    from crash_policy import supported_symbol
    if not supported_symbol(record.get("symbol")):
        return None
    observed = record.get("created_at")
    if (type(observed) not in (int, float) or not math.isfinite(observed)
            or not 0 <= now - observed <= FRESH_SECONDS):
        return None
    status = record.get("initial_status")
    if status == "forming":
        return Decimal("0.5")
    pos = record.get("initial_position")
    if (status == "near" and type(pos) in (int, float) and math.isfinite(pos)
            and 0.80 <= pos <= 1):
        return Decimal("1")
    return None


def new_candidate(ident, symbol, kind, tf, status, position, observed_at):
    return {"strategy": STRATEGY, "signal_id": "bull:" + ident,
            "symbol": symbol, "pattern": kind, "tf": tf,
            "initial_status": status, "initial_position": position,
            "created_at": observed_at}


def set_submitter(callback):
    global _SUBMITTER
    _SUBMITTER = callback if enabled() else None


def offer(record, now):
    # No transport, order API or callback invocation when OFF.
    if not enabled() or fraction(record, now) is None or _SUBMITTER is None:
        return False
    return bool(_SUBMITTER(dict(record)))

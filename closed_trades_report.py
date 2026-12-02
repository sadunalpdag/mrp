"""Read-only report of persisted automatic trades. No broker calls."""
import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo

TITLE = "Kapanan İşlemler"
PARIS = ZoneInfo("Europe/Paris")
HEADERS = [
    "İşlem ID", "Coin", "Strateji", "Zaman dilimi", "Sinyal durumu",
    "Position", "Kapanış nedeni", "Giriş (Paris)", "Kapanış (Paris)",
    "Kapanış süresi (saat)", "TP süresi (saat)", "Giriş ort. fiyat",
    "TP hedef fiyat", "TP hedef %", "Gerçek TP ort. fiyat",
    "Kapanış doğrulaması", "Zaman kaynağı",
]
STRATEGIES = {
    "BULL_FLAG_15M_V1": ("Bull Flag", "15m"),
    "MORNING_STAR_1H_V1": ("Morning Star", "1h"),
}


def number(value):
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError, OverflowError):
        return None


def positive(value):
    n = number(value)
    return n if n is not None and n > 0 else None


def cell(value):
    return "" if value is None else value


def paris(ts):
    if ts is None:
        return ""
    try:
        return datetime.fromtimestamp(ts, PARIS).isoformat(timespec="seconds")
    except (ValueError, OverflowError, OSError):
        return ""


def build_rows(orders):
    result = []
    for sid, order in orders.items():
        if not isinstance(order, dict):
            continue
        phase = order.get("phase")
        if phase not in ("DONE", "CLOSED_EXTERNALLY") or positive(order.get("filled_qty")) is None:
            continue
        key = order.get("strategy")
        strategy, tf = STRATEGIES.get(key, (str(key) if key else "Crash Bounce", ""))
        marker = str(order.get("close_verification") or "")
        if phase == "DONE":
            reason, verified, time_source = "TP", "TP_FILLED", "Borsa TP dolum zamanı"
            closed = positive(order.get("tp_filled_at"))
        else:
            reason = ("Sabit kâr döngüsü (flat doğrulandı)"
                      if marker == "PROFIT_ONE_SHOT_LIVE_FLAT"
                      else "Harici kapanış / neden doğrulanmadı")
            verified, time_source = marker, "Pozisyonun sıfır olduğu doğrulama zamanı"
            closed = positive(order.get("flat_confirmed_at"))
        entry = positive(order.get("entry_filled_at"))
        hours = round((closed - entry) / 3600, 3) if entry and closed and closed >= entry else None
        target_pct = positive(order.get("risk_tp_pct"))
        result.append((closed or 0, str(sid), [
            str(sid), str(order.get("symbol") or ""), strategy, tf,
            order.get("initial_status") or "",
            cell(number(order.get("initial_position"))), reason, paris(entry), paris(closed),
            cell(hours), cell(hours if phase == "DONE" else None),
            cell(positive(order.get("entry_avg_price"))), cell(positive(order.get("tp"))),
            cell(target_pct * 100 if target_pct is not None else None),
            cell(positive(order.get("tp_avg_price")) if phase == "DONE" else None),
            verified, time_source if closed else "",
        ]))
    result.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [HEADERS] + [r[2] for r in result]


def report(executor):
    if executor is None:
        return None
    # Executor persists atomically via os.replace. Read a consistent snapshot.
    with open(executor.path, encoding="utf-8") as handle:
        state = json.load(handle)
    orders = state.get("orders")
    if not isinstance(orders, dict):
        raise ValueError("CLOSED_REPORT_INVALID_ORDERS")
    return build_rows(orders)

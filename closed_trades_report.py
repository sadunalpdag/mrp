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
    "Kapanış doğrulaması", "Zaman kaynağı", "İşlem durumu",
]
STRATEGIES = {
    "BULL_FLAG_15M_V1": ("Bull Flag", "15m"),
    "BULL_FLAG_1H_FORMING_V1": ("Bull Flag", "1h"),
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


def verified_fill(order):
    # Reconciliation can prove a filled BUY and flat position without storing
    # the historical quantity. Never treat a missing-order proof as a fill.
    return (positive(order.get("filled_qty")) is not None
            or (order.get("phase") == "CLOSED_EXTERNALLY"
                and order.get("filled_qty") in (None, "")
                and order.get("entry_reconcile_proof") == "LIVE_FLAT_AFTER_FILL"))


def record_untracked_profit_close(state, cycle, snap, now):
    """Report-only audit of a frozen position verified flat by the watcher."""
    cycle_id = str(cycle.get("cycle_id") or "")
    symbol, side = snap.get("symbol"), snap.get("position_side")
    started = positive(cycle_id)
    if not started or not symbol or not side:
        return
    started /= 1000
    for order in state.get("orders", {}).values():
        if (order.get("symbol") != symbol
                or order.get("position_side", "BOTH") != side
                or not verified_fill(order)):
            continue
        if order.get("phase") in ("PROTECTED", "TP_UNKNOWN"):
            return
        closed = positive(order.get("tp_filled_at") if order.get("phase") == "DONE"
                          else order.get("flat_confirmed_at"))
        if order.get("phase") in ("DONE", "CLOSED_EXTERNALLY") and closed and closed >= started:
            return
    key = "profit:" + cycle_id + ":" + symbol + ":" + side
    state.setdefault("profit_report_closures", {}).setdefault(key, {
        "symbol": symbol, "closed_at": now,
        "verification": "PROFIT_ONE_SHOT_LIVE_FLAT",
    })


def build_rows(orders, profit_closures=None):
    result = []
    for sid, order in orders.items():
        if not isinstance(order, dict):
            continue
        phase = order.get("phase")
        if phase not in ("DONE", "CLOSED_EXTERNALLY", "PROTECTED", "TP_UNKNOWN") or not verified_fill(order):
            continue
        key = order.get("strategy")
        strategy, tf = STRATEGIES.get(key, (str(key) if key else "Crash Bounce", ""))
        marker = str(order.get("close_verification") or "")
        if phase == "DONE":
            reason, verified, time_source = "TP", "TP_FILLED", "Borsa TP dolum zamanı"
            closed = positive(order.get("tp_filled_at"))
        elif phase == "CLOSED_EXTERNALLY":
            reason = ("Sabit kâr döngüsü (flat doğrulandı)"
                      if marker == "PROFIT_ONE_SHOT_LIVE_FLAT"
                      else "Harici kapanış / neden doğrulanmadı")
            verified, time_source = marker or str(order.get("entry_reconcile_proof") or ""), "Pozisyonun sıfır olduğu doğrulama zamanı"
            closed = positive(order.get("flat_confirmed_at"))
        else:
            reason, verified, time_source, closed = "", "", "", None
        status = {"DONE": "KAPANDI - TP", "CLOSED_EXTERNALLY": "KAPANDI",
                  "PROTECTED": "AÇIK - TP aktif", "TP_UNKNOWN": "AÇIK - TP doğrulanmadı"}[phase]
        entry = positive(order.get("entry_filled_at"))
        hours = round((closed - entry) / 3600, 3) if entry and closed and closed >= entry else None
        target_pct = positive(order.get("risk_tp_pct"))
        result.append((entry or closed or 0, str(sid), [
            str(sid), str(order.get("symbol") or ""), strategy, tf,
            order.get("initial_status") or "",
            cell(number(order.get("initial_position"))), reason, paris(entry), paris(closed),
            cell(hours), cell(hours if phase == "DONE" else None),
            cell(positive(order.get("entry_avg_price"))), cell(positive(order.get("tp"))),
            cell(target_pct * 100 if target_pct is not None else None),
            cell(positive(order.get("tp_avg_price")) if phase == "DONE" else None),
            verified, time_source if closed else "", status,
        ]))
    for sid, event in (profit_closures or {}).items():
        if not isinstance(event, dict) or event.get("verification") != "PROFIT_ONE_SHOT_LIVE_FLAT":
            continue
        closed = positive(event.get("closed_at"))
        if not closed or not event.get("symbol"):
            continue
        result.append((closed, str(sid), [
            str(sid), str(event["symbol"]), "Strateji doğrulanmadı", "", "", "",
            "Sabit kâr döngüsü (flat doğrulandı; bot kaydı yok)", "", paris(closed),
            "", "", "", "", "", "", event["verification"],
            "Pozisyonun sıfır olduğu doğrulama zamanı", "KAPANDI",
        ]))
    result.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [HEADERS] + [r[2] for r in result]


def merge_history(rows, old_rows):
    """Merge by trade ID, migrating the previous closed-only header in place."""
    # gspread can return a blank row (or padded blank cells) for a new tab.
    # Treat a wholly empty sheet as new, but do not overwrite unknown data.
    if old_rows and not any(str(value).strip() for row in old_rows for value in row):
        old_rows = []
    if old_rows:
        header = list(old_rows[0])
        while header and header[-1] == "":
            header.pop()
        if header not in (HEADERS, HEADERS[:-1]):
            raise ValueError("CLOSED_REPORT_HEADER_MISMATCH")
    known = {row[0] for row in rows[1:]}
    for old in old_rows[1:]:
        if not old or not old[0] or old[0] in known:
            continue
        row = list(old[:len(HEADERS)])
        row += [""] * (len(HEADERS) - len(row))
        if not row[-1]:
            row[-1] = "KAPANDI - TP" if row[6] == "TP" else (
                "KAPANDI" if row[6] else "BİLİNMİYOR - kayıt yok")
        elif row[-1].startswith("AÇIK"):
            # Never keep a stale open status if the source ledger lost the ID.
            row[-1] = "BİLİNMİYOR - kayıt yok"
        rows.append(row)
        known.add(row[0])
    rows[1:] = sorted(rows[1:], key=lambda row: (row[-1].startswith("AÇIK"), row[7] or row[8], row[0]), reverse=True)
    return rows


def report(executor):
    if executor is None:
        return None
    # Executor persists atomically via os.replace. Read a consistent snapshot.
    with open(executor.path, encoding="utf-8") as handle:
        state = json.load(handle)
    orders = state.get("orders")
    if not isinstance(orders, dict):
        raise ValueError("CLOSED_REPORT_INVALID_ORDERS")
    return build_rows(orders, state.get("profit_report_closures"))

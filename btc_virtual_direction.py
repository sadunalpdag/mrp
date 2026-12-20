"""BOT_STATUS K16:N16 applied to five consecutive CLOSED BTC spot 15m bars."""
from datetime import datetime, timezone, timedelta
from math import isfinite
import btc_flag_context as feed

STEP = feed.STEP
MISSING = "VERİ YOK"
HISTORY = ["Sanal yön", "Bull / 4", "Bear / 4", "Örüntü", "Son kapanış", "Kaynak"]
SIGNAL = ["BTC 15 dk (TSİ)", "BTC ST / ST MA", "BTC sanal yön", "Bull / 4",
          "Bear / 4", "BTC örüntü", "BTC son kapanış", "Yön kaynağı"]
TR = timezone(timedelta(hours=3))
FMT = "%Y-%m-%d %H:%M"


def score(st, ma, prices):
    """Same tests and strict inequalities as the dashboard. Never infer a missing vote."""
    if (st not in ("BUY", "SELL") or ma not in ("BUY", "SELL")
            or len(prices) != 5 or not all(type(p) in (int, float) and isfinite(p) and p > 0 for p in prices)):
        return None
    k, l, m, n, close = prices
    near = abs(l - n) * 500 <= l
    bottom = k > l and m > l and m > n and close > n and near
    top = k < l and m < l and m < n and close < n and near
    bull = sum((st == "BUY", ma == "BUY", close > n, bottom))
    bear = sum((st == "SELL", ma == "SELL", close < n, top))
    return dict(st=st, ma=ma, bull=bull, bear=bear,
                direction="Bekle" if abs(bull-bear) < 2 else ("Yukarı" if bull > bear else "Aşağı"),
                pattern="İkili dip adayı" if bottom else "İkili tepe adayı" if top else "Belirsiz",
                change="Arttı" if close > n else "Düştü" if close < n else "Aynı")


def at(ms, *, wait=False):
    """A single immutable snapshot. Only observers may wait for the candle worker."""
    t = int(ms) // STEP * STEP
    if wait:
        feed.direction(t)
    snap = feed._snapshot
    if not snap or snap[0] != t:
        return None
    try:
        result = score(snap[1], snap[2], [snap[3][t-i*STEP][17] for i in range(4, -1, -1)])
    except (IndexError, KeyError, TypeError, ValueError, OverflowError):
        return None
    if result:
        result["close_ms"] = t
    return result


def signal_values(result):
    if not result:
        return ["", "", MISSING, "", "", "", "", ""]
    stamp = datetime.fromtimestamp(result["close_ms"]/1000, TR).strftime(FMT)
    return [stamp, result["st"] + "/" + result["ma"], result["direction"],
            result["bull"], result["bear"], result["pattern"], result["change"],
            result.get("source", "Sinyal anı")]


def replay(book):
    """Reconstruct historical paper labels separately from original observations."""
    try:
        rows = book.worksheet("BTCUSDT 15 dk").get("A2:D1001", value_render_option="UNFORMATTED_VALUE")
        out = {}
        for row, values in zip(rows, history_values(rows, len(rows))):
            if values[0] == MISSING:
                continue
            t = int(datetime.strptime(row[0], FMT).replace(tzinfo=TR).timestamp()*1000)
            out[t] = dict(st=row[2].split()[-1], ma=row[3].split()[-1], close_ms=t,
                          direction=values[0], bull=values[1], bear=values[2], pattern=values[3],
                          change=values[4], source="Geçmişten hesaplandı")
        return out
    except Exception as exc:
        print("[BTC DIRECTION] replay unavailable",type(exc).__name__,flush=True)
        return {}


def history_values(rows, count):
    # Newest-first A:G. Old data is reconstructed, never presented as a recorded alert.
    result = []
    for i in range(count):
        window = rows[i:i+5]
        decision = None
        try:
            stamps = [datetime.strptime(r[0], FMT) for r in window]
            if len(stamps) == 5 and all(a-b == timedelta(minutes=15) for a,b in zip(stamps, stamps[1:])):
                st, ma = (x.split()[-1] for x in window[0][2:4])
                decision = score(st, ma, [r[1] for r in reversed(window)])
        except (TypeError, IndexError, AttributeError, ValueError, OverflowError):
            pass
        if decision:
            result.append([decision[k] for k in ("direction","bull","bear","pattern","change")] +
                          ["Kapanıştan hesaplandı" if i else "Son kapanış"])
        else:
            result.append([MISSING, "", "", "", "", "Eksik mum"])
    return result

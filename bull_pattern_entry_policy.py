"""Legacy formations require BTC 15m double BUY; Morning Star 1H also permits BUY/BUY or SELL/BUY with Bekle."""
import btc_virtual_direction as virtual
import formation_filters_v2 as v2
import time
import math
import re
import queue
import threading
from decimal import Decimal
from datetime import datetime, timezone, timedelta

BYBIT25 = "BYBIT_ST25_15M_V1"
BYBIT25_ENABLED = False
BYBIT25_RULES = {'15m':(900,5), '1h':(3600,3), '4h':(14400,2)}
LIVE_BULL_PATTERNS = ("bull-flag", "bull-pennant")
BULL_REAL_TRADING_ENABLED = 0
STRATEGY = "BULL_FLAG_15M_V1"
BULL_1H_REAL_TRADING_ENABLED = 0
BULL_1H_STRATEGY = "BULL_FLAG_1H_FORMING_V1"
MORNING_STAR_REAL_TRADING_ENABLED = 0
MORNING_STAR_STRATEGY = "MORNING_STAR_1H_V1"
MORNING_STAR_15M_STRATEGY = "MORNING_STAR_15M_24H_V1"
MORNING_STAR_15M_REAL_TRADING_ENABLED = 0
MORNING_STAR_15M_TR = timezone(timedelta(hours=3))
BULL_BOUNCE_STRATEGY = "BULL_BOUNCE_LIVE_V1"
BULL_BOUNCE_REAL_TRADING_ENABLED = True
# Keep the historical research filter available; no new real Hammer entries.
HAMMER_REAL_TRADING_ENABLED = False
FRESH_SECONDS = 120
_SUBMITTER = None


# Informational only: no exchange queries or dependency on order acceptance.
_NOTICE_QUEUE = queue.Queue(maxsize=128)
_NOTICE_LOCK = threading.Lock()
_NOTICE_THREAD = None


def format_limit_prices(reference):
    try:
        price = Decimal(str(reference))
        if not price.is_finite() or price <= 0:
            raise ValueError("invalid reference")
    except (ArithmeticError, TypeError, ValueError):
        return "Sinyal fiyatı: —\n%0,5 altı alış: hesaplanamadı (fiyat yok)"
    def fmt(value):
        s = format(value, "f")
        return s.rstrip("0").rstrip(".") if "." in s else s
    return ("Sinyal fiyatı: " + fmt(price) +
            "\n%0,5 altı alış: " + fmt(price * Decimal("0.995")) +
            "\nHesaplanan seviye; gerçek emir fiyatı borsa adımına yuvarlanır.")


def limit_signal_message(symbol, pattern, tf, reference, queued):
    status = ("Aday emir kuyruğuna alındı; dolum teyidi değil." if queued is True
              else "Otomatik kuyruk onayı yok; fiyat bilgi amaçlı.")
    return ("🔔 %s | %s | %s\n%s\n%s" %
            (symbol, pattern, tf, format_limit_prices(reference), status))


def _notice_worker():
    while True:
        message = _NOTICE_QUEUE.get()
        try:
            from bull_flag_paper import _telegram
            _telegram(message)
        except Exception as exc:
            print("[BULL LIMIT NOTICE ERR] " + type(exc).__name__, flush=True)
        finally:
            _NOTICE_QUEUE.task_done()


def notify_limit_signal(symbol, pattern, tf, reference, queued):
    # Keep the scanner and live submit path independent of Telegram latency.
    global _NOTICE_THREAD
    with _NOTICE_LOCK:
        if _NOTICE_THREAD is None or not _NOTICE_THREAD.is_alive():
            _NOTICE_THREAD = threading.Thread(target=_notice_worker,
                                               name="bull-limit-telegram", daemon=True)
            _NOTICE_THREAD.start()
    try:
        _NOTICE_QUEUE.put_nowait(limit_signal_message(symbol, pattern, tf, reference, queued))
    except queue.Full:
        print("[BULL LIMIT NOTICE] queue full; notification skipped", flush=True)


def enabled():
    return type(BULL_REAL_TRADING_ENABLED) is int and BULL_REAL_TRADING_ENABLED == 1


def strategy_enabled(record):
    strategy = record.get("strategy") if isinstance(record, dict) else None
    if strategy == BULL_BOUNCE_STRATEGY:
        return BULL_BOUNCE_REAL_TRADING_ENABLED is True
    if strategy == v2.VERSION:
        group = v2.group(record.get("pattern"))
        return group == "Bull" or (group == "Hammer" and HAMMER_REAL_TRADING_ENABLED is True)
    if strategy == BYBIT25:
        return BYBIT25_ENABLED is True
    if strategy == BULL_1H_STRATEGY:
        return (type(BULL_1H_REAL_TRADING_ENABLED) is int
                and BULL_1H_REAL_TRADING_ENABLED == 1)
    if strategy == MORNING_STAR_15M_STRATEGY:
        return MORNING_STAR_15M_REAL_TRADING_ENABLED == 1
    if strategy == MORNING_STAR_STRATEGY:
        return (type(MORNING_STAR_REAL_TRADING_ENABLED) is int
                and MORNING_STAR_REAL_TRADING_ENABLED == 1)
    return strategy == STRATEGY and enabled()


def any_enabled():
    return True  # V2 long formation submitter remains available


def morning_candidate(ident, symbol, tf, name, observed_at, anchor_at):
    return {"strategy": MORNING_STAR_15M_STRATEGY if tf=="15m" else MORNING_STAR_STRATEGY, "signal_id": "morning:" + ident,
            "symbol": symbol, "pattern": name, "tf": tf,
            "initial_status": "confirmed", "initial_position": None,
            "created_at": observed_at, "anchor_at": anchor_at}


def morning_fraction(record, now):
    if (record.get("pattern") != "Morning Star" or record.get("tf") != "1h"
            or record.get("initial_status") != "confirmed"
            or not isinstance(record.get("signal_id"), str)
            or not re.fullmatch(r"morning:[0-9a-f]{24}", record["signal_id"])):
        return None
    from crash_policy import supported_symbol
    if not supported_symbol(record.get("symbol")):
        return None
    observed, anchor = record.get("created_at"), record.get("anchor_at")
    if any(type(x) not in (int, float) or not math.isfinite(x)
           for x in (now, observed, anchor)):
        return None
    if not 0 <= now - observed <= FRESH_SECONDS or not 0 <= observed - anchor <= 4500:
        return None
    return Decimal("1")


def morning15_fraction(record, now):
    # 24h historical TP cohort, not a timed forced exit or delayed order.
    if (record.get("pattern")!="Morning Star" or record.get("tf")!="15m"
            or record.get("initial_status")!="confirmed"
            or not re.fullmatch(r"morning:[0-9a-f]{24}",str(record.get("signal_id")))):
        return None
    from crash_policy import supported_symbol
    if not supported_symbol(record.get("symbol")):
        return None
    observed,anchor=record.get("created_at"),record.get("anchor_at")
    if any(type(t) not in (int,float) or not math.isfinite(t) for t in (now,observed,anchor)):
        return None
    if not 0<=now-observed<=FRESH_SECONDS or not 0<=observed-anchor<=1200:
        return None
    if not all(16<=datetime.fromtimestamp(t,MORNING_STAR_15M_TR).hour<20 for t in (observed,now)):
        return None
    if record.get("btc_signal_bar")!=int(observed//900)*900000:
        return None
    return Decimal("1")


def hourly_candidate(ident, symbol, kind, tf, status, position, observed_at):
    return {"strategy": BULL_1H_STRATEGY, "signal_id": "bull1h:" + ident,
            "symbol": symbol, "pattern": kind, "tf": tf,
            "initial_status": status, "initial_position": position,
            "created_at": observed_at}


def hourly_fraction(record, now):
    if (record.get("pattern") not in LIVE_BULL_PATTERNS or record.get("tf") != "1h"
            or record.get("initial_status") != "forming"):
        return None
    ident, pos, observed = (record.get("signal_id"), record.get("initial_position"),
                            record.get("created_at"))
    if not isinstance(ident, str) or not re.fullmatch(r"bull1h:[0-9a-f]{32}", ident):
        return None
    from crash_policy import supported_symbol
    if not supported_symbol(record.get("symbol")):
        return None
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (now, observed, pos)):
        return None
    if not 0 <= now - observed <= FRESH_SECONDS or not 0.20 <= pos <= 0.79:
        return None
    # Match the existing FORMING sizing tier; not full-size NEAR.
    return Decimal("0.5")


def _btc_block(record):
    # Local, non-blocking. Never carry a rejected signal into a later bar.
    now_ms = int(time.time() * 1000)
    decision = virtual.at(now_ms)
    if not decision:
        return "BTC_ST15_DIRECTION_MISSING"
    if isinstance(record,dict) and record.get("strategy")==MORNING_STAR_15M_STRATEGY:
        if decision.get("direction")!="Bekle" or (decision.get("st"),decision.get("ma")) not in (("BUY","BUY"),("SELL","SELL")):
            return "MORNING15_BTC_RULE"
        if record.get("btc_signal_bar")!=decision.get("close_ms"):
            return "BTC_ST15_SIGNAL_BAR_CHANGED"
        if morning15_fraction(record,now_ms/1000) is None:
            return "MORNING15_TIME_OR_FRESHNESS"
        return None
    morning=(isinstance(record,dict) and record.get("strategy")==MORNING_STAR_STRATEGY
             and record.get("pattern")=="Morning Star" and record.get("tf")=="1h"
             and record.get("initial_status")=="confirmed")
    morning_sell_buy_wait=(morning and decision["st"]=="SELL" and
                           decision["ma"]=="BUY" and decision["direction"]=="Bekle")
    if (decision["st"] != "BUY" or decision["ma"] != "BUY") and not morning_sell_buy_wait:
        return "BTC_ST15_DOUBLE_BUY_REQUIRED"
    if decision["direction"] == "Bekle" and not morning:
        return "BTC_ST15_BEKLE"
    if decision["direction"] not in (("Yukarı","Bekle") if morning else ("Yukarı",)):
        return "BTC_ST15_NOT_UP"
    if isinstance(record, dict) and record.get("btc_signal_bar", decision["close_ms"]) != decision["close_ms"]:
        return "BTC_ST15_SIGNAL_BAR_CHANGED"
    return None


def bounce_candidate(rec, opening, observed_ms):
    return {"strategy": BULL_BOUNCE_STRATEGY, "signal_id": "bullbounce:" + rec["id"],
            "symbol": rec["symbol"], "pattern": "Bull Bounce", "tf": "15m",
            "initial_status": "confirmed", "initial_position": None,
            "created_at": rec["next_ms"]/1000, "open_ms": rec["next_ms"],
            "observed_ms": observed_ms, "detected_ms": rec["detected_ms"],
            "confirmation_ms": rec["confirmation_ms"], "setup_ms": rec["setup_ms"],
            "opening": opening, "pullback_low": rec["pullback_low"],
            "impulse_high": rec["impulse_high"], "gain_pct": rec["gain_pct"], "rvol": rec["rvol"]}


def bounce_fraction(record, now):
    from crash_policy import supported_symbol
    if (not strategy_enabled(record) or record.get("pattern") != "Bull Bounce"
            or record.get("tf") != "15m" or record.get("initial_status") != "confirmed"
            or not supported_symbol(record.get("symbol"))):
        return None
    keys = ("open_ms","observed_ms","detected_ms","confirmation_ms","setup_ms")
    if any(type(record.get(k)) is not int for k in keys):
        return None
    o, seen, detected, confirmed, setup = (record[k] for k in keys)
    if (o != (detected//300000+1)*300000 or not setup < confirmed <= detected < o
            or not 0 <= detected-confirmed <= 90000
            or not o <= seen <= int(now*1000) or not 0 <= now-o/1000 <= FRESH_SECONDS
            or record.get("created_at") != o/1000
            or record.get("signal_id") != f"bullbounce:{record['symbol']}-{setup}"):
        return None
    opening, low, high, gain, rvol = (record.get(k) for k in ("opening","pullback_low","impulse_high","gain_pct","rvol"))
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in (opening,low,high,gain,rvol)):
        return None
    if not (0 < low < high and opening > low and 10 <= gain <= 20 and rvol >= 5):
        return None
    return Decimal("1")


def fraction(record, now):
    if isinstance(record,dict) and record.get("strategy")==BULL_BOUNCE_STRATEGY:
        return bounce_fraction(record,now)
    # The executor calls this again immediately before broker.buy.
    if isinstance(record, dict) and record.get("strategy") in (MORNING_STAR_STRATEGY, MORNING_STAR_15M_STRATEGY) and not strategy_enabled(record):
        return None
    if isinstance(record,dict) and record.get('strategy') == BYBIT25:
        tf = record.get('tf')
        if not isinstance(tf,str) or tf not in BYBIT25_RULES:
            return None
        seconds, divisor = BYBIT25_RULES[tf]
        t = record.get('created_at')
        s = record.get('symbol')
        if (not strategy_enabled(record) or type(t) is not int or t%seconds or not 0 <= now-t <= 120
                or not isinstance(s,str) or not re.fullmatch(r'[A-Z0-9]{1,30}USDT',s)
                or record.get('signal_id') != f'st25:{t}:{s}'
                or record.get('initial_status')!='SELL_TO_BUY'
                or record.get('source')!='Bybit' or record.get('initial_position')!=1/divisor):
            return None
        return Decimal(1)/divisor
    if isinstance(record,dict) and record.get("strategy")==v2.VERSION:
        if not strategy_enabled(record):
            return None
        return v2.fraction(record,now,virtual.at(int(now*1000)))
    if _btc_block(record):
        return None
    return _formation_fraction(record, now)


def _formation_fraction(record, now):
    if isinstance(record, dict) and record.get("strategy") == BULL_1H_STRATEGY:
        return hourly_fraction(record, now)
    if isinstance(record,dict) and record.get("strategy")==MORNING_STAR_15M_STRATEGY:
        return morning15_fraction(record,now)
    if isinstance(record, dict) and record.get("strategy") == MORNING_STAR_STRATEGY:
        return morning_fraction(record, now)
    if not isinstance(record, dict) or record.get("strategy") != STRATEGY:
        return None
    if record.get("pattern") not in LIVE_BULL_PATTERNS or record.get("tf") != "15m":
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
    _SUBMITTER = callback if any_enabled() else None
    print("[FORMATION AUTO SUBMITTER] btc_st15=STRATEGY_SPECIFIC_V2 connected=%s" % (_SUBMITTER is not None), flush=True)


def _offer_log(record, now, result, detail=""):
    """Read-only diagnostic: no exchange call, state change or retry."""
    fields = record if isinstance(record, dict) else {}
    created = fields.get("created_at")
    age = now - created if type(now) in (int, float) and type(created) in (int, float) else None
    print("[FORMATION AUTO OFFER] symbol=%r strategy=%r tf=%r pattern=%r "
          "status=%r position=%r signal_id=%r age_s=%r result=%s detail=%s" %
          (fields.get("symbol"), fields.get("strategy"), fields.get("tf"),
           fields.get("pattern"), fields.get("initial_status"),
           fields.get("initial_position"), fields.get("signal_id"), age, result, detail),
          flush=True)


def offer(record, now):
    # No transport, order API or callback invocation when OFF.
    if not strategy_enabled(record):
        _offer_log(record, now, "REJECTED", "STRATEGY_DISABLED")
        return False
    blocked = None if record.get("strategy") in (v2.VERSION, BULL_BOUNCE_STRATEGY) else _btc_block(record)
    if blocked:
        _offer_log(record, now, "REJECTED", blocked)
        return False
    size = fraction(record, now)
    if size is None:
        _offer_log(record, now, "REJECTED", "POLICY_FILTER")
        return False
    if _SUBMITTER is None:
        _offer_log(record, now, "REJECTED", "NO_SUBMITTER")
        return False
    _offer_log(record, now, "FILTER_PASSED", "fraction=" + str(size))
    try:
        accepted = bool(_SUBMITTER(dict(record)))
    except Exception as exc:
        _offer_log(record, now, "SUBMIT_ERROR", type(exc).__name__)
        raise
    _offer_log(record, now, "QUEUED" if accepted else "REJECTED",
               "QUEUE_ACCEPTED" if accepted else "SUBMITTER_REJECTED")
    return accepted

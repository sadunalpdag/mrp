"""Bybit-native 15m/1h formation boards. No order or CoinBeacon API calls.

Opt-in via FORMATION_DETECTOR_SOURCE=BYBIT. One shared scan of closed 15m
candles per quarter hour, used by both workers. Algorithm is intentionally
versioned; it is not CoinBeacon's proprietary detector.
"""
import math
import os
import re
import threading
import time
import logging

LOG = logging.getLogger(__name__)
STEP = 900_000
FRAMES = ("15m", "1h")
VERSION = "BYBIT_LOCAL_V1"
BASE = "https://api.bybit.com"
_lock = threading.Lock()
_snapshot = None
_universe = None
_universe_at = 0
_next_request = 0.0
_cooldown = 0.0


def enabled(tf):
    return tf in FRAMES and os.getenv("FORMATION_DETECTOR_SOURCE", "").upper() == "BYBIT"


def live_enabled():
    return os.getenv("BYBIT_FORMATIONS_LIVE_ENABLED", "0") == "1"


def _get(path, params):
    """Serial, paced public requests. The shared lock serializes both workers."""
    global _next_request, _cooldown
    import requests
    if time.monotonic() < _cooldown:
        raise RuntimeError("BYBIT_COOLDOWN")
    time.sleep(max(0, _next_request - time.monotonic()))
    _next_request = time.monotonic() + 0.5
    with requests.get(BASE + path, params=params, timeout=(3, 5), allow_redirects=False) as r:
        if r.status_code in (403, 429):
            _cooldown = time.monotonic() + 600
            raise RuntimeError("BYBIT_HTTP_LIMIT")
        r.raise_for_status()
        d = r.json()
    if not isinstance(d, dict) or d.get("retCode") != 0:
        if isinstance(d, dict) and d.get("retCode") == 10006:
            _cooldown = time.monotonic() + 600
            raise RuntimeError("BYBIT_API_LIMIT")
        raise ValueError("BYBIT_RESPONSE")
    if not isinstance(d.get("result"), dict):
        raise ValueError("BYBIT_RESULT")
    return d["result"]


def _symbols():
    """Only currently trading USDT perpetuals present on BOTH exchanges."""
    global _universe, _universe_at
    if _universe is not None and time.time() - _universe_at < 6*3600:
        return _universe
    import requests
    from crash_rest_budget import BUDGET, estimated_weight
    path = "/fapi/v1/exchangeInfo"
    BUDGET.reserve("paper", estimated_weight(path, {}, "GET"), endpoint="GET:"+path)
    with requests.get("https://fapi.binance.com"+path, timeout=(3, 8), allow_redirects=False) as r:
        BUDGET.observe(r.headers, r.status_code, r.headers.get("Retry-After", 0))
        r.raise_for_status()
        b = r.json()
    valid = {x["symbol"] for x in b.get("symbols", [])
             if x.get("status") == "TRADING" and x.get("contractType") == "PERPETUAL"
             and x.get("quoteAsset") == "USDT"
             and re.fullmatch(r"[A-Z0-9]{2,30}USDT", x.get("symbol", ""))}
    bybit = set()
    cursor = ""
    seen = set()
    for _ in range(10):
        params = {"category": "linear", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        result = _get("/v5/market/instruments-info", params)
        if result.get("category") != "linear" or not isinstance(result.get("list"), list):
            raise ValueError("BYBIT_UNIVERSE")
        bybit.update(x["symbol"] for x in result["list"] if x.get("status") == "Trading"
                     and x.get("contractType") == "LinearPerpetual" and x.get("quoteCoin") == "USDT")
        cursor = result.get("nextPageCursor")
        if not cursor:
            break
        if cursor in seen:
            raise ValueError("BYBIT_CURSOR_LOOP")
        seen.add(cursor)
    else:
        raise ValueError("BYBIT_CURSOR_CAP")
    result = tuple(sorted(valid & bybit))
    if not result:
        raise ValueError("EMPTY_SHARED_MARKET")
    _universe, _universe_at = result, time.time()
    return result


def parse_bars(result, symbol, cutoff):
    if result.get("category") != "linear" or result.get("symbol") != symbol:
        raise ValueError("BYBIT_WRONG_MARKET")
    bars = {}
    for raw in result.get("list", []):
        try:
            t = int(raw[0])
            o,h,l,c,v = map(float, raw[1:6])
        except (ValueError, TypeError, IndexError):
            continue
        if t % STEP or t + STEP > cutoff or not all(math.isfinite(x) for x in (o,h,l,c,v)):
            continue
        if min(o,h,l,c) <= 0 or v < 0 or h < max(o,c,l) or l > min(o,c):
            continue
        bars[t] = [t,o,h,l,c,v]
    # Accept only the contiguous suffix ending exactly at the last closed bar.
    out = []
    t = cutoff - STEP
    while t in bars:
        out.append(bars[t])
        t -= STEP
    return list(reversed(out))


def aggregate_hour(bars, cutoff):
    groups = {}
    for b in bars:
        start = b[0] // (4*STEP) * (4*STEP)
        if start + 4*STEP <= cutoff:
            groups.setdefault(start, []).append(b)
    return [[t,g[0][1],max(b[2] for b in g),min(b[3] for b in g),g[-1][4],sum(b[5] for b in g)]
            for t,g in sorted(groups.items()) if [b[0] for b in g] == list(range(t,t+4*STEP,STEP))]


def _slope(values):
    n = len(values)
    mean = (n-1)/2
    return sum((i-mean)*v for i,v in enumerate(values))/sum((i-mean)**2 for i in range(n))


def detect_flag(bars, price):
    """Pole followed by compact retracement. Position uses the consolidation channel."""
    if len(bars) < 14:
        return None
    best = None
    for length in range(3, 9):
        cons = bars[-length:]
        highest, lowest = max(b[2] for b in cons), min(b[3] for b in cons)
        width = highest-lowest
        if width <= 0 or not lowest <= price <= highest:
            continue
        for pole_len in range(3, 7):
            pole = bars[-length-pole_len:-length]
            if len(pole) != pole_len:
                continue
            gain = pole[-1][4] / pole[0][1] - 1
            high, low = max(b[2] for b in pole), min(b[3] for b in pole)
            span = high-low
            if (gain < .02 or span <= 0 or sum(b[4] > b[1] for b in pole) < pole_len-1
                    or high < highest or not .1 <= (high-lowest)/span <= .65
                    or width > .6*span):
                continue
            hi_slope, lo_slope = _slope([b[2] for b in cons]), _slope([b[3] for b in cons])
            tolerance = width/max(length-1, 1)*.25
            kind = "bull-flag"
            if hi_slope < -tolerance and lo_slope > tolerance:
                kind = "bull-pennant"
            elif hi_slope > tolerance or lo_slope > tolerance or abs(hi_slope-lo_slope) > width/max(length-1,1):
                continue
            position = (price-lowest)/width
            status = "near" if position >= .8 else "forming"
            item = {"type":kind, "status":status, "lower":lowest, "upper":highest,
                    "flag":{"position":position, "poleStart":{"time":pole[0][0]},
                            "poleEnd":{"time":pole[-1][0]}}, "detector":VERSION}
            # Deterministic rank favors a large measured impulse and stable anchor.
            score = (gain, -pole[0][0], -length)
            if best is None or score > best[0]:
                best = (score, item)
    return best[1] if best else None


def detect_candles(bars, width):
    """Closed-candle bullish reversal definitions; no future candles used."""
    if len(bars) < 6:
        return []
    def body(b):
        return abs(b[4]-b[1])
    def span(b):
        return b[2]-b[3]
    def declining(seq):
        return seq[-1][4] < seq[0][4] and sum(a[4]>b[4] for a,b in zip(seq,seq[1:])) >= 2
    out=[]
    c = bars[-1]
    if (declining(bars[-4:-1]) and span(c)>0 and 0<body(c)<=.35*span(c)
            and min(c[1],c[4])-c[3]>=2*body(c)
            and c[2]-max(c[1],c[4])<=body(c)):
        out.append("Hammer")
    a,b,c = bars[-3:]
    if (declining(bars[-6:-3]) and span(a)>0 and a[4]<a[1]
            and body(a)>=.5*span(a) and body(b)<=.5*body(a)
            and c[4]>c[1] and body(c)>=.5*body(a) and c[4]>=(a[1]+a[4])/2
            and min(b[1],b[4])<=a[4]):
        out.append("Morning Star")
    return [{"name":name,"direction":"bull","state":"complete",
             "completedAt":bars[-1][0]+width-1,"detector":VERSION} for name in out]


def _compute(cutoff):
    boards = {(kind, tf): [] for kind in ("patterns","candlesticks") for tf in FRAMES}
    symbols, scanned = _symbols(), 0
    for symbol in symbols:
        if time.time()*1000 >= cutoff+STEP or time.monotonic() < _cooldown:
            break
        try:
            result = _get("/v5/market/kline", {"category":"linear","symbol":symbol,
                        "interval":"15","end":cutoff-1,"limit":160})
            bars = parse_bars(result,symbol,cutoff)
            if len(bars)<24:
                continue
            scanned += 1
            for tf, series, width in (("15m",bars,STEP),("1h",aggregate_hour(bars,cutoff),4*STEP)):
                if not series or series[-1][0]+width != cutoff//width*width:
                    continue
                row = {"exchange":"bybit-futures","symbol":symbol,"tf":tf,
                       "price":bars[-1][4],"source":VERSION}
                item = detect_flag(series, bars[-1][4])
                if item:
                    flag = item["flag"]
                    ident = "%s:%s:%s" % (VERSION,flag["poleStart"]["time"],flag["poleEnd"]["time"])
                    boards["patterns",tf].append(dict(row,id=ident,item=item))
                for candle in detect_candles(series,width):
                    boards["candlesticks",tf].append(dict(row,item=candle))
        except Exception as exc:
            LOG.warning("[BYBIT DETECTOR SKIP] %s error=%s",symbol,type(exc).__name__)
    LOG.info("[BYBIT DETECTOR SCAN] scanned=%d universe=%d cutoff=%d",scanned,len(symbols),cutoff)
    return boards


def board(kind,tf):
    """Both scan workers share a single snapshot; never reuse an expired one."""
    global _snapshot
    if not enabled(tf) or kind not in ("patterns","candlesticks"):
        raise ValueError("BYBIT_BOARD_DISABLED")
    with _lock:
        cutoff = int(time.time()*1000)//STEP*STEP
        if _snapshot is None or _snapshot[0] != cutoff:
            # Cache even an empty / failed cycle to prevent a duplicate burst.
            _snapshot = (cutoff,{})
            data = _compute(cutoff)
            _snapshot = (cutoff,data)
        if int(time.time()*1000)//STEP*STEP != cutoff:
            raise RuntimeError("BYBIT_SCAN_EXPIRED")
        items = _snapshot[1].get((kind,tf),[])
        return {"kind":kind,"timeframe":tf,"items":items,"total":len(items),"source":VERSION}

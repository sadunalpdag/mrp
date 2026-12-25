"""Shared CoinBeacon detector clock and account quota (no order-policy changes)."""
import math
import os
import threading
import time
from email.utils import parsedate_to_datetime
import requests

PERIOD_MS={"15m":900_000,"1h":3_600_000,"4h":14_400_000,"1d":86_400_000}
GRACE_MS=120_000
API="https://api.coinbeacon.io"
_LOCK=threading.Lock()
_usage=None
_usage_at=0.0
_block_until=0.0

class QuotaDeferred(RuntimeError):
    pass

def due_frames(now_ms):
    # UTC exchange candles; in Türkiye, daily and four-hour candles close
    # at 03:00 and 03/07/11/15/19/23 respectively.
    return tuple(tf for tf,p in PERIOD_MS.items() if now_ms%p<GRACE_MS)

def claim_frame(db, tf, now_ms, current_ms=None):
    p=PERIOD_MS[tf]
    close=(now_ms//p)*p
    actual=int(time.time()*1000) if current_ms is None else current_ms
    if not 0<=actual-close<GRACE_MS or not 0<=now_ms-close<GRACE_MS:
        return False
    db.execute("CREATE TABLE IF NOT EXISTS detector_close_scans (tf TEXT PRIMARY KEY, close_ms INTEGER NOT NULL)")
    cur=db.execute("INSERT INTO detector_close_scans(tf,close_ms) VALUES (?,?) "
                   "ON CONFLICT(tf) DO UPDATE SET close_ms=excluded.close_ms "
                   "WHERE excluded.close_ms>detector_close_scans.close_ms",(tf,close))
    db.commit()
    if cur.rowcount==1:
        print(f"[CB CLOSE SCAN] tf={tf} close_ms={close}",flush=True)
        return True
    return False

def seconds_to_close(now=None):
    now=time.time() if now is None else now
    return max(0.2,900-now%900)

def _key():
    key=(os.getenv("api2") or os.getenv("API2") or os.getenv("COINBEACON_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("COINBEACON_KEY_MISSING")
    return key

def _next_day(now):
    return (int(now)//86400+1)*86400

def _retry_until(response, now):
    value=response.headers.get("Retry-After","")
    try:
        delay=float(value)
        if math.isfinite(delay) and delay>=0:return now+max(1,delay)
    except (ValueError,TypeError):pass
    try:return max(now+1,parsedate_to_datetime(value).timestamp())
    except (ValueError,TypeError,OverflowError):return now+60

def _get(path, params, timeout):
    global _block_until,_usage
    r=requests.get(API+path,params=params,headers={"X-API-Key":_key()},timeout=timeout)
    if r.status_code==429:
        _block_until=max(_block_until,_retry_until(r,time.time()))
        _usage=None
        raise QuotaDeferred("COINBEACON_RATE_LIMIT")
    r.raise_for_status()
    return r.json()

def board(kind, params, reserve=0, minute_min=5):
    """Serialize usage/board requests and deduct the documented 5-credit cost.
    A missing usage response preserves Pattern's previous behavior; Candle
    retains its existing fail-closed quota reserve.
    """
    global _usage,_usage_at,_block_until
    with _LOCK:
        now=time.time()
        if now<_block_until:
            raise QuotaDeferred("COINBEACON_COOLDOWN")
        # Check usage once per minute (free endpoint), including at UTC rollover.
        if _usage is None or now-_usage_at>=60 or int(now)//86400!=int(_usage_at)//86400:
            try:
                data=_get("/public/usage",None,10)
                daily=float(data["today"]["creditsLeft"])
                minute=float(data["thisMinute"]["creditsLeft"])
                if not all(math.isfinite(v) and v>=0 for v in (daily,minute)):
                    raise ValueError("invalid usage")
                _usage=(daily,minute)
            except QuotaDeferred:raise
            except (requests.RequestException,ValueError,KeyError,TypeError,RuntimeError):
                _usage=None
            _usage_at=time.time()
        if _usage is None and reserve:
            raise QuotaDeferred("COINBEACON_USAGE_UNAVAILABLE")
        if _usage is not None:
            daily,minute=_usage
            if daily<5:
                _block_until=max(_block_until,_next_day(now))
                raise QuotaDeferred("COINBEACON_DAILY_QUOTA")
            if daily<reserve+5 or minute<minute_min:
                raise QuotaDeferred("COINBEACON_QUOTA_RESERVE")
        try:
            data=_get("/public/detectors/"+kind,params,35 if kind=="patterns" else 25)
        except requests.HTTPError:
            # An error may be billed; refresh free usage before the next call.
            _usage=None
            raise
        if _usage is not None:
            _usage=(_usage[0]-5,_usage[1]-5)
        return data

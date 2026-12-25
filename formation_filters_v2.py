"""Explicit research-selected combinations; no claim of future win rate."""
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import math

VERSION = "FORMATION_FILTERS_V2"
TR = timezone(timedelta(hours=3))
TARGETS = {"Bull": 85, "Bear": 95, "Hammer": 96}
HAMMER_DAILY_TP = 6
NEAR_MIN_POSITION = 0.60
# Bull 85: pooled historical 8h +1% TP, not a per-cell or future guarantee.
# Frozen baseline + 73 non-overlapping, completed outcomes through 2026-12-25 22:30 TSİ.
# Rank by hit rate (new groups >=5 samples); keep adding while pooled rate >=85%.
# 228/268 (85.07%); previous policy on same observations 119/139 (85.61%).
BULL = {
 ("BUY/BUY",8,"bull-flag"),
 ("BUY/BUY",8,"bull-pennant"),
 ("BUY/BUY",16,"bull-pennant"),
 ("BUY/BUY",20,"bull-flag"),
 ("BUY/BUY",20,"bull-pennant"),
 ("BUY/SELL",4,"bull-flag"),
 ("BUY/SELL",16,"bull-flag"),
 ("SELL/BUY",0,"bull-pennant"),
 ("SELL/BUY",4,"bull-pennant"),
 ("SELL/BUY",8,"bull-flag"),
 ("SELL/BUY",8,"bull-pennant"),
 ("SELL/BUY",12,"bull-flag"),
 ("SELL/BUY",12,"bull-pennant"),
 ("SELL/BUY",20,"bull-pennant"),
 ("SELL/SELL",0,"bull-pennant"),
 ("SELL/SELL",4,"bull-flag"),
 ("SELL/SELL",4,"bull-pennant"),
 ("SELL/SELL",12,"bull-flag"),
 ("SELL/SELL",16,"bull-flag"),
 ("SELL/SELL",16,"bull-pennant"),
 ("SELL/SELL",20,"bull-flag"),
 ("SELL/SELL",20,"bull-pennant"),
}
BEAR = {
 ("BUY/BUY",20,"bear-flag","near"), ("BUY/BUY",8,"bear-pennant","near"),
 ("BUY/BUY",8,"bear-flag","near"), ("SELL/SELL",20,"bear-pennant","near"),
 ("SELL/SELL",16,"bear-flag","near"), ("SELL/BUY",4,"bear-flag","near"),
 ("SELL/SELL",20,"bear-pennant","forming"), ("BUY/BUY",12,"bear-flag","near"),
 ("SELL/SELL",8,"bear-pennant","near"), ("SELL/SELL",4,"bear-flag","near"),
 ("SELL/SELL",0,"bear-flag","near"), ("SELL/SELL",12,"bear-flag","near"),
 ("SELL/SELL",8,"bear-flag","near"), ("SELL/SELL",12,"bear-pennant","near"),
 ("BUY/BUY",16,"bear-flag","forming"),
}
HAMMER = {
 ("BUY/BUY",8,"4h","Yukarı"), ("BUY/BUY",0,"4h","Bekle"),
 ("BUY/BUY",16,"1h","Bekle"), ("SELL/SELL",8,"4h","Aşağı"),
 ("BUY/BUY",16,"15m","Bekle"), ("BUY/BUY",0,"15m","Yukarı"),
 ("BUY/BUY",0,"1h","Yukarı"), ("SELL/SELL",0,"15m","Bekle"),
 ("SELL/SELL",0,"1h","Bekle"), ("SELL/SELL",0,"1d","Bekle"),
 ("BUY/BUY",16,"4h","Yukarı"), ("BUY/BUY",8,"15m","Bekle"),
 ("BUY/BUY",8,"1h","Bekle"), ("BUY/SELL",0,"15m","Aşağı"),
 ("BUY/SELL",0,"4h","Aşağı"), ("SELL/SELL",8,"1d","Bekle"),
 ("SELL/SELL",8,"1h","Aşağı"),
}
FRAMES = {"15m":900, "1h":3600, "4h":14400, "1d":86400}

def group(kind):
    return "Hammer" if kind == "Hammer" else "Bull" if kind in ("bull-flag","bull-pennant") else "Bear" if kind in ("bear-flag","bear-pennant") else None

def match(kind, tf, status, stamp, btc):
    if tf not in FRAMES or not isinstance(btc,dict) or type(stamp) not in (int,float) or not math.isfinite(stamp):
        return False
    if btc.get("close_ms") != int(stamp//900)*900000:
        return False
    st,ma = btc.get("st"),btc.get("ma")
    if st not in ("BUY","SELL") or ma not in ("BUY","SELL"):
        return False
    hour = datetime.fromtimestamp(stamp,TR).hour//4*4
    base = (st+"/"+ma,hour)
    if group(kind) == "Bull":
        return status in ("near","forming") and (*base,kind) in BULL
    if group(kind) == "Bear":
        return (*base,kind,status) in BEAR
    return kind == "Hammer" and status == "confirmed" and (*base,tf,btc.get("direction")) in HAMMER

def candidate(ident,symbol,kind,tf,status,position,stamp,btc,eth=None,anchor=None):
    return dict(strategy=VERSION,signal_id="formation2:"+ident,symbol=symbol,
        pattern=kind,tf=tf,initial_status=status,initial_position=position,
        created_at=stamp,btc_signal_bar=(btc or {}).get("close_ms"),btc_context=btc,
        eth_context=eth,anchor_at=anchor)

def fraction(record, now, btc):
    # Explicit operator decision: Bear research ONLY, no short order routing.
    kind,tf = record.get("pattern"),record.get("tf")
    if group(kind) not in ("Bull","Hammer") or tf not in FRAMES:
        return None
    import re
    from crash_policy import supported_symbol
    n=24 if kind=="Hammer" else 32
    if not re.fullmatch(r"formation2:[0-9a-f]{%d}"%n,str(record.get("signal_id"))) or not supported_symbol(record.get("symbol")):
        return None
    stamp=record.get("created_at")
    if type(stamp) not in (float,int) or not math.isfinite(stamp) or not 0<=now-stamp<=120:
        return None
    if not btc or btc.get("close_ms")!=record.get("btc_signal_bar") or btc != record.get("btc_context"):
        return None
    status=record.get("initial_status")
    if not match(kind,tf,status,stamp,btc):
        return None
    if kind=="Hammer":
        anchor=record.get("anchor_at")
        if type(anchor) not in (int,float) or not 0<=stamp-anchor<=FRAMES[tf]+300:
            return None
        return Decimal("1")
    pos=record.get("initial_position")
    if status=="near":
        return Decimal("1") if type(pos) in (int,float) and NEAR_MIN_POSITION<=pos<=1 else None
    return Decimal("0.5") if type(pos) in (int,float) and 0<=pos<0.8 else None

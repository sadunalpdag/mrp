"""Independent closed spot ETH snapshot; same indicator code as BTC; no trade gate."""
import time
from btc_virtual_direction import score
STEP=900000
HEADERS=["ETH 15dk kapanış UTC", "ETH ST", "ETH STMA", "ETH sanal yön",
         "ST önce dönen (BTC/ETH)", "STMA önce dönen (BTC/ETH)"]
_snapshot=None
_btc_flips=None

def flips(series):
    return next(((t,side) for t,old,side,_ in reversed(series) if old!=side), None)

def publish_btc(boundary,st,ma):
    global _btc_flips
    _btc_flips=(boundary,flips(st),flips(ma))

def compare(a,b):
    if not a or not b or a[1]!=b[1]:
        return ""
    return "Aynı" if a[0]==b[0] else ("BTC" if a[0]<b[0] else "ETH")

def publish_eth(boundary,st,ma):
    global _snapshot
    d=score(st[-1][2],ma[-1][2],[x[3] for x in st[-5:]])
    if d:
        _snapshot=(boundary,d,flips(st),flips(ma))

def at(ms):
    t=ms//STEP*STEP
    snap=_snapshot
    if not snap or snap[0]!=t:
        return None
    result=dict(snap[1],close_ms=t)
    btc=_btc_flips
    if btc and btc[0]==t:
        result.update(st_first=compare(btc[1],snap[2]),ma_first=compare(btc[2],snap[3]))
    return result

def cells(d):
    if not d:
        return [""]*len(HEADERS)
    from datetime import datetime,timezone
    return [datetime.fromtimestamp(d["close_ms"]/1000,timezone.utc).isoformat(),d["st"],d["ma"],d["direction"],d.get("st_first",""),d.get("ma_first","")]

def run(calculate, log):
    import requests
    last=None
    while True:
        end=int((time.time()-5)//900)*STEP
        if end!=last:
            try:
                for host in ("data-api.binance.vision","api.binance.com"):
                    try:
                        r=requests.get("https://"+host+"/api/v3/klines",params=dict(symbol="ETHUSDT",interval="15m",limit=1000,endTime=end-1),timeout=12)
                        r.raise_for_status()
                        bars=r.json()
                        publish_eth(end,calculate(bars,end),calculate(bars,end,True))
                        last=end
                        break
                    except Exception:
                        if host=="api.binance.com":
                            raise
            except Exception as exc:
                log("[ETH ST15] unavailable "+type(exc).__name__)
        time.sleep(15 if last!=end else max(2,end/1000+905-time.time()))

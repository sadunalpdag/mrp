"""Shared closed BTC spot candle from the existing 15m worker."""
import time

_snapshot = None
_research_bars = None

def publish(boundary, st, ma, series=None, *, bars=None):
    global _snapshot, _research_bars
    _research_bars = (boundary, tuple(bars[-98:])) if bars else None
    _snapshot = (boundary, st, ma, series or {})
    # Independent, optional paper research: never block the existing BTC feed.
    try:
        import btc_st_ai_prediction
        btc_st_ai_prediction.start()
    except Exception as exc:
        print('[BTC AI TREND] START_ERROR', type(exc).__name__, flush=True)

def direction(ms):
    boundary = ms // 900000 * 900000
    deadline = time.monotonic() + 22
    while True:
        snap = _snapshot
        if snap and snap[0] == boundary:
            _, st, ma, _ = snap
            return st, ma, st if st == ma else "AYRIŞIYOR"
        if time.monotonic() >= deadline:
            return ("VERİ YOK",) * 3
        time.sleep(0.25)

STEP = 900000
HEADERS = [f"BTC {name} · {field}" for name in ("ST", "ST MA") for field in (
    "Uzaklık %", "Uzaklık ATR", "Yaklaşma 15dk (puan)", "Son 3 mum",
    "Dönüş eşiği USDT", "Bölge", "30dk içinde dönüş", "1sa içinde dönüş"
)] + ["BTC 5sa getiri %", "BTC başlangıç USDT"]


def measure(bands):
    result = {}
    prior = []
    for t, side, price, threshold, atr in bands:
        if prior and prior[-1][0] != side:
            prior = []
        gap = abs(price - threshold)
        pct = gap * 100 / price
        speed = round(prior[-1][1] - pct, 5) if prior else ""
        prior.append((side, pct))
        prior = prior[-4:]
        trend = ""
        if len(prior) == 4:
            moves = [a[1] - b[1] for a,b in zip(prior, prior[1:])]
            trend = "Yaklaşıyor" if min(moves)>0 else "Uzaklaşıyor" if max(moves)<0 else "Yatay / karışık"
        zone = ("Kritik" if pct<=0.25 else "Çok yakın" if pct<=0.5 else
                "Yakın" if pct<=1 else "Orta" if pct<=2 else "Uzak")
        result[t] = [round(pct,5),round(gap/atr,5) if atr else "",speed,trend,
                     round(threshold,8),zone,"",""]
    return result


def build(st, ma, bands, ma_bands):
    left, right = measure(bands), measure(ma_bands)
    data = {}
    for i, (t,_,_,price) in enumerate(st):
        row = left[t] + right[t] + ["", price]
        for offset, history in ((0,st),(8,ma)):
            for j, n in enumerate((2,4)):
                if i+n < len(history):
                    flipped = any(a!=b for _,a,b,_ in history[i+1:i+n+1])
                    row[offset+6+j] = "Evet" if flipped else "Hayır"
        if i+20 < len(st):
            row[16] = round(100*(st[i+20][3]/price-1),5)
        data[t] = row
    return data


def lookup(ms):
    snap = _snapshot
    return snap[3].get(ms//STEP*STEP) if snap else None


def enrich(db):
    changes = []
    import json
    for ident, ms, raw in db.execute("SELECT id,first_ms,payload FROM patterns ORDER BY first_ms DESC LIMIT 1000"):
        live = lookup(ms)
        if not live:
            continue
        payload = json.loads(raw)
        saved = payload.get("btc_distance")
        if not saved or saved[-1] != live[-1]:
            continue
        dirty = False
        for index in (6,7,14,15,16):
            if saved[index] == "" and live[index] != "":
                saved[index] = live[index]
                dirty = True
        if dirty:
            changes.append((json.dumps(payload,ensure_ascii=False),ident))
    if changes:
        with db:
            db.executemany("UPDATE patterns SET payload=? WHERE id=?",changes)

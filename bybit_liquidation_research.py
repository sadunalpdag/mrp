"""Read-only Bybit BTC/ETH observations; never imports a trading module."""
import io, json, math, os, sqlite3, threading, time
from datetime import datetime, timezone, timedelta
from pathlib import Path

PAIRS = ("BTCUSDT", "ETHUSDT")
WINDOWS = (5, 15, 60, 240, 1440)
HORIZONS = (15, 60, 240, 480, 1440)
BAND_STEPS = {"BTCUSDT": 50, "ETHUSDT": 5}
MAP_WINDOWS = (15, 60, 240, 1440)
MAP_SHEET = "Liquidation Map V1"
MAP_HEADER = ["pair", "asof", "payload"]
TURN_MIN_PCT = 0.15
TOPICS = [f"{t}.{p}" for p in PAIRS for t in ("allLiquidation", "tickers")]
URL = "wss://stream.bybit.com/v5/public/linear"
SHEET = "Liquidation V1"
HEADER = ["pair", "minutes", "asof", "covered", "long_usdt_est", "short_usdt_est",
          "long_count", "short_count", "mark", "price_change_pct", "oi", "oi_change_pct", "funding_pct"]


def num(x):
    try:
        n = float(x)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def pct(a, b):
    return (b/a-1)*100 if a and b is not None else None


class Capture:
    def __init__(self):
        self.lock = threading.RLock()
        self.buckets = {}
        self.state = {}
        self.ready_since = None
        self.last_seen = 0
        self.last_tick = {}
        self.generation = 0

    def reset(self):
        with self.lock:
            self.ready_since = None
            self.state.clear()
            self.last_tick.clear()
            self.generation += 1

    def bucket(self, pair, minute):
        return self.buckets.setdefault((minute, pair), dict(
            minute=minute, pair=pair, long_usdt_est=0., short_usdt_est=0.,
            long_count=0, short_count=0, mark=None, open=None, high=None, low=None,
            oi=None, funding_pct=None, ticks=0, bands={}, generation=self.generation,
            eligible=self.ready_since is not None and self.ready_since <= minute))

    def receive(self, raw, now=None):
        now = time.time() if now is None else now
        try:
            msg = json.loads(raw)
            if not isinstance(msg, dict):
                return
        except (ValueError, TypeError):
            return
        with self.lock:
            self.last_seen = now
            if msg.get("op") == "subscribe":
                if msg.get("success") is True:
                    self.ready_since = now
                else:
                    self.reset()
                return
            topic = msg.get("topic", "")
            if topic not in TOPICS:
                return
            pair = topic.rsplit(".", 1)[-1]
            minute = int(now)//60*60
            b = self.bucket(pair, minute)
            if b["generation"] != self.generation:
                b["eligible"] = False
            if topic.startswith("allLiquidation."):
                for event in msg.get("data") or []:
                    if not isinstance(event, dict) or event.get("s") != pair:
                        continue
                    size, price = num(event.get("v")), num(event.get("p"))
                    side = {"Buy":"long", "Sell":"short"}.get(event.get("S"))
                    if side and size and price and size > 0 and price > 0:
                        b[side+"_usdt_est"] += size*price  # bankruptcy-price notional proxy
                        b[side+"_count"] += 1
                        step = BAND_STEPS[pair]
                        band = str(int(price//step)*step)
                        values = b["bands"].setdefault(band, [0., 0., 0, 0])
                        j = 0 if side=="long" else 1
                        values[j] += size*price
                        values[j+2] += 1
            else:
                data = msg.get("data") or {}
                if not isinstance(data, dict):
                    return
                if msg.get("type") == "snapshot":
                    self.state[pair] = {}
                if pair not in self.state:
                    return  # don't interpret a delta as a full snapshot
                state = self.state[pair]
                state.update(data)
                price, oi, funding = (num(state.get(x)) for x in
                                      ("markPrice", "openInterest", "fundingRate"))
                if price and price > 0:
                    if now-self.last_tick.get(pair,0)>20:
                        b["eligible"]=False
                    self.last_tick[pair]=now
                    if b["open"] is None: b["open"]=price
                    b["mark"] = price
                    b["high"] = max(b["high"] or price, price)
                    b["low"] = min(b["low"] or price, price)
                    b["oi"] = oi if oi is not None and oi >= 0 else None
                    b["funding_pct"] = funding*100 if funding is not None else None
                    b["ticks"] += 1

    def finish(self, minute, now):
        with self.lock:
            result = []
            for pair in PAIRS:
                b = self.buckets.pop((minute, pair), None)
                if b is None:
                    b = self.bucket(pair, minute)
                    self.buckets.pop((minute,pair), None)
                b["complete"] = bool(b.pop("eligible") and
                    b.pop("generation") == self.generation and
                    self.ready_since is not None and self.ready_since <= minute and
                    now - self.last_seen < 30 and now-self.last_tick.get(pair,0)<20 and b["ticks"] > 0)
                # pop generation even if short circuit
                b.pop("generation", None)
                result.append(b)
            for key in list(self.buckets):
                if key[0] < minute:
                    del self.buckets[key]
            return result


def socket_loop(capture):
    import websocket
    delay = 5
    while True:
        connected = time.time()
        capture.reset()
        def on_open(ws):
            ws.send(json.dumps({"op":"subscribe","args":TOPICS}))
            def ping():
                while ws.keep_running:
                    time.sleep(20)
                    if not ws.keep_running:
                        return
                    try:
                        ws.send('{"op":"ping"}')
                    except Exception:
                        return
            threading.Thread(target=ping, daemon=True).start()
            print("LIQ_V1_WS connected", flush=True)
        def on_message(ws, raw):
            capture.receive(raw)
            try:
                msg=json.loads(raw)
                if msg.get("op")=="subscribe" and msg.get("success") is not True: ws.close()
            except (ValueError,AttributeError): pass
        def on_close(ws, *args):
            capture.reset()
        try:
            ws = websocket.WebSocketApp(URL, on_open=on_open, on_message=on_message,
                                         on_close=on_close,
                                         on_error=lambda ws,e: print("LIQ_V1_WS", type(e).__name__, flush=True))
            ws.run_forever(ping_interval=25, ping_timeout=10)
        except Exception as exc:
            print("LIQ_V1_WS retry", type(exc).__name__, flush=True)
        finally:
            capture.reset()
        delay = 5 if time.time()-connected > 120 else min(60,delay*2)
        time.sleep(delay)


def db_open(path):
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS minutes (minute INTEGER, pair TEXT, data TEXT, PRIMARY KEY(minute,pair))")
    db.execute("CREATE TABLE IF NOT EXISTS archived (boundary INTEGER PRIMARY KEY)")
    db.execute("CREATE TABLE IF NOT EXISTS context (boundary INTEGER PRIMARY KEY, st TEXT, stma TEXT)")
    db.commit()
    return db


def save(db, rows):
    with db:
        db.executemany("INSERT OR IGNORE INTO minutes VALUES (?,?,?)",
                       [(x["minute"],x["pair"],json.dumps(x,allow_nan=False)) for x in rows])


def read(db, pair, start, end):
    return [json.loads(x[0]) for x in db.execute(
        "SELECT data FROM minutes WHERE pair=? AND minute>=? AND minute<? ORDER BY minute",(pair,start,end))]


def summarize(rows, minutes, pair, end):
    covered = sum(x["complete"] for x in rows)
    last = rows[-1] if rows and rows[-1]["minute"]==end-60 and rows[-1]["complete"] else {}
    complete = covered == minutes and len(rows) == minutes
    first = rows[0] if complete else {}
    # For incomplete windows report observed amounts but never claim full coverage.
    return dict(pair=pair, minutes=minutes, asof=end, covered=covered,
        long_usdt_est=sum(x["long_usdt_est"] for x in rows) if rows else None,
        short_usdt_est=sum(x["short_usdt_est"] for x in rows) if rows else None,
        long_count=sum(x["long_count"] for x in rows) if rows else None,
        short_count=sum(x["short_count"] for x in rows) if rows else None,
        mark=last.get("mark"), price_change_pct=pct(first.get("open"),last.get("mark")),
        oi=last.get("oi"), oi_change_pct=pct(first.get("oi"),last.get("oi")),
        funding_pct=last.get("funding_pct"))


def outcome(db, pair, anchor, horizon):
    start = read(db,pair,anchor-60,anchor)
    future = read(db,pair,anchor,anchor+horizon*60)
    entry = start[0]["mark"] if start and start[0]["complete"] else None
    if not entry or len(future)!=horizon or not all(x["complete"] for x in future):
        return dict(status="gap",forward_pct=None,mfe_pct=None,mae_pct=None,tp1_long=None,tp1_short=None)
    hi,lo = max(x["high"] for x in future),min(x["low"] for x in future)
    return dict(status="complete",forward_pct=pct(entry,future[-1]["mark"]),
                mfe_pct=pct(entry,hi),mae_pct=pct(entry,lo),
                tp1_long=hi>=entry*1.01,tp1_short=lo<=entry*.99)


def sheet_client():
    import gspread
    from google.oauth2.service_account import Credentials
    from crash_sheets_dashboard import DEFAULT_EMA_FILTER_ID
    raw=os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON","").strip()
    if not raw:
        raise RuntimeError("missing service account")
    scope=["https://www.googleapis.com/auth/spreadsheets"]
    creds=(Credentials.from_service_account_info(json.loads(raw),scopes=scope) if raw.startswith("{")
           else Credentials.from_service_account_file(raw,scopes=scope))
    g=gspread.authorize(creds)
    if hasattr(g,"set_timeout"):
        g.set_timeout(15)
    return g.open_by_key(os.getenv("CRASH_SHEETS_TARGET_ID") or DEFAULT_EMA_FILTER_ID)


def store_context(db, book):
    # Read already-computed Binance Spot ST/STMA; match exact TSİ close,
    # never use a later close to label an earlier observation.
    rows=book.worksheet("BTCUSDT 15 dk").get("A1:D100")
    if not rows or rows[0][:4]!=["Kapanış (TSİ)","Spot USDT","SuperTrend 10×3","ST MA · EMA100 / 10×0,5"]:
        return
    with db:
        for row in rows[1:]:
            if len(row)<4: continue
            try:
                t=int(datetime.strptime(row[0],"%Y-%m-%d %H:%M").replace(
                    tzinfo=timezone(timedelta(hours=3))).timestamp())
                st,ma=[v.split()[-1] for v in row[2:4]]
                if st in ("BUY","SELL") and ma in ("BUY","SELL"):
                    db.execute("INSERT OR IGNORE INTO context VALUES (?,?,?)",(t,st,ma))
            except (ValueError,IndexError):
                continue


def publish(db, end, book):
    import gspread
    try:
        tab=book.worksheet(SHEET)
    except gspread.WorksheetNotFound:
        tab=book.add_worksheet(title=SHEET,rows=20,cols=len(HEADER))
        tab.freeze(rows=1)
    existing=tab.row_values(1)
    if existing and existing!=HEADER:
        raise ValueError("unexpected liquidation sheet schema")
    rows=[HEADER]
    for pair in PAIRS:
        for m in WINDOWS:
            x=summarize(read(db,pair,end-m*60,end),m,pair,end)
            rows.append([x[k] if x[k] is not None else "" for k in HEADER])
    tab.update(range_name=f"A1:M{len(rows)}",values=rows,raw=True)
    print("LIQ_V1_PANEL",end,flush=True)



def price_map(rows, pair, minutes):
    totals={}
    recorded=0
    covered=0
    for row in rows:
        if "bands" not in row:  # pre-upgrade data cannot supply price levels
            continue
        recorded+=1
        covered+=bool(row["complete"])
        for lo,values in row["bands"].items():
            bucket=totals.setdefault(int(lo),[0.,0.,0,0])
            for i,v in enumerate(values): bucket[i]+=v
    step=BAND_STEPS[pair]
    top=sorted(totals.items(),key=lambda item: (-(item[1][0]+item[1][1]),item[0]))[:12]
    return dict(minutes=minutes,covered=covered,recorded=recorded,
                total_levels=len(totals),step=step,
                levels=[dict(lo=lo,hi=lo+step,long=round(v[0],2),short=round(v[1],2),
                             long_count=v[2],short_count=v[3]) for lo,v in sorted(top,reverse=True)])


def reversal(rows, pair, anchor):
    # 15 full minutes before and after; compare closes at boundaries.
    past=[rows.get(t) for t in range(anchor-900,anchor,60)]
    future=[rows.get(t) for t in range(anchor,anchor+900,60)]
    if not all(r and r["complete"] for r in past+future):
        return None
    p0= past[0].get("open")
    p1= past[-1].get("mark")
    p2= future[-1].get("mark")
    if not all(x and x>0 for x in (p0,p1,p2)): return None
    before,after=pct(p0,p1),pct(p1,p2)
    if before*after>=0 or min(abs(before),abs(after))<TURN_MIN_PCT: return None
    return dict(pair=pair,anchor=anchor,resolved_at=anchor+900,
                direction="UP" if after>0 else "DOWN",before_pct=before,after_pct=after,
                score=min(abs(before),abs(after)),start_price=p0,turn_price=p1,end_price=p2,
                long_usdt_est=sum(r["long_usdt_est"] for r in past),
                short_usdt_est=sum(r["short_usdt_est"] for r in past))


def top_reversals(rows,pair,end):
    by_minute={r["minute"]:r for r in rows}
    found=[]
    last=(end-900)//300*300
    for anchor in range((end-86400+900+299)//300*300,last+1,300):
        result=reversal(by_minute,pair,anchor)
        if result: found.append(result)
    # Overlapping 30m observation windows shouldn't dominate the ranking.
    selected=[]
    for r in sorted(found,key=lambda r:(-r["score"],-r["anchor"])):
        if any(abs(r["anchor"]-x["anchor"])<1800 for x in selected): continue
        selected.append(r)
        if len(selected)==5: break
    return selected


def publish_map(db,end,book):
    import gspread
    try: tab=book.worksheet(MAP_SHEET)
    except gspread.WorksheetNotFound:
        tab=book.add_worksheet(title=MAP_SHEET,rows=5,cols=3)
        tab.freeze(rows=1)
    existing=tab.row_values(1)
    if existing and existing!=MAP_HEADER: raise ValueError("unexpected map sheet schema")
    result=[MAP_HEADER]
    for pair in PAIRS:
        rows=read(db,pair,end-86400,end)
        payload=dict(maps=[price_map([r for r in rows if r["minute"]>=end-m*60],pair,m) for m in MAP_WINDOWS],
                     reversals=top_reversals(rows,pair,end),turn_min_pct=TURN_MIN_PCT,
                     reversal_covered=sum(bool(r["complete"]) for r in rows))
        raw=json.dumps(payload,separators=(",",":"),allow_nan=False)
        if len(raw)>49000: raise ValueError("map payload too large")
        result.append([pair,end,raw])
    tab.update(range_name="A1:C3",values=result,raw=True)
    print("LIQ_V1_MAP_PANEL",end,flush=True)


def archive(db,end,client,bucket):
    import pyarrow as pa
    import pyarrow.parquet as pq
    records=[]
    for pair in PAIRS:
        # Completed minutes plus features captured at the 15m boundary.
        for r in read(db,pair,end-900,end):
            # Flat Parquet rows preserve all observed price bands without changing legacy metrics.
            bands=r.pop("bands",None)
            records.append(dict(kind="minute",map_capture=bands is not None,**r))
            if bands is not None:
                for lo,v in bands.items():
                    records.append(dict(kind="price_band",pair=pair,minute=r["minute"],
                                        level_lo=int(lo),level_hi=int(lo)+BAND_STEPS[pair],
                                        complete=r["complete"],long_usdt_est=v[0],short_usdt_est=v[1],
                                        long_count=v[2],short_count=v[3]))
        turn_rows={r["minute"]:r for r in read(db,pair,end-2400,end)}
        for resolved in range(end-600,end+1,300):
            turn=reversal(turn_rows,pair,resolved-900)
            if turn: records.append(dict(kind="reversal",**turn))
        context=db.execute("SELECT st,stma FROM context WHERE boundary=?",(end,)).fetchone()
        for m in WINDOWS:
            r=summarize(read(db,pair,end-m*60,end),m,pair,end)
            records.append(dict(kind="features",btc_st=context[0] if context else None,
                                btc_stma=context[1] if context else None,**r))
        for h in HORIZONS:
            anchor=end-h*60
            if not read(db,pair,anchor-60,anchor):
                continue
            records.append(dict(kind="outcome",pair=pair,asof=anchor,horizon_minutes=h,
                                resolved_at=end,**outcome(db,pair,anchor,h)))
    if not records:
        return
    # Arrow infers from first record only for heterogeneous lists; union columns first.
    cols=sorted(set().union(*(r.keys() for r in records)))
    table=pa.Table.from_pylist([{k:r.get(k) for k in cols} for r in records])
    buf=io.BytesIO()
    pq.write_table(table,buf,compression="zstd")
    body=buf.getvalue()
    stamp=datetime.fromtimestamp(end,timezone.utc).strftime("%Y/%m/%d/%H%M")
    key=f"liquidation/v1/{stamp}.parquet"
    client.put_object(Bucket=bucket,Key=key,Body=body,ContentType="application/octet-stream")
    if client.head_object(Bucket=bucket,Key=key)["ContentLength"]!=len(body):
        raise RuntimeError("archive verification failed")
    print("LIQ_V1_R2",key,len(records),len(body),flush=True)


def delivery(path):
    db=db_open(path)
    book=None
    client=bucket=None
    last_panel=0
    last_map=0
    while True:
        # Delay 75s for a completed boundary and the existing ST publisher.
        now=int(time.time())
        end=(now-5)//60*60
        if end//180>last_panel//180:
            try:
                if book is None: book=sheet_client()
                publish(db,end,book)
                last_panel=end
            except Exception as exc:
                print("LIQ_V1_PANEL retry",type(exc).__name__,flush=True)
                book=None
        if end//180>last_map//180:
            try:
                if book is None: book=sheet_client()
                publish_map(db,end,book)
                last_map=end
            except Exception as exc:
                print("LIQ_V1_MAP_PANEL retry",type(exc).__name__,flush=True)
        try:
            limit=(now-75)//900*900
            earliest=db.execute("SELECT MIN(minute) FROM minutes").fetchone()[0]
            if earliest is not None:
                start=(earliest//900+1)*900
                latest=db.execute("SELECT MAX(boundary) FROM archived").fetchone()[0]
                if latest is not None: start=max(start,latest+900)
                for boundary in range(start,min(limit+1,start+4*900),900):
                    if book is not None:
                        try: store_context(db,book)
                        except Exception as exc: print("LIQ_V1_CONTEXT",type(exc).__name__,flush=True)
                    if client is None:
                        from btc_st_ai_prediction import storage
                        client,bucket=storage()
                    archive(db,boundary,client,bucket)
                    with db: db.execute("INSERT OR IGNORE INTO archived VALUES (?)",(boundary,))
        except Exception as exc:
            print("LIQ_V1_R2 retry",type(exc).__name__,flush=True)
            client=bucket=None
        time.sleep(30)


def run():
    if os.getenv("BYBIT_LIQUIDATION_RESEARCH_ENABLED","1")!="1":
        return
    root=Path(os.getenv("DATA_DIR") or "/data")/"liquidation_v1"
    root.mkdir(parents=True,exist_ok=True)
    path=root/"observations.sqlite"
    db=db_open(path)
    capture=Capture()
    threading.Thread(target=socket_loop,args=(capture,),name="liquidation-ws",daemon=True).start()
    threading.Thread(target=delivery,args=(path,),name="liquidation-delivery",daemon=True).start()
    minute=int(time.time())//60*60
    print("LIQ_V1 started (research only)",flush=True)
    while True:
        try:
            now=time.time()
            while now>=minute+63:
                save(db,capture.finish(minute,now))
                minute+=60
            time.sleep(1)
        except Exception as exc:
            print("LIQ_V1_CAPTURE",type(exc).__name__,flush=True)
            time.sleep(5)

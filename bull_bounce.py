"""Bull Bounce: paper research plus fresh live candidates through the shared entry policy."""
import gzip
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from crash_paper_rest_priority import paper_get, paper_rest_available, PaperRestDeferred
from crash_policy import supported_symbol

STEP = 300_000
DAY = 86_400_000
HORIZON = 8 * 3600_000
MAX_CANDIDATES = 20
MAX_ACTIVE = 10
URL = "https://fapi.binance.com/fapi/v1/klines"
WS = "wss://fstream.binance.com/market/stream?streams="
VERSION = "bull_bounce_v1"


def select(tickers, market):
    candidates = {}
    for t in tickers:
        try:
            sym = t["symbol"]
            change, vol = float(t["priceChangePercent"]), float(t["quoteVolume"])
            if supported_symbol(sym) and sym in market and 10 <= change <= 20 and math.isfinite(vol) and vol > 0:
                candidates[sym] = t
        except (KeyError, ValueError, TypeError):
            continue
    return sorted(candidates.values(), key=lambda t: (-float(t["quoteVolume"]), t["symbol"]))[:MAX_CANDIDATES]


def bar(row, width, now_ms):
    try:
        t = int(row[0])
        o,h,l,c,v = map(float, row[1:6])
        if (t % width or int(row[6]) != t+width-1 or t+width > now_ms
                or not all(math.isfinite(x) for x in (o,h,l,c,v))
                or not 0 < l <= min(o,c) <= max(o,c) <= h or v < 0):
            return None
        return [t,o,h,l,c,v]
    except (ValueError, TypeError, IndexError, OverflowError):
        return None


def contiguous(rows, width):
    return bool(rows) and all(b[0]-a[0] == width for a,b in zip(rows, rows[1:]))


def aggregate(rows, cutoff):
    groups = {}
    for b in rows:
        t = b[0] // (3*STEP) * (3*STEP)
        if t+3*STEP <= cutoff:
            groups.setdefault(t, []).append(b)
    result = []
    for t, bs in sorted(groups.items()):
        if [b[0] for b in bs] == [t,t+STEP,t+2*STEP]:
            result.append([t,bs[0][1],max(b[2] for b in bs),min(b[3] for b in bs),
                           bs[-1][4],sum(b[5] for b in bs)])
    return result


def setup(rows):
    """Closed 15m pullback after a green impulse, then closed 5m crossing.
    No look-ahead: 15m setup must be closed before confirmation candle starts.
    """
    if len(rows) < 12 or not contiguous(rows[-12:], STEP):
        return None
    prev, confirm = rows[-2:]
    if not (prev[4] < prev[1] and confirm[4] > confirm[1] and confirm[4] > prev[2]):
        return None
    big = aggregate(rows[:-1], confirm[0])
    if len(big) < 3 or big[-1][0]+3*STEP != confirm[0]//(3*STEP)*(3*STEP):
        return None
    reds = []
    for b in reversed(big):
        if b[4] >= b[1]:
            break
        reds.append(b)
    if not 1 <= len(reds) <= 3:
        return None
    greens = []
    for b in reversed(big[:-len(reds)]):
        if b[4] <= b[1]:
            break
        greens.append(b)
    if len(greens) < 2:
        return None
    used = sorted(reds+greens,key=lambda b:b[0])
    if not contiguous(used,3*STEP):
        return None
    low, high = min(b[3] for b in greens), max(b[2] for b in greens)
    support = min([b[3] for b in reds]+[prev[3],confirm[3]])
    if not low < support < high or confirm[4] >= high:
        return None
    return dict(pullback_low=support, impulse_high=high,
                pullback_bars=len(reds), impulse_bars=len(greens),
                setup_ms=reds[-1][0], confirmation_ms=confirm[0]+STEP)


def daily_metrics(rows, today):
    rows = sorted(rows, key=lambda x:x[0])[-50:]
    if len(rows)!=50 or rows[-1][0]+DAY!=today or not contiguous(rows,DAY):
        return None
    mean = sum(b[5] for b in rows)/50
    tr = [max(b[2]-b[3],abs(b[2]-a[4]),abs(b[3]-a[4])) for a,b in zip(rows,rows[1:])]
    atr = sum(tr[:14])/14
    for value in tr[14:]:
        atr = (atr*13+value)/14
    return dict(day=today, avg_volume=mean, atr14=atr) if mean>0 else None


def progress(rec, rows, now_ms):
    """Prospective simulated fill at next bar open; no fills across missing bars."""
    changed = False
    if rec["status"] not in ("PENDING","OPEN"):
        return False
    next_ms = rec["next_ms"]
    for b in rows:
        if b[0] < next_ms:
            continue
        if b[0] != next_ms or b[0]+STEP > now_ms:
            break
        if rec["status"] == "PENDING":
            if b[1] <= rec["pullback_low"]:
                rec.update(status="INVALIDATED", closed_ms=b[0])
                return True
            rec.update(status="OPEN", entry=b[1], entry_ms=b[0], target=b[1]*1.01,
                       max_drawdown_pct=0.0, max_upside_pct=0.0, stop_touched=False)
        rec["max_drawdown_pct"] = min(rec["max_drawdown_pct"], (b[3]/rec["entry"]-1)*100)
        rec["max_upside_pct"] = max(rec["max_upside_pct"], (b[2]/rec["entry"]-1)*100)
        rec["stop_touched"] |= b[3] <= rec["pullback_low"]
        rec["next_ms"] = b[0]+STEP
        next_ms = rec["next_ms"]
        rec["last_price"] = b[4]
        changed = True
        if b[2] >= rec["target"]:
            rec.update(status="TP",closed_ms=b[0]+STEP,return_pct=1.0,
                       same_bar_stop_target=b[3]<=rec["pullback_low"])
            return True
        if next_ms >= rec["entry_ms"]+HORIZON:
            rec.update(status="TIMEOUT",closed_ms=next_ms,return_pct=(b[4]/rec["entry"]-1)*100)
            return True
    # A missing candle is not a loss, nor proof of TP; allow a repair grace period.
    deadline = rec.get("entry_ms",rec["confirmation_ms"])+HORIZON
    if now_ms > deadline+20*60_000:
        rec.update(status="DATA_UNAVAILABLE",closed_ms=now_ms)
        return True
    return changed


class CandleSocket:
    """Own public market socket so no Crash subscription/callback is changed."""
    def __init__(self, log):
        self.log=log
        self.lock=threading.RLock()
        self.wanted=set()
        self.rows={}
        self.openings={}
        self.ws=None

    def add(self, sym, rows):
        with self.lock:
            pool=self.rows.setdefault(sym,{})
            pool.update({b[0]:b for b in rows if b})
            for t in sorted(pool)[:-110]:
                del pool[t]

    def read(self,sym):
        with self.lock:
            return [b[:] for _,b in sorted(self.rows.get(sym,{}).items())]

    def opening(self,sym):
        with self.lock:
            return self.openings.get(sym)

    def message(self,ws,msg):
        try:
            data=json.loads(msg)
            data=data.get("data",data)
            k=data.get("k",{})
            sym=data.get("s")
            if k.get("i")!="5m":
                return
            with self.lock:
                if sym not in self.wanted or ws is not self.ws:
                    return
            received=int(time.time()*1000)
            if k.get("x") is not True:
                t=int(k["t"]); price=float(k["o"])
                if t%STEP==0 and 0<=received-t<=120000 and math.isfinite(price) and price>0:
                    with self.lock:
                        if sym in self.wanted and ws is self.ws:
                            self.openings[sym]=(t,price,received)
                return
            b=bar([k[x] for x in ("t","o","h","l","c","v","T")],STEP,received)
            if b:
                self.add(sym,[b])
        except (KeyError,ValueError,TypeError):
            return

    def reconcile(self,wanted):
        # Changing a bounded research universe restarts this socket only.
        with self.lock:
            if wanted==self.wanted:
                return
            self.wanted=set(wanted)
            self.rows={s:r for s,r in self.rows.items() if s in wanted}
            self.openings.clear()
            ws=self.ws
        if ws:
            ws.close()

    def loop(self):
        import websocket
        while True:
            with self.lock:
                syms=sorted(self.wanted)
            if not syms:
                time.sleep(5)
                continue
            url=WS+"/".join(s.lower()+"@kline_5m" for s in syms)
            def on_open(ws):
                with self.lock:
                    stale=set(syms)!=self.wanted
                if stale:
                    ws.close()
                    return
                self.log("[BULL BOUNCE WS] connected streams=%d"%len(syms))
            app=websocket.WebSocketApp(url,on_message=self.message,on_open=on_open,
                on_error=lambda ws,e:self.log("[BULL BOUNCE WS ERR] "+type(e).__name__))
            with self.lock:
                if set(syms)!=self.wanted:
                    continue
                self.ws=app
            try:
                app.run_forever(ping_interval=0)
            except Exception as e:
                self.log("[BULL BOUNCE WS] "+type(e).__name__)
            finally:
                with self.lock:
                    if self.ws is app:self.ws=None
            time.sleep(5)


class Observer:
    def __init__(self,directory,snapshot,market,log):
        self.path=Path(directory)/"bull_bounce"
        self.path.mkdir(parents=True,exist_ok=True)
        self.file=self.path/"state.json"
        self.state=json.loads(self.file.read_text()) if self.file.exists() else {"records":{},"daily":{}}
        self.snapshot,self.market,self.log=snapshot,market,log
        self.socket=CandleSocket(log)
        self.started_ms=int(time.time()*1000)
        self.next_rest=0
        self.next_select=0
        self.next_publish=0
        self.next_log=0
        self.selected=[]
        self.rest_cursor=0
        self.daily_retry={}
        self.last_checked={}
        self.dirty=True
        self.followup=None
        try:
            from bull_bounce_followup import Followup
            self.followup=Followup(directory,log)
        except Exception as exc:log("[BULL BOUNCE FOLLOWUP INIT ERR] "+type(exc).__name__)

    def save(self):
        tmp=self.file.with_suffix(".tmp")
        with tmp.open("w") as f:
            json.dump(self.state,f,allow_nan=False,separators=(",",":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,self.file)

    def get(self,sym,tf,now):
        import requests
        r=paper_get(requests,URL,{"symbol":sym,"interval":tf,"limit":51 if tf=="1d" else 99},timeout=10)
        r.raise_for_status()
        width=DAY if tf=="1d" else STEP
        return sorted({b[0]:b for row in r.json() if (b:=bar(row,width,now))}.values())

    def archive(self,rec):
        from btc_hourly_direction import _r2_client
        client,bucket=_r2_client()
        if not client:
            return False
        day=datetime.fromtimestamp(rec["confirmation_ms"]/1000,timezone.utc).strftime("%Y/%m/%d")
        body=gzip.compress(json.dumps(rec,allow_nan=False).encode())
        client.put_object(Bucket=bucket,Key=f"bull-bounce/{day}/{rec['id']}.json.gz",
                          Body=body,ContentType="application/json",ContentEncoding="gzip")
        return True

    def sheets(self):
        import gspread
        from google.oauth2.service_account import Credentials
        from crash_sheets_dashboard import DEFAULT_EMA_FILTER_ID
        raw=os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON","").strip()
        if not raw:return False
        sid=os.getenv("CRASH_SHEETS_TARGET_ID") or DEFAULT_EMA_FILTER_ID
        scope=["https://www.googleapis.com/auth/spreadsheets"]
        creds=(Credentials.from_service_account_info(json.loads(raw),scopes=scope) if raw.startswith("{")
               else Credentials.from_service_account_file(raw,scopes=scope))
        book=gspread.authorize(creds).open_by_key(sid)
        try: tab=book.worksheet("Bull Bounce")
        except gspread.WorksheetNotFound: tab=book.add_worksheet(title="Bull Bounce",rows=1500,cols=20)
        keys=["id","symbol","confirmation_ms","gain_pct","rvol","atr14","pullback_low","impulse_high",
              "entry","target","status","return_pct","max_drawdown_pct","max_upside_pct","stop_touched","closed_ms","live_dispatch"]
        rows=[keys]
        for rec in sorted(self.state["records"].values(),key=lambda r:r["confirmation_ms"],reverse=True)[:1000]:
            rows.append([datetime.fromtimestamp(rec[k]/1000,timezone.utc).isoformat()
                         if k.endswith("_ms") and rec.get(k) else rec.get(k,"") for k in keys])
        tab.update(range_name="A1",values=rows)
        self.log("[BULL BOUNCE SHEETS] rows=%d"%(len(rows)-1))
        return True

    def publish(self,now):
        if now<self.next_publish:return
        self.next_publish=now+900
        for r in self.state["records"].values():
            # Only archive changed status, and final outcomes; retry on failure.
            if r.get("archived_status")==r["status"]:continue
            try:
                if self.archive(r):
                    r["archived_status"]=r["status"]
                    self.save()
                    self.log("[BULL BOUNCE R2] %s %s"%(r["symbol"],r["status"]))
            except Exception as e:
                self.log("[BULL BOUNCE R2 ERR] "+type(e).__name__)
                break
        if self.dirty:
            try:
                if self.sheets():self.dirty=False
            except Exception as e:self.log("[BULL BOUNCE SHEETS ERR] "+type(e).__name__)

    def offer_live(self,rec,now_ms):
        """Only a newly detected pending record and its prospective live WS open."""
        if rec.get("status")!="PENDING" or rec.get("live_dispatch") or rec.get("detected_ms",0)<self.started_ms:
            return
        planned=rec["next_ms"]
        if now_ms<planned:
            return
        if now_ms-planned>120000:
            rec["live_dispatch"]="EXPIRED"
            self.save(); self.dirty=True
            self.log("[BULL BOUNCE LIVE] %s EXPIRED_NO_FRESH_OPEN"%rec["symbol"])
            return
        event=self.socket.opening(rec["symbol"])
        if not event or event[0]!=planned:
            return
        _, opening, observed=event
        if observed>now_ms:
            return
        # Persist attempt before invoking shared queue. Never replay after restart.
        rec["live_dispatch"]="ATTEMPTED"
        self.save(); self.dirty=True
        try:
            import bull_pattern_entry_policy as entries
            candidate=entries.bounce_candidate(rec,opening,observed)
            accepted=entries.offer(candidate,now_ms/1000)
            rec["live_dispatch"]="QUEUED" if accepted else "REJECTED"
        except Exception as exc:
            rec["live_dispatch"]="ERROR"
            self.log("[BULL BOUNCE LIVE ERR] "+type(exc).__name__)
        self.save()
        self.log("[BULL BOUNCE LIVE] %s %s"%(rec["symbol"],rec["live_dispatch"]))
        try:
            import bull_pattern_entry_policy as entries
            entries.notify_limit_signal(rec["symbol"], "Bull Bounce", "15m",
                                        opening, rec["live_dispatch"]=="QUEUED")
        except Exception as exc:
            self.log("[BULL BOUNCE LIMIT NOTICE ERR] "+type(exc).__name__)

    def tick(self,now):
        ms=int(now*1000)
        tickers=self.snapshot(now)
        records=self.state["records"]
        active={r["symbol"]:r for r in records.values() if r["status"] in ("PENDING","OPEN")}
        if now>=self.next_select:
            self.next_select=now+180
            if tickers:
                self.selected=[t["symbol"] for t in select(tickers,self.market())]
            self.socket.reconcile(set(self.selected)|set(active))
        current={t["symbol"]:t for t in tickers}
        today=ms//DAY*DAY
        # Progress even if a symbol leaves the gain band. Only contiguous real Binance candles.
        for sym,r in active.items():
            self.offer_live(r,ms)
            previous=r["status"]
            if progress(r,self.socket.read(sym),ms):
                self.save();self.dirty=True
                if r["status"]!=previous:self.log("[BULL BOUNCE PAPER] %s %s"%(sym,r["status"]))
        active={r["symbol"]:r for r in records.values() if r["status"] in ("PENDING","OPEN")}
        # One low-priority REST call per minute, gaps/active first; WS handles normal tracking.
        if now>=self.next_rest:
            self.next_rest=now+60
            jobs=[]
            for sym,r in active.items():
                rows=self.socket.read(sym)
                if ms>=r["next_ms"]+STEP+30_000 and not any(b[0]==r["next_ms"] for b in rows):
                    jobs.append((sym,"5m"))
            syms=self.selected
            if syms:
                offset=self.rest_cursor%len(syms)
                self.rest_cursor+=1
                for sym in syms[offset:]+syms[:offset]:
                    daily=self.state["daily"].get(sym,{})
                    if daily.get("day")!=today and now>=self.daily_retry.get(sym,0):
                        jobs.append((sym,"1d"))
                    rows=self.socket.read(sym)
                    if len(rows)<12 or rows[-1][0]+2*STEP<ms or not contiguous(rows[-12:],STEP):
                        jobs.append((sym,"5m"))
            if jobs and paper_rest_available():
                sym,tf=jobs[0]
                try:
                    rows=self.get(sym,tf,ms)
                    if tf=="1d":
                        metrics=daily_metrics(rows,today)
                        self.daily_retry[sym]=now+3600
                        if metrics:
                            self.state["daily"][sym]=metrics
                            self.save()
                    else:self.socket.add(sym,rows)
                except PaperRestDeferred as e:
                    self.next_rest=max(self.next_rest,now+min(e.wait,3600))
                    self.log("[BULL BOUNCE REST DEFERRED] "+e.reason)
                except Exception as e:self.log("[BULL BOUNCE REST ERR] "+type(e).__name__)
        # New entries only from a freshly closed candle and a fresh current ticker.
        # Freeze the planned fill at a FUTURE open, never backdate it.
        now=time.time()
        ms=int(now*1000)
        current={t["symbol"]:t for t in self.snapshot(now)}
        for sym in self.selected:
            if len(active)>=MAX_ACTIVE:break
            if sym in active or sym not in current:continue
            t=current[sym]
            try:
                gain=float(t["priceChangePercent"])
                vol=float(t["volume"])
                daily=self.state["daily"].get(sym,{})
                if daily.get("day")!=today or not 10<=gain<=20:continue
                rvol=vol/daily["avg_volume"]
                if not math.isfinite(rvol) or rvol<5:continue
            except (TypeError,KeyError,ValueError,ZeroDivisionError):continue
            bars=self.socket.read(sym)
            if not bars or not 0<=ms-bars[-1][0]-STEP<=90_000:continue
            if self.last_checked.get(sym)==bars[-1][0]:continue
            self.last_checked[sym]=bars[-1][0]
            m=setup(bars)
            if not m:continue
            key=f"{sym}-{m['setup_ms']}"
            if key in records:continue
            rec=dict(m,id=key,symbol=sym,version=VERSION,mode="PAPER_ONLY",gain_pct=gain,
                     rvol=rvol,atr14=daily["atr14"],status="PENDING",
                     detected_ms=ms,next_ms=(ms//STEP+1)*STEP)
            records[key]=rec
            active[sym]=rec
            self.save();self.dirty=True
            self.log("[BULL BOUNCE PAPER] %s PENDING gain=%.2f rvol=%.2f"%(sym,gain,rvol))
        self.publish(now)
        try:
            if self.followup is not None:self.followup.tick(self,now)
        except Exception as exc:self.log("[BULL BOUNCE FOLLOWUP ERR] "+type(exc).__name__)
        if now>=self.next_log:
            self.next_log=now+900
            self.log("[BULL BOUNCE] candidates=%d active=%d records=%d | PAPER_WITH_LIVE_POLICY"%
                     (len(self.selected),len(active),len(records)))

    def loop(self):
        while True:
            try:self.tick(time.time())
            except Exception as e:self.log("[BULL BOUNCE ERR] "+type(e).__name__)
            time.sleep(10)

    def start(self):
        threading.Thread(target=self.socket.loop,name="bull-bounce-ws",daemon=True).start()
        threading.Thread(target=self.loop,name="bull-bounce-paper",daemon=True).start()
        self.log("[BULL BOUNCE] ACTIVE | paper + shared live policy | gain 10-20% | RVOL>=5 | TP 1% | shared paper REST budget")
        return self

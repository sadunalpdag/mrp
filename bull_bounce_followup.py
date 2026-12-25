"""Unlimited paper-only Bull Bounce follow-up; independent of the 8h detector."""
import hashlib
import io
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

STEP = 300_000
HOURS = (8, 24, 48, 72)
CONTEXT = tuple(f"{coin}_{tf}_{kind}" for coin in ("BTC","ETH") for tf in ("15m","1h") for kind in ("ST","STMA"))
KEYS = ["id","symbol","signal_ms","detected_ms","legacy_status","gain_pct","rvol",
        "entry_ms","entry","target","status","cursor_ms","tp_ms","mae_pct","last_price",
        "invalid_entry","gap","context_new",*CONTEXT,"h8","h24","h48","h72"]
INTS = {"signal_ms","detected_ms","entry_ms","cursor_ms","tp_ms"}
FLOATS = {"gain_pct","rvol","entry","target","mae_pct","last_price"}
BOOLS = {"invalid_entry","gap","context_new"}


def seed(rec, activation):
    """Use only recorded 5m observations; backfill unfilled legacy entries from their planned open."""
    valid = rec.get("entry") is not None
    detected = rec.get("detected_ms")
    cursor = rec.get("next_ms") if valid else ((detected//STEP+1)*STEP if detected is not None else rec.get("next_ms"))
    entry = rec.get("entry") if valid else None
    hit = rec.get("closed_ms") if rec["status"] == "TP" and valid else None
    return dict(id=rec["id"],symbol=rec["symbol"],signal_ms=rec["confirmation_ms"],
                detected_ms=detected,legacy_status=rec["status"],gain_pct=rec.get("gain_pct"),rvol=rec.get("rvol"),
                entry_ms=rec.get("entry_ms") if valid else None,entry=entry,
                target=entry*1.01 if valid else None,status="TP" if hit else "TRACKING" if valid else "WAITING",
                cursor_ms=cursor,tp_ms=hit,mae_pct=rec.get("max_drawdown_pct",0.0) if valid else None,
                last_price=rec.get("last_price"),invalid_entry=rec["status"]=="INVALIDATED",
                gap=False,context_new=detected is not None and detected>=activation)


def advance(row, bars, now_ms, support):
    """Never skip missing candles. No stop/timeout. Stop on first +1% price touch."""
    if row["status"]=="TP" or row["cursor_ms"] is None:return False
    changed=False
    for b in bars:
        cursor=row["cursor_ms"]
        if b[0]<cursor:continue
        if b[0]!=cursor or b[0]+STEP>now_ms:break
        if row["entry"] is None:
            row.update(entry=b[1],target=b[1]*1.01,entry_ms=b[0],mae_pct=0.0,
                       invalid_entry=b[1]<=support,status="TRACKING")
        row["mae_pct"]=min(row["mae_pct"],100*(b[3]/row["entry"]-1))
        row.update(last_price=b[4],cursor_ms=b[0]+STEP,gap=False)
        changed=True
        if b[2]>=row["target"]:
            row.update(status="TP",tp_ms=b[0]+STEP)
            break
    # Data gaps remain retryable and never count as a miss until the full window is observed.
    waiting=row["status"]!="TP" and row["cursor_ms"]+2*STEP<=now_ms
    if waiting!=row["gap"]:
        row["gap"]=waiting;changed=True
    return changed


def horizon(row,hours):
    start=row.get("entry_ms")
    if start is None:return "PENDING"
    cutoff=start+hours*3600_000
    hit=row.get("tp_ms")
    if hit is not None and hit<=cutoff:return "TP"
    if (row.get("cursor_ms") or 0)>=cutoff:return "NO_TP"
    return "PENDING"


def output(row):
    return {**{k:row.get(k) for k in KEYS},**{f"h{h}":horizon(row,h) for h in HOURS}}


def st_pair(rows,boundary,width):
    """Same ATR10 x3 and EMA100 +/- 0.5 ATR as the MRP BTC/ETH spot panel."""
    if len(rows)<200:raise ValueError("insufficient trend candles")
    atr=0.0;prev=ema=None
    bands=[(None,None,"BUY"),(None,None,"BUY")]
    for i,b in enumerate(rows):
        t=boundary-(len(rows)-i)*width
        h,l,c=map(float,b[2:5])
        if int(b[0])!=t or int(b[6])!=t+width-1 or not all(map(math.isfinite,(h,l,c))) or not 0<l<=c<=h:
            raise ValueError("invalid or missing trend candle")
        ema=c if ema is None else ema+(c-ema)*2/101
        tr=h-l if prev is None else max(h-l,abs(h-prev),abs(l-prev))
        atr=atr+tr/10 if i<10 else .9*atr+.1*tr
        if i>=9:
            new=[]
            for (lower,upper,side),(lo,hi) in zip(bands,(((h+l)/2-3*atr,(h+l)/2+3*atr),(ema-.5*atr,ema+.5*atr))):
                if lower is not None:
                    if side=="SELL" and c>upper:side="BUY"
                    elif side=="BUY" and c<lower:side="SELL"
                    if prev>lower:lo=max(lo,lower)
                    if prev<upper:hi=min(hi,upper)
                new.append((lo,hi,side))
            bands=new
        prev=c
    return bands[0][2],bands[1][2]


class Followup:
    def __init__(self,directory,log):
        self.path=Path(directory)/"bull_bounce"/"followup_v2.json"
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(activation=int(time.time()*1000),rows={},dirty_days=[])
        self.log=log
        self.next_rest=self.next_context=self.next_publish=0
        self.rest_cursor=0;self.context_retry={};self.cache={}
        self.sheet_dirty=True
        self.save()

    def save(self):
        tmp=self.path.with_suffix(".tmp")
        with tmp.open("w") as f:
            json.dump(self.state,f,allow_nan=False,separators=(",",":"))
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,self.path)

    def changed(self,row):
        day=datetime.fromtimestamp(row["signal_ms"]/1000,timezone.utc).strftime("%Y/%m/%d")
        if day not in self.state["dirty_days"]:self.state["dirty_days"].append(day)
        self.sheet_dirty=True

    def context(self,now):
        # One spot request per 10s, keyed to the last candle closed at the SIGNAL, not current time.
        if now<self.next_context:return False
        self.next_context=now+10
        import requests
        for row in reversed(list(self.state["rows"].values())):
            if not row["context_new"]:continue
            for coin in ("BTC","ETH"):
                for tf,width in (("15m",900_000),("1h",3_600_000)):
                    name=f"{coin}_{tf}_"
                    if row.get(name+"ST") in ("BUY","SELL") and row.get(name+"STMA") in ("BUY","SELL"):continue
                    end=row["signal_ms"]//width*width
                    k=(coin,tf,end)
                    if k not in self.cache:
                        if now<self.context_retry.get(k,0):continue
                        self.context_retry[k]=now+300
                        try:
                            response=requests.get("https://data-api.binance.vision/api/v3/klines",
                                params={"symbol":coin+"USDT","interval":tf,"limit":1000,"endTime":end-1},timeout=10)
                            response.raise_for_status()
                            self.cache[k]=st_pair(response.json(),end,width)
                            if len(self.cache)>256:self.cache.pop(next(iter(self.cache)))
                        except Exception as exc:
                            self.log("[BULL BOUNCE FOLLOWUP ST] "+type(exc).__name__)
                            return False
                    # Same exact closed boundary for all signals using it.
                    for other in self.state["rows"].values():
                        if other["context_new"] and other["signal_ms"]//width*width==end:
                            other[name+"ST"],other[name+"STMA"]=self.cache[k]
                            self.changed(other)
                    return True
        return False

    def tick(self,observer,now):
        ms=int(now*1000);dirty=False
        rows=self.state["rows"]
        original=observer.state["records"]
        for ident,rec in original.items():
            if ident not in rows:
                rows[ident]=seed(rec,self.state["activation"])
                self.changed(rows[ident]);dirty=True
            row=rows[ident]
            if row["legacy_status"]!=rec["status"]:
                row["legacy_status"]=rec["status"];self.changed(row);dirty=True
            if row["status"]!="TP" and advance(row,observer.socket.read(row["symbol"]),ms,rec["pullback_low"]):
                self.changed(row);dirty=True
        # Bounded historical repair, including old inactive symbols. Never add unbounded WS streams.
        if now>=self.next_rest:
            self.next_rest=now+90
            overdue=[r for r in rows.values() if r["status"]!="TP" and r["gap"] and r["cursor_ms"] is not None]
            if overdue:
                # Fair rotation across unresolved records; one page per request.
                row=overdue[self.rest_cursor%len(overdue)];self.rest_cursor+=1
                try:
                    from crash_paper_rest_priority import paper_get,paper_rest_available,PaperRestDeferred
                    if paper_rest_available():
                        import requests
                        from bull_bounce import URL,bar
                        resp=paper_get(requests,URL,{"symbol":row["symbol"],"interval":"5m","limit":500,"startTime":row["cursor_ms"]},timeout=10)
                        resp.raise_for_status()
                        bars=sorted({b[0]:b for x in resp.json() if (b:=bar(x,STEP,ms))}.values())
                        for x in overdue:
                            if x["symbol"]==row["symbol"] and advance(x,bars,ms,original[x["id"]]["pullback_low"]):
                                self.changed(x);dirty=True
                except PaperRestDeferred as exc:
                    self.next_rest=max(self.next_rest,now+min(exc.wait,3600))
                except Exception as exc:self.log("[BULL BOUNCE FOLLOWUP REST] "+type(exc).__name__)
        dirty=self.context(now) or dirty
        if dirty:self.save()
        if now>=self.next_publish:
            self.next_publish=now+900
            self.publish()

    def publish(self):
        data=sorted((output(r) for r in self.state["rows"].values()),key=lambda r:r["signal_ms"],reverse=True)
        if self.sheet_dirty:
            try:
                self.sheets(data);self.sheet_dirty=False
                self.log("[BULL BOUNCE FOLLOWUP SHEETS] rows=%d"%len(data))
            except Exception as exc:self.log("[BULL BOUNCE FOLLOWUP SHEETS ERR] "+type(exc).__name__)
        try:
            self.archive(data)
        except Exception as exc:self.log("[BULL BOUNCE FOLLOWUP R2 ERR] "+type(exc).__name__)

    def sheets(self,data):
        import gspread
        from google.oauth2.service_account import Credentials
        from crash_sheets_dashboard import DEFAULT_EMA_FILTER_ID
        raw=os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON","").strip()
        if not raw:raise ValueError("missing sheets config")
        scopes=["https://www.googleapis.com/auth/spreadsheets"]
        creds=Credentials.from_service_account_info(json.loads(raw),scopes=scopes) if raw.startswith("{") else Credentials.from_service_account_file(raw,scopes=scopes)
        book=gspread.authorize(creds).open_by_key(os.getenv("CRASH_SHEETS_TARGET_ID") or DEFAULT_EMA_FILTER_ID)
        try:tab=book.worksheet("Bull Bounce Takip")
        except gspread.WorksheetNotFound:
            tab=book.add_worksheet(title="Bull Bounce Takip",rows=max(1000,len(data)+1),cols=len(KEYS));tab.freeze(rows=1)
        if tab.row_count<len(data)+1 or tab.col_count<len(KEYS):
            tab.resize(rows=max(tab.row_count,len(data)+101),cols=max(tab.col_count,len(KEYS)))
        tab.update(range_name="A1",values=[KEYS]+[[r[k] if r[k] is not None else "" for k in KEYS] for r in data])

    def archive(self,data):
        if not self.state["dirty_days"]:return
        from btc_hourly_direction import _r2_client
        client,bucket=_r2_client()
        if not client:raise ValueError("missing R2 config")
        import pyarrow as pa
        import pyarrow.parquet as pq
        schema=pa.schema([(k,pa.int64() if k in INTS else pa.float64() if k in FLOATS else pa.bool_() if k in BOOLS else pa.string()) for k in KEYS])
        for day in self.state["dirty_days"][:]:
            selected=[r for r in data if datetime.fromtimestamp(r["signal_ms"]/1000,timezone.utc).strftime("%Y/%m/%d")==day]
            buf=io.BytesIO()
            pq.write_table(pa.Table.from_pylist(selected,schema=schema),buf,compression="zstd")
            body=buf.getvalue()
            key=f"bull-bounce-followup/v2/{day}/records.parquet"
            client.put_object(Bucket=bucket,Key=key,Body=body,ContentType="application/vnd.apache.parquet",
                              Metadata={"sha256":hashlib.sha256(body).hexdigest()})
            self.state["dirty_days"].remove(day);self.save()
            self.log("[BULL BOUNCE FOLLOWUP R2] %s rows=%d"%(day,len(selected)))

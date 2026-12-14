"""Paper-only candle learning; consumes the existing detector boards."""
import gzip
import hashlib
import json
import logging
import os
import re
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import formation_paper_ohlcv as candles

LOG=logging.getLogger(__name__)
CANDLE_LEARNING_ENABLED = False  # Paused; keep database and Sheets history intact.
BAR=900000
PARIS=ZoneInfo("Europe/Paris")
HOURS=(8,24)
HEAD=["ID","Coin","Group","Pattern","TF","Direction","State at signal","Entry UTC","Entry","Horizon h","Status","TP +1%","TP minutes (bar close)","Return %","Max up %","Max down %","Bars"]

def db():
    root=Path(os.getenv("DATA_DIR","/data"))
    root.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(root/"candle_learning.sqlite3",timeout=10)
    c.row_factory=sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, symbol TEXT, grp TEXT,
      pattern TEXT, tf TEXT, direction TEXT, state TEXT, entry_ms INTEGER, entry REAL,
      horizon INTEGER, done INTEGER DEFAULT 0, tp_min REAL, ret REAL, up REAL, down REAL,
      bars INTEGER, dirty INTEGER DEFAULT 1)""")
    c.execute("CREATE TABLE IF NOT EXISTS archives(day TEXT PRIMARY KEY, done INTEGER)")
    return c

def ingest(board,tf,now):
    if not CANDLE_LEARNING_ENABLED:
        return
    from candlestick_paper import _number,_ms
    count=0
    with db() as c:
        for row in board:
            if not isinstance(row,dict) or row.get("exchange")!="binance-futures" or row.get("tf")!=tf:
                continue
            item=row.get("item")
            if not isinstance(item,dict):
                continue
            name=str(item.get("name") or "").strip()
            symbol=str(row.get("symbol") or "")
            price=_number(row.get("price"))
            if not name or not price or not re.fullmatch(r"[A-Z0-9]{2,30}USDT",symbol):
                continue
            raw=re.sub(r"[^a-z]","",name.lower())
            grp={"hammer":"Hammer","morningstar":"Morning Star"}.get(raw,"Other")
            bars=item.get("candles")
            anchor=_ms(item.get("completedAt"))
            if not anchor and isinstance(bars,list) and bars and isinstance(bars[-1],dict):
                anchor=_ms(bars[-1].get("openTime"))
            # Without a stable candle timestamp, deduplicate on the timeframe bucket.
            frame_ms={"15m":BAR,"1h":4*BAR,"4h":16*BAR,"1d":96*BAR}[tf]
            stamp=_ms(row.get("computedAt")) or now
            anchor=anchor or stamp//frame_ms*frame_ms
            if anchor>now+60000 or now-anchor>max(86400000,frame_ms):
                continue
            direction=str(item.get("direction") or "")
            state=str(item.get("state") or "")
            for h in HOURS:
                ident=hashlib.sha256(f"{symbol}|{tf}|{raw}|{anchor}|{h}".encode()).hexdigest()[:24]
                cur=c.execute("""INSERT OR IGNORE INTO cases(id,symbol,grp,pattern,tf,direction,state,
                  entry_ms,entry,horizon) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                  (ident,symbol,grp,name,tf,direction,state,now,price,h))
                count+=cur.rowcount
    LOG.warning("[CANDLE LEARNING] tf=%s board=%s new_horizon_rows=%s",tf,len(board),count)

def outcome(rows,entry,entry_ms):
    hit=next((b[0]+BAR-entry_ms for b in rows if b[2]>=entry*1.01),None)
    return (hit/60000 if hit is not None else None,
            (rows[-1][4]/entry-1)*100,
            (max(b[2] for b in rows)/entry-1)*100,
            (min(b[3] for b in rows)/entry-1)*100,len(rows))

def settle(c,now):
    if not CANDLE_LEARNING_ENABLED:
        return
    for r in c.execute("SELECT * FROM cases WHERE done=0 AND entry_ms+horizon*3600000<=? ORDER BY entry_ms",(now,)).fetchall():
        start=(r["entry_ms"]+BAR-1)//BAR*BAR
        end=(r["entry_ms"]+r["horizon"]*3600000)//BAR*BAR
        rows,complete=candles.window(r["symbol"],start,end)
        if not complete or not rows:
            continue
        c.execute("UPDATE cases SET done=1,tp_min=?,ret=?,up=?,down=?,bars=?,dirty=1 WHERE id=?",
                  (*outcome(rows,r["entry"],r["entry_ms"]),r["id"]))
    c.commit()

def sync(c):
    if not CANDLE_LEARNING_ENABLED:
        return
    if not c.execute("SELECT 1 FROM cases WHERE dirty=1 LIMIT 1").fetchone():
        return
    import gspread
    from google.oauth2.service_account import Credentials
    from crash_sheets_dashboard import DEFAULT_EMA_FILTER_ID
    raw=os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON","").strip()
    if not raw:
        return
    scopes=["https://www.googleapis.com/auth/spreadsheets"]
    cred=Credentials.from_service_account_info(json.loads(raw),scopes=scopes) if raw.startswith("{") else Credentials.from_service_account_file(raw,scopes=scopes)
    book=gspread.authorize(cred).open_by_key(os.getenv("CANDLESTICK_PAPER_SHEETS_ID") or os.getenv("CRASH_SHEETS_TARGET_ID") or DEFAULT_EMA_FILTER_ID)
    try:
        tab=book.worksheet("Candle Learning")
    except gspread.WorksheetNotFound:
        tab=book.add_worksheet(title="Candle Learning",rows=1000,cols=26)
    ids=tab.col_values(1)
    if not ids:
        tab.update(range_name="A1",values=[HEAD])
        ids=["ID"]
    idx={v:i+1 for i,v in enumerate(ids)}
    pending=c.execute("SELECT * FROM cases WHERE dirty=1 ORDER BY entry_ms LIMIT 500").fetchall()
    updates=[]
    additions=[]
    for r in pending:
        row=[r["id"],r["symbol"],r["grp"],r["pattern"],r["tf"],r["direction"],r["state"],
             datetime.fromtimestamp(r["entry_ms"]/1000,timezone.utc).isoformat(),r["entry"],r["horizon"],
             "DONE" if r["done"] else "PENDING","YES" if r["tp_min"] is not None else ("NO" if r["done"] else ""),
             *[r[k] if r[k] is not None else "" for k in ("tp_min","ret","up","down","bars")]]
        if r["id"] in idx:
            n=idx[r["id"]]
            updates.append({"range":f"A{n}:Q{n}","values":[row]})
        else:
            additions.append(row)
    if updates:
        tab.batch_update(updates)
    if additions:
        tab.append_rows(additions,value_input_option="RAW",table_range="A1:Q1")
    stats=[["Group","Pattern","TF","Hours","Completed","TP hits","TP %","Avg TP min"]]
    for r in c.execute("""SELECT grp,pattern,tf,horizon,count(*) n,count(tp_min) hits,avg(tp_min) avg_tp
                           FROM cases WHERE done=1 GROUP BY grp,pattern,tf,horizon"""):
        stats.append([r["grp"],r["pattern"],r["tf"],r["horizon"],r["n"],r["hits"],100*r["hits"]/r["n"],r["avg_tp"] if r["avg_tp"] is not None else ""])
    if len(stats)>tab.row_count:
        tab.add_rows(len(stats)-tab.row_count)
    tab.update(range_name="S1",values=stats)
    c.executemany("UPDATE cases SET dirty=0 WHERE id=?",[(r["id"],) for r in pending])
    c.commit()

def archive(c,now):
    if not CANDLE_LEARNING_ENABLED:
        return
    from btc_hourly_direction import _r2_client
    today=datetime.fromtimestamp(now/1000,PARIS).date()
    days={(today-timedelta(days=i)).isoformat() for i in (0,1,2)}
    days.update(r["day"] for r in c.execute("SELECT day FROM archives WHERE done=0"))
    for day in sorted(days):
        old=c.execute("SELECT done FROM archives WHERE day=?",(day,)).fetchone()
        if old and old["done"]:
            continue
        start=datetime.fromisoformat(day).replace(tzinfo=PARIS)
        a=int(start.timestamp()*1000)
        b=int((start+timedelta(days=1)).timestamp()*1000)
        rows=[dict(r) for r in c.execute("SELECT * FROM cases WHERE entry_ms>=? AND entry_ms<?",(a,b))]
        if not rows:
            continue
        client,bucket=_r2_client()
        if not client:
            return
        payload=json.dumps({"schema":"candle_learning_v1","day_paris":day,"records":rows},allow_nan=False).encode()
        client.put_object(Bucket=bucket,Key=f"candle-learning/daily/{day[:4]}/{day[5:7]}/{day}.json.gz",Body=gzip.compress(payload),ContentType="application/json",ContentEncoding="gzip")
        done=int(day!=today.isoformat() and all(r["done"] for r in rows))
        c.execute("INSERT OR REPLACE INTO archives VALUES(?,?)",(day,done))
        c.commit()

def step(now):
    if not CANDLE_LEARNING_ENABLED:
        return
    with db() as c:
        settle(c,now)
        for fn,args in ((sync,(c,)),(archive,(c,now))):
            try:
                fn(*args)
            except Exception:
                LOG.exception("[CANDLE LEARNING] output deferred")

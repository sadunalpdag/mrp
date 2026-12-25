"""Independent paper-only 8/24/36/48/72h TP and adverse-excursion research.

Existing strategy outcomes, detection, order routing and archives are untouched.
Use closed 15m candles from the original venue; never substitute another venue.
A TP-candle extreme is conservative because intrabar order is unknown.
"""
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from formation_paper_ohlcv import window as binance_window, STEP

HOURS = (8, 24, 36, 48, 72)
# Append the new sheet columns so existing readers retain their original positions.
SHEET_HOURS = (8, 24, 48, 72, 36)
HOUR = 3600000
DAY = 24 * HOUR
TITLE = "SANAL_UZUN_TAKIP"
HEADERS = ["Source", "ID", "Coin", "Pattern", "TF", "Direction", "Entry UTC ms",
           "Entry", "Target", "V2 selection", "BTC ST", "BTC STMA", "ETH ST", "ETH STMA",
           "Initial status", "Position", "First TP UTC ms"] + [
               name for h in SHEET_HOURS for name in (f"TP {h}h", f"MAE {h}h %")]
MAX_ATTEMPTS = 100
FINAL = {"TP", "NO_TP"}

def num(value):
    try:
        v = float(value)
        return v if math.isfinite(v) and v > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None

def context(raw):
    try:
        b = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        b = None
    return ((b or {}).get("st", ""), (b or {}).get("ma", "")) if isinstance(b, dict) else ("","")

def selected(value):
    return "YES" if str(value).lower() in ("true", "yes", "1") else "NO" if str(value).lower() in ("false", "no", "0") else ""

def open_ro(root, name):
    p = Path(root).resolve() / name
    return sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=10)

def source_rows(root, cutoff):
    """Only existing virtual entries, not detections with no price or live orders."""
    root = Path(root)
    if (root / "bull_pattern_research.sqlite3").exists():
        with closing(open_ro(root, "bull_pattern_research.sqlite3")) as db:
            for ident,sym,kind,tf,t,entry,target,raw in db.execute(
                "SELECT id,symbol,kind,tf,entry_ms,entry,target,payload FROM patterns WHERE entry_ms>=?", (cutoff,)):
                try:
                    p=json.loads(raw)
                except (TypeError,ValueError):
                    continue
                if kind not in ("bull-flag","bull-pennant","bear-flag","bear-pennant"):
                    continue
                yield ("Pattern",ident,sym,kind,tf,"SELL" if kind.startswith("bear") else "BUY",t,entry,target,
                       selected(p.get("v2_match")),*context(p.get("btc_virtual")),*context(p.get("eth_context")),
                       p.get("initial_status",""),p.get("initial_position",p.get("position","")),None)
    if (root / "candlestick_paper.sqlite3").exists():
        with closing(open_ro(root,"candlestick_paper.sqlite3")) as db:
            cols={r[1] for r in db.execute("PRAGMA table_info(signals)")}
            extras=",".join(c if c in cols else "NULL" for c in ("v2_match","btc_virtual","eth_context"))
            for ident,sym,kind,tf,t,entry,target,tp,sel,btc,eth in db.execute(
                "SELECT id,symbol,pattern,tf,entry_ms,entry,target,tp_ms,"+extras+" FROM signals WHERE entry_ms>=?",(cutoff,)):
                if kind in ("Hammer","Morning Star"):
                    yield ("Candle",ident,sym,kind,tf,"BUY",t,entry,target,selected(sel),*context(btc),*context(eth),"confirmed","",tp)
    if (root / "st20_paper_v2.sqlite").exists():
        with closing(open_ro(root,"st20_paper_v2.sqlite")) as db:
            for ident,sym,tf,t,side,entry,target,bs,bm,es,em in db.execute(
                "SELECT id,symbol,tf,t,direction,price,target,btc_st,btc_ma,eth_st,eth_ma FROM signals WHERE t>=?",(cutoff,)):
                yield ("ST20",ident,sym,"ST dönüşü",tf,side,t,entry,target,"",bs,bm,es,em,"","",None)

def connect(root):
    db=sqlite3.connect(Path(root)/"paper_horizon_v2.sqlite3",timeout=15)
    db.row_factory=sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value INTEGER);
    CREATE TABLE IF NOT EXISTS signals(
      source TEXT,id TEXT,symbol TEXT,pattern TEXT,tf TEXT,side TEXT,entry_ms INTEGER,
      entry REAL,target REAL,selection TEXT,btc_st TEXT,btc_ma TEXT,eth_st TEXT,eth_ma TEXT,
      status TEXT,position,known_tp INTEGER,last_attempt INTEGER DEFAULT 0,
      PRIMARY KEY(source,id));
    CREATE TABLE IF NOT EXISTS results(
      source TEXT,id TEXT,h INTEGER,outcome TEXT,mae REAL,tp_ms INTEGER,
      PRIMARY KEY(source,id,h));
    """)
    return db

def ingest(db,root,now):
    # Bootstrap only the preceding 72h; subsequent records are retained in SQLite.
    db.execute("INSERT OR IGNORE INTO meta VALUES('start',?)",(now-3*DAY,))
    cutoff=db.execute("SELECT value FROM meta WHERE key='start'").fetchone()[0]
    for row in source_rows(root,max(cutoff,now-21*DAY)):
        source,ident,sym,kind,tf,side,t,entry,target,*tail=row
        entry,target=num(entry),num(target)
        if not entry or not target or not isinstance(t,int) or not cutoff<=t<=now or not isinstance(sym,str) or not sym.endswith("USDT"):
            continue
        if not (side=="BUY" and target>entry or side=="SELL" and target<entry):
            continue
        tail[-2]=tail[-2] if type(tail[-2]) in (int,float) and math.isfinite(tail[-2]) else ""
        tail[-1]=tail[-1] if type(tail[-1]) is int else None
        db.execute("""INSERT INTO signals(source,id,symbol,pattern,tf,side,entry_ms,entry,target,selection,btc_st,btc_ma,eth_st,eth_ma,status,position,known_tp)
                      VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                      ON CONFLICT(source,id) DO UPDATE SET known_tp=COALESCE(excluded.known_tp,signals.known_tp)""",
                   (source,ident,sym,kind,tf,side,t,entry,target,*tail))
    db.commit()

def bybit_window(root,symbol,start,end):
    try:
        with closing(open_ro(root,"st20_paper_v2.sqlite")) as db:
            bars=db.execute("SELECT t,high,low,close FROM paper_bars WHERE symbol=? AND t>=? AND t<? ORDER BY t",(symbol,start,end)).fetchall()
    except (sqlite3.Error,OSError):
        return [],False
    return [[t,h,l] for t,h,l,c in bars], [b[0] for b in bars]==list(range(start,end,STEP))

def read_window(root,source,symbol,start,end,reader):
    if end<=start:return [],True
    if source=="ST20":
        return bybit_window(root,symbol,start,end)
    bars,complete=reader(symbol,start,end)
    return [[b[0],b[2],b[3]] for b in bars],complete

def bounds(source,entry,hours):
    """Retain each original paper strategy's 15m-window convention."""
    start=(entry+STEP-1)//STEP*STEP
    end=(entry+hours*HOUR)//STEP*STEP
    if source=="Pattern":end=start+hours*HOUR
    return start,end

def evaluate(bars,side,entry,target,previous_mae=None,known_tp=None):
    """Worst return through first hit candle; no post-TP price affects MAE."""
    mae=previous_mae
    for t,high,low in bars:
        adverse=(low/entry-1)*100 if side=="BUY" else (1-high/entry)*100
        mae=min(0.0,adverse,mae if mae is not None else 0.0)
        if (high>=target if side=="BUY" else low<=target) or (known_tp is not None and t<=known_tp<t+STEP):
            return "TP",round(mae,6),known_tp if known_tp is not None and t<=known_tp<t+STEP else t+STEP-1
    if known_tp is not None:
        return "TP",round(mae,6) if mae is not None else None,known_tp
    return "NO_TP",round(mae,6) if mae is not None else None,None

def advance(db,root,now,reader=binance_window):
    cutoff=now-21*DAY
    all_signals=db.execute("SELECT * FROM signals WHERE entry_ms>=? ORDER BY last_attempt,entry_ms",(cutoff,)).fetchall()
    attempts=0
    for s in all_signals:
        key=(s["source"],s["id"])
        done={r["h"]:r for r in db.execute("SELECT * FROM results WHERE source=? AND id=?",key)}
        prev=None
        for h in HOURS:
            if h in done and done[h]["outcome"] in FINAL:
                prev=done[h]
                continue
            if prev is not None and prev["outcome"]=="TP":
                db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?)",(*key,h,"TP",prev["mae"],prev["tp_ms"]))
                continue
            start,end=bounds(s["source"],s["entry_ms"],h)
            if prev is not None:
                start=bounds(s["source"],s["entry_ms"],prev["h"])[1]
            if now<max(end,s["entry_ms"]+h*HOUR+(STEP if s["source"]=="Candle" else 0)) or attempts>=MAX_ATTEMPTS:
                break
            known=s["known_tp"] if s["source"]=="Candle" and s["known_tp"] and s["entry_ms"]<=s["known_tp"]<=s["entry_ms"]+h*HOUR else None
            # Exact candle WS TP or its closed-candle proxy: never include bars after it.
            if known is not None:
                end=min(end,(known//STEP+1)*STEP)
            attempts+=1
            db.execute("UPDATE signals SET last_attempt=? WHERE source=? AND id=?",(now,*key))
            bars,complete=read_window(root,s["source"],s["symbol"],start,end,reader)
            if not complete or [b[0] for b in bars]!=list(range(start,end,STEP)):
                db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?)",(*key,h,"NO_DATA",None,None))
                break
            outcome,mae,tp=evaluate(bars,s["side"],s["entry"],s["target"],prev["mae"] if prev is not None else None,known)
            db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?)",(*key,h,outcome,mae,tp))
            # Subsequent deadlines reuse the first hit and its fixed drawdown.
            prev={"h":h,"outcome":outcome,"mae":mae,"tp_ms":tp}
            if outcome!="TP":
                break  # one new non-hit chunk per signal and collection pass
    db.commit()

def rows(root,now,reader=binance_window):
    with closing(connect(root)) as db:
        ingest(db,root,now)
        advance(db,root,now,reader)
        out=[HEADERS]
        for s in db.execute("SELECT * FROM signals WHERE entry_ms>=? ORDER BY entry_ms DESC,source,id",(now-21*DAY,)):
            results={r["h"]:r for r in db.execute("SELECT * FROM results WHERE source=? AND id=?",(s["source"],s["id"]))}
            tp=next((results[h]["tp_ms"] for h in HOURS if h in results and results[h]["outcome"]=="TP"),"")
            vals=[s[k] for k in ("source","id","symbol","pattern","tf","side","entry_ms","entry","target","selection","btc_st","btc_ma","eth_st","eth_ma","status","position")]+[tp]
            for h in SHEET_HOURS:
                r=results.get(h)
                vals.extend([r["outcome"],r["mae"]] if r else ["PENDING",None])
            out.append(["" if v is None else v for v in vals])
    return out

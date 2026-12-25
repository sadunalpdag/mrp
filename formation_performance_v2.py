"""Read-only summaries of actual exchange-verified TP and independent paper outcomes."""
import json, os, sqlite3, time, threading, math
from datetime import datetime, timezone, timedelta
from pathlib import Path
from formation_filters_v2 import VERSION,TARGETS,HAMMER_DAILY_TP,group,TR
import st_paper_v2
import external_formation_followup
import paper_horizon_v2
TITLE="FORMASYON_V2"
HEADERS=["Mode","ID","Coin","Pattern","TF","Signal UTC ms","Selection","Weekpart","BTC ST","BTC STMA",
         "BTC Direction","ETH ST","ETH STMA","ETH Direction","ST First","STMA First",
         "8h TP outcome","24h TP outcome","Actual close","Actual fill UTC ms","Actual TP fill UTC ms","Entry","Target"]
WINDOW=21*86400000

def timestamp(v):
    try:
        t=float(v)*1000
        return int(t) if math.isfinite(t) and t>0 else None
    except (ValueError,TypeError): return None

def context(btc,eth):
    btc=btc or {};eth=eth or {}
    return [btc.get("st",""),btc.get("ma",""),btc.get("direction",""),
            eth.get("st",""),eth.get("ma",""),eth.get("direction",""),eth.get("st_first",""),eth.get("ma_first","")]

def weekpart(t):
    return "Hafta sonu" if datetime.fromtimestamp(t/1000,TR).weekday()>=5 else "Hafta içi"

def base(mode,id,symbol,kind,tf,t,selected,btc,eth):
    return [mode,id,symbol,kind,tf,t,"YES" if selected else "NO",weekpart(t),*context(btc,eth)]

def actual_outcome(order,now):
    entry=timestamp(order.get("entry_filled_at"))
    tp=timestamp(order.get("tp_filled_at"))
    if not entry or not external_formation_followup.positive(order.get("filled_qty")): return None
    phase=order.get("phase")
    if phase=="DONE" and tp and tp>=entry:
        result=lambda h:"TP" if tp-entry<=h*3600000 else "NO_TP"
        return result(8),result(24),"TP_FILLED",entry,tp
    if phase=="CLOSED_EXTERNALLY":
        # External closures are neither verified TP nor a strategy miss.
        # Counterfactual market outcomes are published in a separate sheet.
        return "EXTERNAL","EXTERNAL","EXTERNAL",entry,""
    if phase not in ("PROTECTED","TP_UNKNOWN","DONE"): return None
    def pending(h):
        return "NO_TP" if phase=="PROTECTED" and now>=entry+h*3600000 else "PENDING"
    return pending(8),pending(24),phase,entry,""

def _read_db(root,name,sql,args):
    path=Path(root)/name
    if not path.exists(): return []
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=10) as db:
        return db.execute(sql,args).fetchall()

def paper_status(v):
    return {"TP_1_PERCENT":"TP","NO_TP":"NO_TP","NO_ENTRY":"NO_ENTRY"}.get(v,"PENDING")

def rows(root,ledger,now):
    result=[]
    # Keep a rolling 21-day view; the SQLite and order ledgers remain intact.
    cutoff=now-WINDOW
    for id,sym,kind,tf,t,raw,out8,out24,entry,target in _read_db(root,"bull_pattern_research.sqlite3",
        "SELECT id,symbol,kind,tf,first_ms,payload,outcome_8h,outcome_24h,entry,target FROM patterns WHERE first_ms>=?",(cutoff,)):
        p=json.loads(raw)
        if p.get("v2_version")!=VERSION: continue
        result.append(base("SANAL",id,sym,kind,tf,t,p.get("v2_match") is True,p.get("btc_virtual"),p.get("eth_context"))+
                      [paper_status(out8),paper_status(out24),"","","",entry or "",target or ""])
    path=Path(root)/"candlestick_paper.sqlite3"
    if path.exists():
        with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=10) as db:
            cols={r[1] for r in db.execute("PRAGMA table_info(signals)")}
            if {"eth_context","v2_match","v2_version"}<=cols:
                for id,sym,kind,tf,t,btc,eth,selected,state,tp,entry,target in db.execute(
                        "SELECT id,symbol,pattern,tf,entry_ms,btc_virtual,eth_context,v2_match,state,tp_ms,entry,target FROM signals WHERE entry_ms>=? AND v2_version=? AND pattern='Hammer'",(cutoff,VERSION)):
                    out="TP" if tp and t<=tp<=t+8*3600000 else "NO_TP" if state=="DONE" else "PENDING"
                    result.append(base("SANAL",id,sym,kind,tf,t,str(selected).lower()=="true",json.loads(btc or "null"),json.loads(eth or "null"))+
                                  [out,"NOT_TRACKED","","","",entry,target])
    if os.path.exists(ledger):
        with open(ledger,encoding="utf8") as f: orders=json.load(f)["orders"]
        for id,o in orders.items():
            if o.get("strategy")!=VERSION: continue
            t=timestamp(o.get("signal_at"))
            if not t or t<cutoff: continue
            outcomes=actual_outcome(o,now)
            if outcomes is None: continue
            result.append(base("GERCEK",id,o["symbol"],o["pattern"],o["tf"],t,True,o.get("btc_context"),o.get("eth_context"))+
                          [*outcomes,o.get("entry_avg_price",""),o.get("tp","")])
    result.sort(key=lambda r:(r[5],r[1]),reverse=True)
    return [HEADERS]+result

def publish(book,title,values):
    import gspread
    try: sheet=book.worksheet(title)
    except gspread.WorksheetNotFound:
        sheet=book.add_worksheet(title=title,rows=max(100,len(values)),cols=len(values[0]))
    previous=sheet.row_values(1)
    if previous and previous!=values[0]:
        raise ValueError("UNEXPECTED_TAB_HEADER "+title)
    if sheet.row_count<len(values) or sheet.col_count<len(values[0]):
        sheet.resize(rows=max(sheet.row_count,len(values)),cols=max(sheet.col_count,len(values[0])))
    # Replace snapshot; clear remainder in same single rectangular write.
    last=len(sheet.col_values(1))
    values=values+[[""]*len(values[0]) for _ in range(max(0,last-len(values)))]
    sheet.update(range_name="A1",values=values)

def run(root,executor,credentials,log):
    threading.Thread(target=st_paper_v2.collect,args=(root,log),daemon=True,name="st20-paper").start()
    while True:
        try:
            client,sid=credentials()
            if client:
                book=client.open_by_key(sid)
                publish(book,TITLE,rows(root,executor.path,int(time.time()*1000)))
                publish(book,st_paper_v2.TITLE,st_paper_v2.rows(root))
                publish(book,external_formation_followup.TITLE,external_formation_followup.rows(root,executor.path,int(time.time()*1000)))
                log("[FORMATION V2] performance sheets published")
                try:
                    publish(book,paper_horizon_v2.TITLE,paper_horizon_v2.rows(root,int(time.time()*1000)))
                    log("[PAPER 72H] extended paper sheet published")
                except Exception as exc:
                    log("[PAPER 72H] reporting retry "+type(exc).__name__)
        except Exception as exc:
            log("[FORMATION V2] reporting retry "+type(exc).__name__)
        time.sleep(900)

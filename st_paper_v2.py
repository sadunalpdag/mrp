"""First 20 Bybit coins, read-only closed-candle ST research; durable SQLite."""
import json, sqlite3, time, os, math
from contextlib import closing
from urllib.request import urlopen
STEP=900000
FRAMES={"15m":STEP,"1h":4*STEP,"4h":16*STEP}
TITLE="ST_20_SANAL"
HEADERS=["ID","Coin","TF","Signal UTC ms","Direction","Entry Bybit","TP 1%",
         "BTC ST","BTC STMA","ETH ST","ETH STMA","TP 8h","TP 24h"]
def db(root):
    con=sqlite3.connect(os.path.join(root,"st20_paper_v2.sqlite"),timeout=15)
    con.execute("""CREATE TABLE IF NOT EXISTS signals(
        id TEXT PRIMARY KEY,symbol TEXT,tf TEXT,t INTEGER,direction TEXT,
        price REAL,target REAL,btc_st TEXT,btc_ma TEXT,eth_st TEXT,eth_ma TEXT,
        tp8 TEXT,tp24 TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS paper_bars(
        symbol TEXT,t INTEGER,high REAL,low REAL,close REAL,PRIMARY KEY(symbol,t))""")
    return con

def remember_bars(con,bars,end):
    """Durable native Bybit prices for the independent long-horizon research."""
    records=[]
    for symbol,items in bars.items():
        if not isinstance(symbol,str) or not symbol.endswith("USDT") or not isinstance(items,list):
            continue
        for item in items:
            if not isinstance(item,list) or len(item)!=4:continue
            t,h,l,c=item
            if (type(t) is int and t%STEP==0 and end-7*86400000<=t<=end-STEP and
                all(type(x) in (int,float) and math.isfinite(x) for x in (h,l,c)) and 0<l<=c<=h):
                records.append((symbol,t,h,l,c))
    con.executemany("INSERT OR IGNORE INTO paper_bars VALUES(?,?,?,?,?)",records)
    con.execute("DELETE FROM paper_bars WHERE t<?",(end-7*86400000,))

def captures(root,data,end):
    """Capture only the current closed bar. STMA is context, never a trigger."""
    tf=data.get("tf")
    if tf not in FRAMES or end%FRAMES[tf] or data.get("end")!=end or data.get("source")!="Bybit":
        return
    coins=sorted(data.get("coins",[]),key=lambda x:x["rank"])
    if len(coins)<20: return
    # Partial snapshots may lack one or more fresh coins; only current ST states qualify.
    selected={x["symbol"]:x for x in coins[:20]}
    allcoins={x["symbol"]:x for x in coins}
    btc=allcoins.get("BTCUSDT",{});eth=allcoins.get("ETHUSDT",{})
    def valid(v): return v if v in ("BUY","SELL") else ""
    # Require same-close BTC/ETH ST context before claiming new signals.
    context_ready=bool(valid(btc.get("side")) and valid(eth.get("side")))
    with closing(db(root)) as con, con:
        for r in data.get("rows",[]) if context_ready else []:
            sym=r.get("symbol");side=r.get("to")
            if sym not in selected or r.get("time")!=end or side not in ("BUY","SELL") or r.get("from") not in ("BUY","SELL") or r["from"]==side or selected[sym].get("side")!=side:
                continue
            price=selected[sym].get("price")
            if type(price) not in (int,float) or not math.isfinite(price) or price<=0: continue
            ident=f"{tf}:{sym}:{end}:{side}"
            con.execute("INSERT OR IGNORE INTO signals VALUES(?,?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
                        (ident,sym,tf,end,side,price,price*(1.01 if side=="BUY" else .99),
                         valid(btc.get("side")),valid(btc.get("ma")),valid(eth.get("side")),valid(eth.get("ma"))))
        if tf=="15m":
            remember_bars(con,data.get("paper_bars",{}),end)
            settle(con,data.get("paper_bars",{}),end)

def settle(con,bars,end):
    for ident,sym,t,side,target,tp8,tp24 in con.execute("SELECT id,symbol,t,direction,target,tp8,tp24 FROM signals WHERE tp8 IS NULL OR tp24 IS NULL").fetchall():
        bytime={x[0]:x for x in bars.get(sym,[]) if len(x)==4}
        updates=[]
        for col,hours,old in (("tp8",8,tp8),("tp24",24,tp24)):
            stop=t+hours*3600000
            if old or end<stop: continue
            times=list(range(t,stop,STEP))
            if any(x not in bytime for x in times):
                if end>=stop+24*3600000: updates.append((col,"NO_DATA"))
                continue
            hit=any(bytime[x][1]>=target if side=="BUY" else bytime[x][2]<=target for x in times)
            updates.append((col,"TP" if hit else "NO_TP"))
        for col,result in updates:
            con.execute(f"UPDATE signals SET {col}=? WHERE id=?",(result,ident))

def rows(root):
    if not os.path.exists(os.path.join(root,"st20_paper_v2.sqlite")): return [HEADERS]
    con=db(root)
    try: return [HEADERS]+[["" if x is None else x for x in row] for row in con.execute("SELECT * FROM signals WHERE t>=? ORDER BY t DESC,id",(int(time.time()*1000)-21*86400000,))]
    finally: con.close()

FEED="https://mrp-pattern-feed.onrender.com/supertrend"

def collect(root, log):
    """Read existing scanner snapshots, with no exchange clients or order functions."""
    seen={}
    log("[ST20 PAPER] read-only ST collector started")
    while True:
        for tf,step in FRAMES.items():
            end=int(time.time()*1000)//step*step
            if seen.get(tf)==end:
                continue
            try:
                url=FEED+("" if tf=="15m" else "/"+tf)
                with urlopen(url,timeout=20) as response:
                    data=json.loads(response.read(3_000_001))
                if data.get("tf")!=tf or data.get("end")!=end or int(time.time()*1000)//step*step!=end:
                    continue
                captures(root,data,end)
                coins=sorted(data.get("coins",[]),key=lambda x:x["rank"])[:20]
                if len(coins)==20 and {"BTCUSDT","ETHUSDT"}<={x["symbol"] for x in coins} and all(x.get("side") in ("BUY","SELL") and type(x.get("price")) in (int,float) for x in coins):
                    seen[tf]=end
                    log(f"[ST20 PAPER] {tf} closed bar {end} captured")
            except Exception as exc:
                log("[ST20 PAPER] retry "+tf+" "+type(exc).__name__)
        time.sleep(45)

"""First 20 Bybit coins, read-only closed-candle STMA research; durable SQLite."""
import json,sqlite3,time,os,math
STEP=900000
FRAMES={"15m":STEP,"1h":4*STEP,"4h":16*STEP}
TITLE="STMA_20_SANAL"
HEADERS=["ID","Coin","TF","Signal UTC ms","Direction","Entry Bybit","TP 1%",
         "BTC ST","BTC STMA","ETH ST","ETH STMA","TP 8h","TP 24h"]
def db(root):
    con=sqlite3.connect(os.path.join(root,"stma20_paper_v2.sqlite"),timeout=15)
    con.execute("""CREATE TABLE IF NOT EXISTS signals(
        id TEXT PRIMARY KEY,symbol TEXT,tf TEXT,t INTEGER,direction TEXT,
        price REAL,target REAL,btc_st TEXT,btc_ma TEXT,eth_st TEXT,eth_ma TEXT,
        tp8 TEXT,tp24 TEXT)""")
    return con

def captures(root,data,end):
    tf=data.get("tf")
    if tf not in FRAMES or data.get("end")!=end or data.get("source")!="Bybit":
        return
    coins=sorted(data.get("coins",[]),key=lambda x:x["rank"])
    if len(coins)<20: return
    selected={x["symbol"]:x for x in coins[:20]}
    allcoins={x["symbol"]:x for x in coins}
    btc=allcoins.get("BTCUSDT",{});eth=allcoins.get("ETHUSDT",{})
    def valid(v): return v if v in ("BUY","SELL") else ""
    with db(root) as con:
        for r in data.get("ma_rows",[]):
            sym=r.get("symbol");side=r.get("to")
            if sym not in selected or r.get("time")!=end or side not in ("BUY","SELL") or r.get("from_side") not in ("BUY","SELL") or r["from_side"]==side or selected[sym].get("ma")!=side:
                continue
            price=r.get("price")
            if type(price) not in (int,float) or not math.isfinite(price) or price<=0: continue
            ident=f"{tf}:{sym}:{end}:{side}"
            con.execute("INSERT OR IGNORE INTO signals VALUES(?,?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
                        (ident,sym,tf,end,side,price,price*(1.01 if side=="BUY" else .99),
                         valid(btc.get("side")),valid(btc.get("ma")),valid(eth.get("side")),valid(eth.get("ma"))))
        if tf=="15m":
            settle(con,data.get("paper_bars",{}),end)
    con.close()

def settle(con,bars,end):
    for ident,sym,t,side,target,tp8,tp24 in con.execute("SELECT id,symbol,t,direction,target,tp8,tp24 FROM signals WHERE tp8 IS NULL OR tp24 IS NULL").fetchall():
        bytime={x[0]:x for x in bars.get(sym,[]) if len(x)==4}
        updates=[]
        for col,hours,old in (("tp8",8,tp8),("tp24",24,tp24)):
            stop=t+hours*3600000
            if old or end<stop: continue
            times=list(range(t,stop,STEP))
            if any(x not in bytime for x in times): continue
            hit=any(bytime[x][1]>=target if side=="BUY" else bytime[x][2]<=target for x in times)
            updates.append((col,"TP" if hit else "NO_TP"))
        for col,result in updates:
            con.execute(f"UPDATE signals SET {col}=? WHERE id=?",(result,ident))

def rows(root):
    if not os.path.exists(os.path.join(root,"stma20_paper_v2.sqlite")): return [HEADERS]
    con=db(root)
    try: return [HEADERS]+[["" if x is None else x for x in row] for row in con.execute("SELECT * FROM signals ORDER BY t DESC,id")]
    finally: con.close()

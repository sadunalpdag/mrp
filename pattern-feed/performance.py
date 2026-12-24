"""Public dashboard projection of the explicitly selected tracking worksheets."""
import csv,io,json,os,time,re
from urllib.parse import urlencode
from urllib.request import urlopen
from datetime import datetime,timezone,timedelta
TR=timezone(timedelta(hours=3))
TARGET={"Bull":95,"Bear":95,"Hammer":96}
def read_sheet(name,span,expected):
    url="https://docs.google.com/spreadsheets/d/"+os.environ["SOURCE_ID"]+"/gviz/tq?"+urlencode(dict(tqx="out:csv",sheet=name,range=span,headers=1))
    with urlopen(url,timeout=20) as r: raw=r.read(8_000_001)
    if len(raw)>8_000_000: raise ValueError("oversize")
    data=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    if not data or data[0][:len(expected)]!=expected: raise ValueError("unexpected header")
    return data[1:]
def stamp(s):
    # Google gviz can format large integers with locale grouping.
    n=int(re.sub(r"[^0-9]","",s))
    if not 1_700_000_000_000<=n<=2_500_000_000_000: raise ValueError("bad timestamp")
    return n
def summary(rows,index):
    outcomes=[r[index] for r in rows]
    hit=outcomes.count("TP");miss=outcomes.count("NO_TP");external=outcomes.count("EXTERNAL")
    n=hit+miss+external
    return dict(n=n,hit=hit,miss=miss,external=external,pending=outcomes.count("PENDING")+outcomes.count(""),rate=round(100*hit/n,2) if n else None)
def formation():
    source=read_sheet("FORMASYON_V2","A1:W",["Mode","ID","Coin","Pattern","TF","Signal UTC ms","Selection","Weekpart","BTC ST","BTC STMA","BTC Direction","ETH ST","ETH STMA","ETH Direction","ST First","STMA First","8h TP outcome","24h TP outcome","Actual close","Actual fill UTC ms","Actual TP fill UTC ms","Entry","Target"])
    rows=[];seen=set()
    for row in source:
        r=(row+[""]*23)[:23]
        if r[0] not in ("GERCEK","SANAL") or not r[1] or r[1] in seen or not re.fullmatch("[A-Z0-9]{1,30}USDT",r[2]): continue
        if r[3] not in ("bull-flag","bull-pennant","bear-flag","bear-pennant","Hammer"):continue
        try:t=stamp(r[5])
        except ValueError:continue
        if t<time.time()*1000-21*86400000:continue
        seen.add(r[1]);r[5]=t;rows.append(r)
    summaries=[]
    for mode in ("GERCEK","SANAL"):
        for selected in ([True] if mode=="GERCEK" else [False,True]):
            for group,types in (("Bull",("bull-flag","bull-pennant")),("Bear",("bear-flag","bear-pennant")),("Hammer",("Hammer",))):
                for part in ("Tümü","Hafta içi","Hafta sonu"):
                    subset=[r for r in rows if r[0]==mode and r[3] in types and (not selected or r[6].upper()=="YES") and (part=="Tümü" or r[7]==part)]
                    days={}
                    for r in subset:
                        if r[16]=="TP":
                            day=datetime.fromtimestamp(r[5]/1000,TR).date().isoformat()
                            days[day]=days.get(day,0)+1
                    today=datetime.now(TR).date().isoformat()
                    summaries.append(dict(mode=mode,selected=selected,group=group,part=part,target=TARGET[group],
                                          h8=summary(subset,16),h24=summary(subset,17),today_tp=days.get(today,0),
                                          st_first={x:sum(r[14]==x for r in subset) for x in ("BTC","ETH","Aynı")},
                                          ma_first={x:sum(r[15]==x for r in subset) for x in ("BTC","ETH","Aynı")}))
    # Drop internal signal IDs. Recent trade/signal rows only; rates use all retained rows.
    out={mode:[[r[2],r[3],r[4],r[5],*r[6:19],r[21],r[22]] for r in rows if r[0]==mode][:100] for mode in ("GERCEK","SANAL")}
    return dict(summaries=summaries,rows=out,ts=int(time.time()))
def stma():
    raw=read_sheet("STMA_20_SANAL","A1:M",["ID","Coin","TF","Signal UTC ms","Direction","Entry Bybit","TP 1%","BTC ST","BTC STMA","ETH ST","ETH STMA","TP 8h","TP 24h"])
    rows=[];seen=set()
    for row in raw:
        r=(row+[""]*13)[:13]
        if not r[0] or r[0] in seen or r[2] not in ("15m","1h","4h") or r[4] not in ("BUY","SELL"):continue
        try:t=stamp(r[3])
        except ValueError:continue
        if t<time.time()*1000-21*86400000:continue
        r[3]=t; seen.add(r[0]); rows.append(r)
    out=[]
    for tf in ("15m","1h","4h"):
        for direction in ("BUY","SELL"):
            sub=[r for r in rows if r[2]==tf and r[4]==direction]
            out.append(dict(tf=tf,direction=direction,h8=summary(sub,11),h24=summary(sub,12)))
    return dict(summaries=out,rows=[r[1:] for r in rows[:100]],ts=int(time.time()))

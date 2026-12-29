"""Public dashboard projection of the explicitly selected tracking worksheets."""
import csv,io,json,os,time,re
from urllib.parse import urlencode
from urllib.request import urlopen
from datetime import datetime,timezone,timedelta
from pathlib import Path
TR=timezone(timedelta(hours=3))
TARGET={"Bull":85,"Bear":95,"Hammer":96}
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
    n=hit+miss
    return dict(n=n,hit=hit,miss=miss,external=external,pending=outcomes.count("PENDING")+outcomes.count(""),rate=round(100*hit/n,2) if n else None)
# Frozen reference contains only aggregate counts; never historical order identifiers.
BASELINE=json.loads(Path(__file__).with_name("formation_baseline.json").read_text())
RULES=json.loads(Path(__file__).with_name("formation_rules_snapshot.json").read_text())
CUTOFF=int(datetime.fromisoformat(BASELINE["cutoff"].replace("Z","+00:00")).timestamp()*1000)
MORNING_HEADERS=["ID","Coin","Pattern","TF","Entry Paris","Entry UTC","Entry","TP +1%","8h deadline UTC","Status","TP reached","TP time UTC","8h close","8h return %","Max up %","Max down %","Bars","Source","Notes","BTC 15 dk (TSİ)","BTC ST / ST MA","BTC sanal yön","Bull / 4","Bear / 4","BTC örüntü","BTC son kapanış","Yön kaynağı"]
CLOSE_HEADERS=["İşlem ID","Coin","Strateji","Zaman dilimi","Sinyal durumu","Position","Kapanış nedeni","Giriş (Paris)","Kapanış (Paris)","Kapanış süresi (saat)","TP süresi (saat)","Giriş ort. fiyat","TP hedef fiyat","TP hedef %","Gerçek TP ort. fiyat","Kapanış doğrulaması","Zaman kaynağı","İşlem durumu"]
def iso_ms(s):
    try:
        t=datetime.fromisoformat(s.replace("Z","+00:00"))
        if t.tzinfo is None:return None
        return int(t.timestamp()*1000)
    except (TypeError,ValueError,AttributeError):return None
def part(t):
    return "Hafta sonu" if datetime.fromtimestamp(t/1000,TR).weekday()>=5 else "Hafta içi"
def morning_rows(now):
    """Paper observations and verified closed trades; no assumption that no close means no fill."""
    source=read_sheet("HAMMER_MORNING_STAR","A1:AI",MORNING_HEADERS)
    closed=read_sheet("Kapanan İşlemler","A1:R",CLOSE_HEADERS)
    papers={}; result=[]; hit=0
    cutoff=max(CUTOFF,now-21*86400000)
    for row in source:
        r=(row+[""]*35)[:35]
        if r[2]!="Morning Star" or not r[0] or r[0] in papers or not re.fullmatch("[A-Z0-9]{1,30}USDT",r[1]):continue
        t=iso_ms(r[5])
        if t is None:continue
        st,ma=(r[20].split("/") if r[20] in ("BUY/BUY","BUY/SELL","SELL/BUY","SELL/SELL") else ("",""))
        # Morning Star 1h unchanged; 15m confirmed: 16–20 TSİ, BUY/BUY or SELL/SELL + Bekle.
        selected=RULES["morningEnabled"] and ((r[3]=="1h" and (((st,ma)==("BUY","BUY") and r[21] in ("Yukarı","Bekle")) or ((st,ma)==("SELL","BUY") and r[21]=="Bekle"))) or (r[3]=="15m" and (st,ma) in (("BUY","BUY"),("SELL","SELL")) and r[21]=="Bekle" and 16<=datetime.fromtimestamp(t/1000,TR).hour<20))
        tp=iso_ms(r[11])
        outcome="TP" if r[10]=="YES" and tp is not None and t<=tp<=t+8*3600000 else "NO_TP" if r[9]=="DONE" and r[10]=="NO" else "PENDING"
        rr=["SANAL",r[0],r[1],r[2],r[3],t,"YES" if selected else "NO",part(t),st,ma,r[21],*r[28:33],outcome,"NOT_TRACKED","","","",r[6],r[7]]
        papers[r[0]]=rr
        if cutoff<=t<=now:result.append(rr)
    seen=set()
    for row in closed:
        r=(row+[""]*18)[:18]
        if r[2]!="Morning Star" or not r[0] or r[0] in seen or not re.fullmatch("[A-Z0-9]{1,30}USDT",r[1]):continue
        entry=iso_ms(r[7]);end=iso_ms(r[8])
        if entry is None or end is None or not cutoff<=entry<=end<=now:continue
        try:
            if float(r[13].replace(",","."))!=1:continue
        except (ValueError,AttributeError):continue
        if r[15]=="TP_FILLED":
            try:hrs=float(r[10].replace(",","."));assert hrs>=0
            except (ValueError,AttributeError,AssertionError):continue
            out=["TP" if hrs<=h else "NO_TP" for h in (8,24)]
        elif r[15] in ("PROFIT_ONE_SHOT_LIVE_FLAT","LIVE_POSITION_ZERO_NO_OPEN_ORDERS") or r[17]=="KAPANDI":
            out=["EXTERNAL","EXTERNAL"]
        else:continue
        p=papers.get(r[0].split(":")[-1]);t=p[5] if p else entry
        context=p[8:16] if p else [""]*8
        seen.add(r[0])
        result.append(["GERCEK",r[0],r[1],"Morning Star",r[3],t,"YES",part(t),*context,*out,r[15],entry,end if r[15]=="TP_FILLED" else "",r[11],r[12]])
    return result,{"available":True,"paper":sum(r[0]=="SANAL" for r in result),"selected":sum(r[0]=="SANAL" and r[6]=="YES" for r in result),"closed":sum(r[0]=="GERCEK" for r in result)}

def comparison(rows,morning=None):
    modes={k:{} for k in ("paper","selected","real","eligible","realAll")}
    eligible=[]; actual={r[1] for r in rows if r[0]=="GERCEK"}
    counters={"eligible":0,"filled":0,"no_fill":0}
    def add(mode,r,kind=None,state=None):
        d=datetime.fromtimestamp(r[5]/1000,TR)
        pair=r[8]+"/"+r[9]
        if pair not in ("BUY/BUY","SELL/SELL","BUY/SELL","SELL/BUY"):pair="UNKNOWN"
        key=(kind or r[3],r[4],state or pair,d.hour//4,"weekend" if d.weekday()>=5 else "weekday")
        counts=modes[mode].setdefault(key,[0,0,0,0])
        for i,out in enumerate((r[16],r[17])):
            if out in ("TP","NO_TP"):
                counts[2*i]+=int(out=="TP");counts[2*i+1]+=1
    for r in rows:
        bull=r[3] in ("bull-flag","bull-pennant")
        if r[0]=="GERCEK":
            add("real",r)
            if bull:add("realAll",r,"Bull (toplam)","UNKNOWN")
        else:
            add("paper",r)
            if r[6].upper()=="YES":
                add("selected",r)
                if r[3]=="Morning Star":
                    add("eligible",r)  # Closed-only real source: do not infer that an open signal is unfilled.
                if bull or r[3]=="Hammer":
                    add("eligible",r)
                    filled="formation2:"+r[1] in actual
                    counters["eligible"]+=1
                    counters["filled" if filled else "no_fill"]+=1
                    # Counterfactual outcomes remain separate from real trade outcomes.
                    if not filled:
                        eligible.append([r[2],r[3],r[4],r[5],*r[6:19],r[21],r[22]])
    # These are strictly research cohorts; no order routing or trade-policy change.
    research=[]
    start=iso_ms(RULES.get("researchStart",""))
    for rule in RULES.get("morningResearch",[]):
        sub=[r for r in rows if start and r[0]=="SANAL" and r[3]=="Morning Star" and r[5]>=start
             and r[4]==rule["tf"] and r[8]+"/"+r[9]==rule["state"] and r[10]==rule["direction"]
             and datetime.fromtimestamp(r[5]/1000,TR).hour//4==rule["slot"]]
        current={}
        for key,part_filter in (("all",None),("weekday","Hafta içi"),("weekend","Hafta sonu")):
            selected=[r for r in sub if part_filter is None or r[7]==part_filter]
            current[key]=summary(selected,16)
        research.append({**rule,"current":current})
    return {"baseline":BASELINE,"current":{m:[list(k)+v for k,v in vals.items()] for m,vals in modes.items()},
            "counters":counters,"unfilled":eligible[:100],"rules":RULES,"morning":morning or {"available":False},"morningResearch":research}

EXTERNAL_HEADERS=["ID","Coin","Pattern","TF","Actual fill UTC ms","External close UTC ms","Entry","Target","8h market TP","24h market TP"]

def external_followups(now):
    raw=read_sheet("FORMASYON_HARICI_SANAL","A1:J",EXTERNAL_HEADERS)
    result=[];seen=set()
    for row in raw:
        r=(row+[""]*10)[:10]
        if not r[0] or r[0] in seen or not re.fullmatch("[A-Z0-9]{1,30}USDT",r[1]):continue
        try:t=stamp(r[4])
        except ValueError:continue
        if not now-21*86400000<=t<=now:continue
        try:closed=stamp(r[5])
        except ValueError:closed=None
        r[4]=t;r[5]=closed
        seen.add(r[0]);result.append(r)
    permitted=("TP","NO_TP","PENDING","NO_DATA","AMBIGUOUS")
    for r in result:
        r[8:10]=[x if x in permitted else "NO_DATA" for x in r[8:10]]
    result.sort(key=lambda r:r[4],reverse=True)
    return dict(available=True,total=len(result),h8=summary(result,8),h24=summary(result,9),
                rows=[r[1:] for r in result[:100]])

FORMATION_HEADERS=["Mode","ID","Coin","Pattern","TF","Signal UTC ms","Selection","Weekpart","BTC ST","BTC STMA","BTC Direction","ETH ST","ETH STMA","ETH Direction","ST First","STMA First","8h TP outcome","24h TP outcome","Actual close","Actual fill UTC ms","Actual TP fill UTC ms","Entry","Target"]

def formation():
    source=read_sheet("FORMASYON_V2","A1:W",FORMATION_HEADERS)
    rows=[];seen=set()
    for row in source:
        r=(row+[""]*23)[:23]
        if r[0] not in ("GERCEK","SANAL") or not r[1] or r[1] in seen or not re.fullmatch("[A-Z0-9]{1,30}USDT",r[2]): continue
        if r[3] not in ("bull-flag","bull-pennant","bear-flag","bear-pennant","Hammer"):continue
        try:t=stamp(r[5])
        except ValueError:continue
        if t<time.time()*1000-21*86400000:continue
        # Compatibility with snapshots written before external outcomes were separated.
        if r[0]=="GERCEK" and r[18] in ("EXTERNAL","PROFIT_ONE_SHOT_LIVE_FLAT","LIVE_POSITION_ZERO_NO_OPEN_ORDERS"):
            r[16:18]=["EXTERNAL","EXTERNAL"]
        seen.add(r[1]);r[5]=t;rows.append(r)
    try:
        morning,morning_info=morning_rows(int(time.time()*1000))
        rows.extend(morning)
    except Exception as exc:
        # Do not disrupt the existing V2 dashboard if a secondary worksheet is unavailable.
        print("[MORNING STAR FEED]",type(exc).__name__,flush=True)
        morning_info={"available":False}
    rows.sort(key=lambda r:r[5],reverse=True)
    summaries=[]
    for mode in ("GERCEK","SANAL"):
        for selected in ([True] if mode=="GERCEK" else [False,True]):
            for group,types in (("Bull",("bull-flag","bull-pennant")),("Bear",("bear-flag","bear-pennant")),("Hammer",("Hammer",)),("Morning Star",("Morning Star",))):
                for part in ("Tümü","Hafta içi","Hafta sonu"):
                    subset=[r for r in rows if r[0]==mode and r[3] in types and (not selected or r[6].upper()=="YES") and (part=="Tümü" or r[7]==part)]
                    days={}
                    for r in subset:
                        if r[16]=="TP":
                            day=datetime.fromtimestamp(r[5]/1000,TR).date().isoformat()
                            days[day]=days.get(day,0)+1
                    today=datetime.now(TR).date().isoformat()
                    summaries.append(dict(mode=mode,selected=selected,group=group,part=part,target=TARGET.get(group),
                                          h8=summary(subset,16),h24=summary(subset,17),today_tp=days.get(today,0),
                                          st_first={x:sum(r[14]==x for r in subset) for x in ("BTC","ETH","Aynı")},
                                          ma_first={x:sum(r[15]==x for r in subset) for x in ("BTC","ETH","Aynı")}))
    # Drop internal signal IDs. Recent trade/signal rows only; rates use all retained rows.
    out={mode:[[r[2],r[3],r[4],r[5],*r[6:19],r[21],r[22]] for r in rows if r[0]==mode][:100] for mode in ("GERCEK","SANAL")}
    try:
        external=external_followups(int(time.time()*1000))
    except Exception as exc:
        print("[EXTERNAL FOLLOWUP FEED]",type(exc).__name__,flush=True)
        external={"available":False}
    return dict(summaries=summaries,rows=out,comparison=comparison(rows,morning_info),external=external,ts=int(time.time()))
BULL_PATTERNS=("bull-flag","bull-pennant")
BULL_FRAMES=("15m","1h","4h","1d")

def bull_query_stats(rows):
    def outcome_counts(index):
        result=summary(rows,index)
        result["other"]=len(rows)-result["n"]-result["external"]-result["pending"]
        return result
    return {"total":len(rows),"h8":outcome_counts(16),"h24":outcome_counts(17)}

# The learning worksheet stores original paper outcomes even across rule versions.
# Its Position column is the LAST observation, not necessarily the initial position.
LEGACY_BULL_HEADERS=["ID","Coin","Pattern","TF","First UTC","Last UTC","Status","Position","Lower","Upper","TP 1% target","Paper entry","TP 8h","TP 24h","Observations","24h closed bars","Video shadow setup","Video shadow 24h","BTC SuperTrend 15m (ilk sinyal)","BTC ST MA 15m (ilk sinyal)","BTC Ortak 15m","BTC SuperTrend 1h (ilk sinyal)","BTC SuperTrend 4h (ilk sinyal)","BTC SuperTrend 1D (ilk sinyal)","BTC ST · Uzaklık %","BTC ST · Uzaklık ATR","BTC ST · Yaklaşma 15dk (puan)","BTC ST · Son 3 mum","BTC ST · Dönüş eşiği USDT","BTC ST · Bölge","BTC ST · 30dk içinde dönüş","BTC ST · 1sa içinde dönüş","BTC ST MA · Uzaklık %","BTC ST MA · Uzaklık ATR","BTC ST MA · Yaklaşma 15dk (puan)","BTC ST MA · Son 3 mum","BTC ST MA · Dönüş eşiği USDT","BTC ST MA · Bölge","BTC ST MA · 30dk içinde dönüş","BTC ST MA · 1sa içinde dönüş","BTC 5sa getiri %","BTC başlangıç USDT","BTC 15 dk (TSİ)","BTC ST / ST MA","BTC sanal yön","Bull / 4","Bear / 4","BTC örüntü","BTC son kapanış","Yön kaynağı","ETH 15dk kapanış UTC","ETH ST","ETH STMA","ETH sanal yön","ST önce dönen (BTC/ETH)","STMA önce dönen (BTC/ETH)","İlk durum","V2 filtre","V2 sürüm"]

def historical_bull_rows(extended, legacy):
    def iso_ms(value):
        t=datetime.fromisoformat(value.replace("Z","+00:00"))
        if t.tzinfo is None: raise ValueError("missing timezone")
        return int(t.timestamp()*1000)
    def paper(v):
        return {"TP_1_PERCENT":"TP","TP":"TP","NO_TP":"NO_TP","NO_ENTRY":"NO_ENTRY",
                "NO_DATA":"NO_DATA","EXTERNAL":"EXTERNAL"}.get(v,"PENDING")
    def base(ident,coin,kind,tf,t,selected,context,outcomes,entry,target):
        part="Hafta sonu" if datetime.fromtimestamp(t/1000,TR).weekday()>=5 else "Hafta içi"
        return ["SANAL",ident,coin,kind,tf,str(t),selected,part,*context,*outcomes,"","","",entry,target]
    for row in legacy:
        x=(row+[""]*59)[:59]
        if x[2] not in BULL_PATTERNS or not x[0]:continue
        try:t=iso_ms(x[4])
        except (ValueError,TypeError,AttributeError):continue
        pair=x[43].split("/")
        # Use the recorded virtual context, not today's indicators.
        st,ma=pair if len(pair)==2 else ("","")
        yield base(x[0],x[1],x[2],x[3],t,"", [st,ma,x[44],x[51],x[52],x[53],x[54],x[55]],
                   [paper(x[12]),paper(x[13])],x[11],x[10])
    for row in extended:
        x=(row+[""]*25)[:25]
        if x[0]!="Pattern" or x[3] not in BULL_PATTERNS or not x[1]:continue
        try:t=stamp(x[6])
        except (ValueError,TypeError):continue
        yield base(x[1],x[2],x[3],x[4],t,x[9],[x[10],x[11],"",x[12],x[13],"","",""],
                   [paper(x[17]),paper(x[19])],x[7],x[8])

def merge_bull_history(raw, extended, legacy):
    merged={}
    for source, records in (("v2",raw),("legacy",historical_bull_rows([],legacy)),
                            ("extended",historical_bull_rows(extended,[]))):
        for row in records:
            r=(row+[""]*23)[:23]
            mode,ident,coin,kind,tf=r[:5]
            if (mode not in ("SANAL","GERCEK") or not ident or kind not in BULL_PATTERNS
                    or tf not in BULL_FRAMES or not re.fullmatch(r"[^\W_]{1,30}USDT",coin)):
                continue
            try:stamp(r[5])
            except (ValueError,TypeError):continue
            key=(mode,ident.removeprefix("formation2:") if mode=="SANAL" else ident,coin,kind,tf)
            if key not in merged:
                merged[key]=r
            elif mode=="SANAL":
                primary=merged[key]
                for i in (8,9,10,11,12,13,14,15,21,22):
                    if not primary[i]:primary[i]=r[i]
                # Never replace a recorded terminal outcome with a different result.
                for i in (16,17):
                    if source!="extended" and primary[i] in ("","PENDING") and r[i] in ("TP","NO_TP","NO_ENTRY"):
                        primary[i]=r[i]
    return list(merged.values())

def bull_query(days, now=None):
    """Read-only historical cohorts, based on the currently displayed rule snapshot."""
    if type(days) is not int or not 1<=days<=30:
        raise ValueError("days must be 1..30")
    now=int(time.time()*1000) if now is None else now
    start=now-days*86400000
    raw=read_sheet("FORMASYON_V2","A1:W",FORMATION_HEADERS)
    # V2 records preserve historical selection; the extended sheet supplies the
    # initial status/position needed to replay the new thresholds by signal ID.
    meta_available=True
    try:
        extended=read_sheet("SANAL_UZUN_TAKIP","A1:Y",LEGACY_LONG_HEADERS)
    except Exception:
        extended=[];meta_available=False
    metadata={}
    for row in extended:
        x=(row+[""]*25)[:25]
        if x[0]=="Pattern" and x[3] in BULL_PATTERNS and x[1]:
            try:pos=float(x[15].replace(",","."))
            except (ValueError,TypeError,AttributeError):pos=None
            metadata[(x[1],x[2],x[3],x[4])]=(x[14].lower(),pos)
    legacy_available=True
    try:
        legacy=read_sheet("BULL_PATTERNS_LEARNING","A1:BG",LEGACY_BULL_HEADERS)
    except Exception as exc:
        print("[BULL HISTORICAL FEED]",type(exc).__name__,flush=True)
        legacy=[];legacy_available=False
    raw=merge_bull_history(raw,extended,legacy)
    # Only use last Position if the row has exactly one observation and its
    # timestamp still equals the original signal time.
    for row in legacy:
        x=(row+[""]*59)[:59]
        if x[2] not in BULL_PATTERNS or not x[0]:continue
        key=(x[0],x[1],x[2],x[3])
        status,pos=metadata.get(key,("",None))
        if pos is None and x[4] and x[4]==x[5] and x[14]=="1":
            try:pos=float(x[7].replace(",","."))
            except (ValueError,TypeError,AttributeError):pos=None
        metadata[key]=(status or x[56].lower(),pos)
    rules=[r for r in RULES["rules"] if r["pattern"] in BULL_PATTERNS]
    minimum=RULES.get("nearMinPosition",0.6)
    seen=set(); all_rows=[]; earliest={"GERCEK":None,"SANAL":None}
    for row in raw:
        r=(row+[""]*23)[:23]
        mode,ident,coin,kind,tf=r[:5]
        if (mode not in earliest or not ident or (mode,ident,coin,kind,tf) in seen or kind not in BULL_PATTERNS
                or tf not in BULL_FRAMES or not re.fullmatch(r"[^\W_]{1,30}USDT",coin)):
            continue
        try:t=stamp(r[5])
        except ValueError:continue
        if t>now:continue
        if mode=="GERCEK":
            try:fill=stamp(r[19])
            except ValueError:continue
            if fill>now:continue
        seen.add((mode,ident,coin,kind,tf))
        earliest[mode]=min(earliest[mode] or t,t)
        if t<start:continue
        if mode=="SANAL":
            # The original 8h/24h metric is a completed-window cohort.
            for idx,hours in ((16,8),(17,24)):
                if now<t+hours*3600000:r[idx]="PENDING"
        if mode=="GERCEK" and r[18] in ("EXTERNAL","PROFIT_ONE_SHOT_LIVE_FLAT","LIVE_POSITION_ZERO_NO_OPEN_ORDERS"):
            r[16:18]=["EXTERNAL","EXTERNAL"]
        state=r[8]+"/"+r[9]
        slot=datetime.fromtimestamp(t/1000,TR).hour//4
        matches=[q for q in rules if q["pattern"]==kind and q["state"]==state and q["slot"]==slot
                 and q["tf"] in ("all",tf) and q["direction"] in ("any",r[10])]
        status,pos=metadata.get((ident.removeprefix("formation2:"),coin,kind,tf),("",None))
        known=bool(status and pos is not None and 0<=pos<=1)
        if state not in ("BUY/BUY","BUY/SELL","SELL/BUY","SELL/SELL"):
            classification="unknown"
        elif not matches:
            classification="excluded"
        elif not known:
            classification="unknown"
        elif (status=="near" and minimum<=pos<=1) or (status=="forming" and 0<=pos<0.8):
            classification="matched"
        else:
            classification="excluded"
        all_rows.append((r,classification,state,slot))
    result={}
    for mode in ("GERCEK","SANAL"):
        source=[x for x in all_rows if x[0][0]==mode]
        totals=[]
        for pattern in (*BULL_PATTERNS,"all"):
            rows=[x for x in source if pattern=="all" or x[0][3]==pattern]
            totals.append({"pattern":pattern,"all":bull_query_stats([x[0] for x in rows]),
                          "matched":bull_query_stats([x[0] for x in rows if x[1]=="matched"]),
                          "unknown":sum(x[1]=="unknown" for x in rows),
                          "excluded":sum(x[1]=="excluded" for x in rows)})
        groups=[]
        for rule in rules:
            selected=[x for x in source if x[0][3]==rule["pattern"] and x[2]==rule["state"] and x[3]==rule["slot"]
                      and rule["tf"] in ("all",x[0][4]) and rule["direction"] in ("any",x[0][10])]
            groups.append({"pattern":rule["pattern"],"state":rule["state"],"slot":rule["slot"],
                           "all":bull_query_stats([x[0] for x in selected]),
                           "matched":bull_query_stats([x[0] for x in selected if x[1]=="matched"]),
                           "unknown":sum(x[1]=="unknown" for x in selected)})
        result[mode]={"totals":totals,"rules":groups,"earliest":earliest[mode]}
    return {"days":days,"start":start,"end":now,"sourceWindowDays":30,"historicalSourceAvailable":legacy_available,
            "metadataAvailable":meta_available,"ruleSource":RULES.get("source"),"modes":result}

def st():
    raw=read_sheet("ST_20_SANAL","A1:M",["ID","Coin","TF","Signal UTC ms","Direction","Entry Bybit","TP 1%","BTC ST","BTC STMA","ETH ST","ETH STMA","TP 8h","TP 24h"])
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
            out.append(dict(tf=tf,direction=direction,h8=summary(sub,11),h24=summary(sub,12),missing8=sum(r[11]=="NO_DATA" for r in sub),missing24=sum(r[12]=="NO_DATA" for r in sub)))
    return dict(summaries=out,rows=[r[1:] for r in rows[:100]],ts=int(time.time()))


LONG_HOURS=(8,24,48,72,36)  # Preserve legacy detail indices; UI presents 36h after 24h.
LONG_HEADERS=["Source","ID","Coin","Pattern","TF","Direction","Entry UTC ms","Entry","Target",
              "V2 selection","BTC ST","BTC STMA","ETH ST","ETH STMA","Initial status","Position","First TP UTC ms"]+[
                  name for h in LONG_HOURS for name in (f"TP {h}h",f"MAE {h}h %")]

LEGACY_LONG_HEADERS=LONG_HEADERS[:-2]
LONG_INDICES=tuple(range(17,len(LONG_HEADERS),2))

def signed_number(value):
    try:
        val=float(str(value).replace(",","."))
        return val if -1000000<=val<=0 else None
    except (TypeError,ValueError):
        return None

def long_summary(rows,i):
    result=summary(rows,i)
    values=[v for r in rows if r[i] in ("TP","NO_TP") and (v:=signed_number(r[i+1])) is not None]
    result.update(missing=sum(r[i]=="NO_DATA" for r in rows),
                  mae_n=len(values),mae_avg=round(sum(values)/len(values),3) if values else None,
                  mae_worst=min(values) if values else None)
    return result

def extended_paper():
    try:
        source=read_sheet("SANAL_UZUN_TAKIP","A1:AA",LONG_HEADERS)
    except Exception:
        # Old worker/schema remains valid until the paper-only update is deployed.
        source=[(r+[""]*25)[:25]+["PENDING",""] for r in read_sheet("SANAL_UZUN_TAKIP","A1:Y",LEGACY_LONG_HEADERS)]
    now=int(time.time()*1000)
    rows=[];seen=set()
    for row in source:
        r=(row+[""]*len(LONG_HEADERS))[:len(LONG_HEADERS)]
        key=(r[0],r[1])
        if r[0] not in ("Pattern","Candle","ST20") or not r[1] or key in seen or not re.fullmatch(r"[^\W_]{1,30}USDT",r[2]) or r[4] not in ("15m","1h","4h","1d") or r[5] not in ("BUY","SELL"):continue
        try:t=stamp(r[6])
        except ValueError:continue
        if not now-21*86400000<=t<=now:continue
        r[6]=t
        try:r[16]=stamp(r[16])
        except ValueError:r[16]=None
        for i in LONG_INDICES:
            if r[i] not in ("TP","NO_TP","PENDING","NO_DATA"):r[i]="NO_DATA"
            r[i+1]=signed_number(r[i+1])
        seen.add(key);rows.append(r)
    rows.sort(key=lambda r:r[6],reverse=True)
    groups={}
    for r in rows:
        for tf in ("all",r[4]):
            groups.setdefault((r[0],r[3],tf,r[5]),[]).append(r)
    summaries=[dict(source=source,pattern=pattern,tf=tf,direction=side,total=len(sub),
                    horizons={str(h):long_summary(sub,i) for h,i in zip(LONG_HOURS,LONG_INDICES)})
               for (source,pattern,tf,side),sub in sorted(groups.items())]
    # Do not expose internal IDs; keep a recent sample for every strategy/TF.
    details=[]
    for source in ("Pattern","Candle","ST20"):
        for tf in ("15m","1h","4h","1d"):
            details.extend([r[:1]+r[2:] for r in rows if r[0]==source and r[4]==tf][:100])
    details.sort(key=lambda r:r[5],reverse=True)
    return dict(summaries=summaries,rows=details,total=len(rows),hours=list(LONG_HOURS),ts=int(time.time()))

BOUNCE_CONTEXT=[f"{coin}_{tf}_{kind}" for coin in ("BTC","ETH") for tf in ("15m","1h") for kind in ("ST","STMA")]
BOUNCE_KEYS=["id","symbol","signal_ms","detected_ms","legacy_status","gain_pct","rvol",
             "entry_ms","entry","target","status","cursor_ms","tp_ms","mae_pct","last_price",
             "invalid_entry","gap","context_new",*BOUNCE_CONTEXT,"h8","h24","h48","h72"]
BOUNCE_HOURS=(8,24,48,72)
BOUNCE_DIMENSIONS=("BTC_15m","BTC_1h","ETH_15m","ETH_1h")
BOUNCE_REGIMES=("BUY/BUY","BUY/SELL","SELL/BUY","SELL/SELL","Bilinmiyor")

def bounce_stat(rows):
    entered=[r for r in rows if r["entry_ms"] is not None]
    hit=sum(r["status"]=="TP" for r in entered)
    mae=[r["mae_pct"] for r in entered if r["mae_pct"] is not None]
    return dict(total=len(rows),entered=len(entered),tp=hit,open=len(entered)-hit,pending=len(rows)-len(entered),
                gap=sum(r["gap"] for r in rows),rate=round(100*hit/len(entered),2) if entered else None,
                mae_avg=round(sum(mae)/len(mae),3) if mae else None,mae_worst=min(mae) if mae else None,
                horizons={str(h):dict(hit=sum(r[f"h{h}"]=="TP" for r in entered),
                   n=sum(r[f"h{h}"] in ("TP","NO_TP") for r in entered)) for h in BOUNCE_HOURS})

def bounce_projection(source,now):
    rows=[];seen=set()
    def ms(v):
        try:return stamp(v)
        except (ValueError,TypeError):return None
    for values in source:
        r=dict(zip(BOUNCE_KEYS,(values+[""]*len(BOUNCE_KEYS))[:len(BOUNCE_KEYS)]))
        if not r["id"] or r["id"] in seen or not re.fullmatch(r"[^\W_]{1,30}USDT",r["symbol"]):continue
        for k in ("signal_ms","detected_ms","entry_ms","cursor_ms","tp_ms"):r[k]=ms(r[k])
        if r["signal_ms"] is None or r["signal_ms"]>now:continue
        for k in ("gain_pct","rvol","entry","target","last_price"):
            try:
                v=float(str(r[k]).replace(",","."))
                r[k]=v if 0<v<float("inf") else None
            except (ValueError,TypeError):r[k]=None
        r["mae_pct"]=signed_number(r["mae_pct"])
        for k in ("invalid_entry","gap","context_new"):r[k]=str(r[k]).strip().lower()=="true"
        if r["status"] not in ("WAITING","TRACKING","TP"):continue
        if r["status"]=="TP" and not r["tp_ms"]:continue
        for k in BOUNCE_CONTEXT:r[k]=r[k] if r[k] in ("BUY","SELL") else "?"
        for h in BOUNCE_HOURS:
            if r[f"h{h}"] not in ("TP","NO_TP","PENDING"):r[f"h{h}"]="PENDING"
        d=datetime.fromtimestamp(r["signal_ms"]/1000,TR)
        r.update(slot=d.hour//4,day="weekend" if d.weekday()>=5 else "weekday")
        seen.add(r.pop("id"));rows.append(r)
    rows.sort(key=lambda r:r["signal_ms"],reverse=True)
    groups={}
    for cohort in ("valid","invalid","all"):
        for day in ("all","weekday","weekend"):
            sub=[r for r in rows if (cohort=="all" or (r["invalid_entry"]==(cohort=="invalid"))) and (day=="all" or r["day"]==day)]
            matrices={}
            for dim in BOUNCE_DIMENSIONS:
                def regime(r):
                    p=r[dim+"_ST"]+"/"+r[dim+"_STMA"]
                    return p if p in BOUNCE_REGIMES else "Bilinmiyor"
                matrices[dim]=[[bounce_stat([r for r in sub if r["slot"]==slot and regime(r)==state]) for state in BOUNCE_REGIMES] for slot in range(6)]
            groups[cohort+"/"+day]=dict(summary=bounce_stat(sub),slots=[bounce_stat([r for r in sub if r["slot"]==slot]) for slot in range(6)],matrices=matrices)
    return dict(groups=groups,rows=rows[:500],total=len(rows),ts=now//1000)

def bull_bounce():
    return bounce_projection(read_sheet("Bull Bounce Takip","A1:AD",BOUNCE_KEYS),int(time.time()*1000))

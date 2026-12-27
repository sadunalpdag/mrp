"""Fixed 20-day, spot-only Elliott comparison. No execution or trade gate.

V2 is read-only; Gemini sees independently generated candidate counts, never V2.
Legacy hybrid = V2/Gemini consensus; new hybrid = Gemini levels plus local trend/momentum confirmation.
Each 15m slot batches the two pairs and all newly closed higher timeframes.
"""
import hashlib
import io
import json
import math
import os
import queue
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

FRAMES = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
PAIRS = ("BTCUSDT", "ETHUSDT")
LEGACY_MODELS = ("V2", "Gemini", "Hybrid")
NEW_MODELS = ("V2 New", "Gemini Lite", "Hybrid V2")
MODELS = LEGACY_MODELS + NEW_MODELS
HOURS = (8, 24, 48, 72)
LEGACY_VERSION = "elliott-ai-v1"
VERSION = "elliott-ai-v2-lite"
START = int(datetime(2026,12,25,16,15,tzinfo=timezone.utc).timestamp())
SHEET = "Elliott AI Compare"
PREFIX = "elliott/ai-v1/parquet/"
PROMPT = """You are a paper-only classical Elliott analyst. Input contains only data available at each close.
Every item has its own confirmed swing candidates with rule-checked Fibonacci targets. Select a primary and
(optional) alternative candidate id using price context, momentum, volume, and shape. Prefer coherent classic
impulses and simple zigzags; wave 2 cannot pass wave 1 origin, wave 4 cannot overlap wave 1 in an impulse,
wave 3 cannot be shortest in a completed impulse. Fibonacci ratios are guidelines, not guarantees.
Do not fabricate pivots, prices, confidence, or future data. Never recommend or place a trade.
If no clear candidate, choose null. Return JSON object: {"choices":{"BTCUSDT:15m":{"primary":"id or null",
"alternative":"id or null"} ...}}. Use actual JSON null (not the string). Exactly the supplied item keys;
only candidate ids from that item. No prose. Do not force a count."""
LEGACY_PROMPT_HASH = hashlib.sha256(PROMPT.encode()).hexdigest()
PROMPT = """Paper-only Elliott scenario selector. Each key is independent. Candidates use classical rule-checked
confirmed pivots. Prices in candidate and OHLC arrays are basis points relative to the signal close (0).
Bars oldest first: [open, high, low, close] in basis points. Candidate points [barsAgo, priceBP, confirmedBarsAgo].
Select primary and optional alternative IDs, or JSON null if unclear. Evaluate wave shape, recent momentum,
trend and indicator context. No future data, recommendations or invented IDs. JSON only:
{"choices":{"<item key>":{"primary":null,"alternative":null}}}; exactly the supplied keys, distinct valid IDs."""
PROMPT_HASH = hashlib.sha256(PROMPT.encode()).hexdigest()
HEADER = ["pair","tf","model","slots","available","signals","direction_hit","direction_n",
          "fib_hit","fib_n","invalid","ambiguous","tp8","n8","tp24","n24","tp48","n48",
          "tp72","n72","worst_mae","paired_hit","paired_n","latest_wave","latest_side",
          "latest_target","latest_stop","latest_utc","study_start","study_end","updated",
          "requests_today","tokens_today","api_model","prompt_version","gap_n"]
Q = queue.Queue(maxsize=1)
_lock = threading.Lock()
_started = False


def dump(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False)


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def valid_bars(d, step):
    b = [x[:5] for x in d["market_bars"]]
    if len(b) < 40 or b[-1][0] != d["end"]:
        raise ValueError("stale bars")
    if any(len(x) != 5 or not all(number(v) for v in x) or not 0 < x[3] <= min(x[1], x[4]) <= max(x[1], x[4]) <= x[2] for x in b):
        raise ValueError("invalid OHLC")
    if any(y[0]-x[0] != step for x,y in zip(b,b[1:])):
        raise ValueError("gap")
    return b


def pivots(bars):
    """Independent confirmed ATR reversal points. Never use right-of-close data."""
    atr = bars[0][2]-bars[0][3]
    direction = 0
    extreme = None
    out = []
    for i, (t,o,h,l,c) in enumerate(bars):
        prev=bars[max(0,i-1)][4]
        atr=(13*atr+max(h-l,abs(h-prev),abs(l-prev)))/14
        if i<14 or not atr: continue
        if not direction:
            if abs(c-bars[0][4])<1.8*atr: continue
            direction=1 if c>bars[0][4] else -1
            extreme=(i,h if direction==1 else l)
            continue
        x=h if direction==1 else l
        if direction*(x-extreme[1])>0:
            extreme=(i,x)
        elif i-extreme[0]>=3 and direction*(extreme[1]-c)>=1.8*atr:
            out.append((extreme[0],direction,extreme[1],i))
            direction=-direction
            extreme=(i,h if direction==1 else l)
    return out


def candidate(p, bars):
    n=len(p)
    if n not in (3,4,5,6,7,8,9): return None
    sign=-p[0][1]
    a=[v*sign for _,_,v,_ in p]
    one=a[1]-a[0]
    if not one>0 or not a[0]<a[2]<a[1]: return None
    if n>=4 and a[3]<=a[1]: return None
    if n>=5 and not a[1]<a[4]<a[3]: return None
    if n>=6 and (a[5]<=a[3] or a[3]-a[2]<min(one,a[5]-a[4])): return None
    if n>=7 and not a[0]<a[6]<a[5]: return None
    if n>=8 and not a[6]<a[7]<a[5]: return None
    if n==9 and not a[8]<a[6]: return None
    # Check intervening wicks, not only pivot endpoints.
    for i in range(1,n):
        lo,hi=sorted((a[i-1],a[i]))
        for b in bars[p[i-1][0]+1:p[i][0]]:
            bh,bl=(b[2],b[3]) if sign==1 else (-b[3],-b[2])
            if bl<lo-abs(lo)*1e-9 or bh>hi+abs(hi)*1e-9: return None
    if n==3: wave,side,target,stop="3",1,a[2]+1.618*one,a[2]
    elif n==4: wave,side,target,stop="4",-1,a[3]-.382*(a[3]-a[2]),a[3]
    elif n==5: wave,side,target,stop="5",1,a[4]+one,a[4]
    elif n==6: wave,side,target,stop="A",-1,a[5]-.382*(a[5]-a[0]),a[5]
    elif n==7: wave,side,target,stop="B",1,a[6]+.618*(a[5]-a[6]),a[6]
    elif n==8: wave,side,target,stop="C",-1,a[7]-(a[5]-a[6]),a[7]
    else: wave,side,target,stop="ABC_REV",1,a[8]+.382*(a[5]-a[8]),a[8]
    if n==4 and target<=a[1] or n==5 and target<=a[3]: return None
    if n==5 and a[3]-a[2]<one and target-a[4]>a[3]-a[2]: return None
    if n==8 and target>=a[6]: return None
    target,stop,side=sign*target,sign*stop,sign*side
    entry=bars[-1][4]
    if min(target,stop)<=0 or not side*(target-entry)>0 or not side*(entry-stop)>0: return None
    # Don't project a level that was already crossed before this close.
    for b in bars[p[-1][0]+1:]:
        if (b[2]>=target or b[3]<=stop) if side==1 else (b[3]<=target or b[2]>=stop):
            return None
    points=[{"t":bars[j][0],"price":v,"confirmed":bars[k][0]} for j,_,v,k in p]
    ident=hashlib.sha256(dump([wave,points]).encode()).hexdigest()[:16]
    return dict(id=ident,wave=wave,side=side,target=target,stop=stop,points=points,
                w2_ratio=(a[1]-a[2])/one,w4_ratio=(a[3]-a[4])/(a[3]-a[2]) if n>=5 else None)


def candidates(bars):
    p=pivots(bars)
    return [c for n in range(3,min(len(p),9)+1) if (c:=candidate(p[-n:],bars))]


def v2_projection(d):
    f=d.get("comparison_v2",{}).get("active")
    if not f or f.get("result")!="open": return None
    side=f.get("side")
    target,stop,entry=f.get("target"),f.get("stop"),d["price"]
    if side not in (-1,1) or not all(number(x) for x in (target,stop,entry)) or not side*(target-entry)>0 or not side*(entry-stop)>0: return None
    return {k:f.get(k) for k in ("id","wave","side","target","stop","points")}


def trim_context(ind):
    # No outcome statistics or historical signals sent to the model.
    return {k:({a:b for a,b in v.items() if a not in ("stats","history","signal","bins")} if isinstance(v,dict) else v)
            for k,v in ind.items() if k in ("atr","rsi","volume","smc","fib")}


def trend_context(pair,boundary):
    # Already-running spot indicator snapshots. Never substitute a stale ST.
    try:
        if pair=="BTCUSDT":
            import btc_flag_context
            s=btc_flag_context._snapshot
            if s and s[0]==boundary*1000: return {"st":s[1],"stma":s[2]}
        else:
            import eth_pattern_context
            s=eth_pattern_context.at(boundary*1000)
            if s: return {"st":s["st"],"stma":s["ma"]}
    except Exception: pass
    return {"st":None,"stma":None}


def frame_trend(bars):
    ema=prev=lo=hi=None
    atr=0.
    ans={}
    for mode in ("ST","STMA"):
        ema=prev=lo=hi=None; atr=0.; side="BUY"
        for i,(_,o,h,l,c) in enumerate(bars):
            ema=c if ema is None else ema+(c-ema)*2/101
            tr=h-l if prev is None else max(h-l,abs(h-prev),abs(l-prev))
            atr=atr+tr/10 if i<10 else .9*atr+.1*tr
            if i>=9:
                lower,upper=(ema-.5*atr,ema+.5*atr) if mode=="STMA" else ((h+l)/2-3*atr,(h+l)/2+3*atr)
                if lo is not None:
                    if side=="SELL" and c>hi: side="BUY"
                    elif side=="BUY" and c<lo: side="SELL"
                    if prev>lo: lower=max(lo,lower)
                    if prev<hi: upper=min(hi,upper)
                lo,hi=lower,upper
            prev=c
        ans[mode]=side
    return dict(ans,bars=len(bars),source="closed-window approximation")

def prepare(data,boundary):
    items={}
    for pair in PAIRS:
        for tf,step in FRAMES.items():
            if boundary % step: continue
            d=data[pair][tf]
            if d["end"]!=boundary: raise ValueError("stale slot")
            bars=valid_bars(d,step)
            cs=candidates(bars)
            ctx=trend_context(pair,boundary)
            # Indicators across timeframes are context only, not trading gates.
            items[pair+":"+tf] = dict(pair=pair,tf=tf,entry=bars[-1][4],candidates=cs,
                 v2=v2_projection(d),v2_available=d.get("comparison_v2",{}).get("asof")==boundary,context=dict(candles=d["market_bars"][-48:],indicators=trim_context(d.get("indicators",{})),
                                                  st15=ctx,frame_trend=frame_trend(bars)))
    return items


def compact_indicators(ind):
    # Keep small scalar metrics only; prevent nested historical structures from exploding prompts.
    out={}
    for name,value in ind.items():
        if number(value):
            out[name]=round(value,5)
        elif isinstance(value,dict):
            vals={str(k)[:32]:round(v,5) if number(v) else v[:24] for k,v in value.items()
                  if number(v) or isinstance(v,str) and len(v)<=24}
            if vals: out[name]=dict(list(vals.items())[:10])
    return out


def compact_payload(items):
    payload={}
    for key,it in items.items():
        if not it["candidates"]:continue
        entry=it["entry"]
        ctx=it["context"]
        candles=ctx["candles"]
        last=candles[-1][0]
        step=FRAMES[it["tf"]]
        bp=lambda p:round((p/entry-1)*10000,1)
        payload[key]=dict(
            candidates=[dict(id=c["id"],wave=c["wave"],side=c["side"],target=bp(c["target"]),stop=bp(c["stop"]),
                    points=[[int((last-p["t"])/step),bp(p["price"]),int((last-p["confirmed"])/step)] for p in c["points"]],
                    w2_ratio=round(c["w2_ratio"],3),w4_ratio=None if c["w4_ratio"] is None else round(c["w4_ratio"],3))
                    for c in it["candidates"]],
            bars=[[bp(p) for p in b[1:5]] for b in candles[-16:]],
            indicators=compact_indicators(ctx.get("indicators",{})),
            st15=ctx.get("st15"),frame_trend={k:ctx["frame_trend"].get(k) for k in ("ST","STMA")})
    return payload


def hybrid_v2(selected,context):
    """Two of ST, STMA and 3-bar close momentum agree with Gemini direction.
    Use Gemini's own rule-checked Fibonacci levels, independent of V2."""
    if not selected:return None
    side=selected["side"]
    want="BUY" if side==1 else "SELL"
    trend=context.get("frame_trend",{})
    bars=context.get("candles",[])
    if len(bars)<4:return None
    momentum=side*(bars[-1][4]-bars[-4][4])>0
    votes=int(trend.get("ST")==want)+int(trend.get("STMA")==want)+int(momentum)
    return selected if votes>=2 else None


def ask(items):
    import requests
    key=os.getenv("GEMINI_API_KEY","").strip()
    if not key: raise RuntimeError("GEMINI_KEY_MISSING")
    model=(os.getenv("ELLIOTT_GEMINI_MODEL") or os.getenv("BTC_ST_GEMINI_MODEL") or
           os.getenv("BTC_SCALP_GEMINI_MODEL") or "gemini-2.5-flash").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{3,80}",model): raise ValueError("model")
    payload=compact_payload(items)
    if not payload: return {},{},model
    r=requests.post("https://generativelanguage.googleapis.com/v1beta/models/"+model+":generateContent",
        headers={"x-goog-api-key":key},
        json={"systemInstruction":{"parts":[{"text":PROMPT}]},
              "contents":[{"parts":[{"text":dump(payload)}]}],
              "generationConfig":{"responseMimeType":"application/json","temperature":0.1,"maxOutputTokens":768}},
        timeout=(5,35))
    r.raise_for_status()
    obj=r.json()
    usage=obj.get("usageMetadata") or {}
    try:
        parts=obj["candidates"][0]["content"]["parts"]
        raw=json.loads("".join(p.get("text","") for p in parts if not p.get("thought")))
        result=raw["choices"]
        if not isinstance(result,dict) or set(result)!=set(payload): raise ValueError("keys")
        for k,value in result.items():
            ids={c["id"] for c in payload[k]["candidates"]}
            if not isinstance(value,dict) or set(value)!={"primary","alternative"} or any(x is not None and (not isinstance(x,str) or x not in ids) for x in value.values()):
                raise ValueError("unknown candidate")
            if value["primary"] is not None and value["primary"]==value["alternative"]: raise ValueError("duplicate alternative")
        return result,usage,model
    except Exception:
        return None,usage,model


def new_row(boundary,it,model,f,status,alt=None):
    return dict(id=f"{boundary}:{it['pair']}:{it['tf']}:{model}",boundary=boundary,
                pair=it["pair"],tf=it["tf"],model=model,status=status,entry=it["entry"],
                side=f["side"] if f else 0,wave=f["wave"] if f else None,
                target=f["target"] if f else None,stop=f["stop"] if f else None,
                scenario=f,alternative=alt,st=it["context"]["frame_trend"]["ST"],stma=it["context"]["frame_trend"]["STMA"],
                last=boundary,mae=0.,tp_at=None,fib_at=None,fib_result=None,
                dir8=None, gap=False, outcomes={str(h):None for h in HOURS})


def make_rows(boundary,items,answers,revision=False):
    rows=[]
    for k,it in items.items():
        v=it["v2"]
        available=answers is not None or not it["candidates"]
        choice=(answers or {}).get(k,{})
        selected=next((c for c in it["candidates"] if c["id"]==choice.get("primary")),None)
        alt=next((c for c in it["candidates"] if c["id"]==choice.get("alternative")),None)
        hybrid=v if v and selected and v["side"]==selected["side"] else None
        v2_ok=it["v2_available"]
        if revision:
            models=(("V2 New",v if v2_ok else None,v2_ok,None),("Gemini Lite",selected,available,alt),
                    ("Hybrid V2",hybrid_v2(selected,it["context"]),available,None))
        else:
            models=(("V2",v if v2_ok else None,v2_ok,None),("Gemini",selected,available,alt),
                    ("Hybrid",hybrid if v2_ok else None,available and v2_ok,None))
        for model,f,ok,alternative in models:
            rows.append(new_row(boundary,it,model,f,"signal" if f else "wait" if ok else "unavailable",alternative))
    return rows


def advance(row,bars):
    if row["status"]!="signal" or row["gap"] or row["last"]>=row["boundary"]+72*3600: return False
    before=(row["mae"],row["tp_at"],row["fib_result"],row["dir8"],tuple(row["outcomes"].values()))
    for t,o,h,l,c in bars:
        if t<=row["last"]: continue
        if t>row["boundary"]+72*3600: break
        if t!=row["last"]+900:
            row["gap"]=True
            return True
        s,e=row["side"],row["entry"]
        adverse=(l/e-1)*100 if s==1 else (1-h/e)*100
        if row["tp_at"] is None:
            row["mae"]=min(row["mae"],adverse)
            if (h>=e*1.01 if s==1 else l<=e*.99): row["tp_at"]=t
        if row["fib_result"] is None:
            hit=h>=row["target"] if s==1 else l<=row["target"]
            invalid=l<=row["stop"] if s==1 else h>=row["stop"]
            if hit or invalid:
                row["fib_result"]="both" if hit and invalid else "hit" if hit else "invalid"
                row["fib_at"]=t
            elif t>=row["boundary"]+72*3600:
                row["fib_result"]="timeout"
                row["fib_at"]=t
        for hrs in HOURS:
            if t==row["boundary"]+hrs*3600:
                row["outcomes"][str(hrs)]=int(row["tp_at"] is not None and row["tp_at"]<=t)
                if hrs==8: row["dir8"]=int(s*(c-e)>0)
        row["last"]=t
    return before!=(row["mae"],row["tp_at"],row["fib_result"],row["dir8"],tuple(row["outcomes"].values()))


def report(state,now):
    allr=state["rows"]
    groups={}
    for r in allr: groups.setdefault((r["pair"],r["tf"],r["model"]),[]).append(r)
    paired={}
    for r in allr:
        if r["status"]=="signal" and r["dir8"] is not None:
            paired.setdefault((r["pair"],r["tf"],r["boundary"]),{})[r["model"]]=r
    day=now//86400
    attempts=[v for k,v in state["attempts"].items() if int(k)//86400==day]
    requests=sum(bool(v.get("sent")) for v in attempts)
    tokens=sum(v.get("usage",{}).get("totalTokenCount",0) or 0 for v in attempts)
    api_model=next((v["model"] for v in reversed(list(state["attempts"].values())) if v.get("model")),"")
    output=[HEADER]
    for pair in PAIRS:
        for tf in FRAMES:
            for model in MODELS:
                revised=model in NEW_MODELS
                paired_models={"V2 New","Gemini Lite"} if revised else {"V2","Gemini"}
                common=[rs for (p,f,_),rs in paired.items() if p==pair and f==tf and paired_models<=set(rs)]
                start=state.get("revision_start",0) if revised else state["start"]
                end=state["start"]+20*86400 if revised else state.get("revision_start") or state["start"]+20*86400
                rs=groups.get((pair,tf,model),[])
                signals=[r for r in rs if r["status"]=="signal"]
                dr=[r["dir8"] for r in signals if r["dir8"] is not None]
                results=[r["fib_result"] for r in signals if r["fib_result"] in ("hit","invalid","timeout")]
                tp=[]
                for hrs in HOURS:
                    out=[r["outcomes"][str(hrs)] for r in signals if r["outcomes"][str(hrs)] is not None]
                    tp += [sum(out),len(out)]
                last=max(signals,key=lambda r:r["boundary"],default={})
                output.append([pair,tf,model,len(rs),sum(r["status"]!="unavailable" for r in rs),len(signals),sum(dr),len(dr),
                    results.count("hit"),len(results),results.count("invalid"),sum(r["fib_result"]=="both" for r in signals),
                    *tp,min((r["mae"] for r in signals),default=0),sum(rs[model]["dir8"] for rs in common if model in rs),sum(model in rs for rs in common),
                    last.get("wave") or "",last.get("side") or 0,last.get("target") or "",last.get("stop") or "",
                    last.get("boundary") or 0,start,end,now,requests,tokens,api_model,VERSION if revised else LEGACY_VERSION,
                    sum(r["gap"] for r in signals)])
    return output


class Study:
    def __init__(self,root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/"state.json"
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {"start":0,"rows":[],"attempts":{},"last":0}
        self.pending=self.root/"pending"
        self.pending.mkdir(exist_ok=True)
    def save(self):
        tmp=self.path.with_suffix(".tmp")
        with tmp.open("w") as f:
            f.write(dump(self.state)); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,self.path)
    def process(self,data,boundary,now,call=ask):
        st=self.state
        if boundary<START or boundary>START+23*86400 or boundary<=st["last"]: return
        bars={p:valid_bars(data[p]["15m"],900) for p in PAIRS}
        if any(b[-1][0]!=boundary for b in bars.values()): raise ValueError("stale outcome slot")
        if not st["start"]: st["start"]=START
        changed=[]
        for row in st["rows"]:
            if advance(row,bars[row["pair"]]): changed.append(row)
        usage=None
        if st["start"]<=boundary<st["start"]+20*86400 and now-boundary<=240:
            items=prepare(data,boundary)
            if not st.get("revision_start"):
                st["revision_start"]=boundary
                self.save()
            attempt_key=str(boundary)
            attempted=st["attempts"].get(attempt_key)
            if attempted is None:
                cap=max(0,min(96,int(os.getenv("ELLIOTT_GEMINI_DAILY_LIMIT","96"))))
                used=sum(bool(a.get("sent")) for k,a in st["attempts"].items() if int(k)//86400==boundary//86400)
                any_c=any(v["candidates"] for v in items.values())
                attempted={"sent":any_c and used<cap,"usage":{},"model":None,"answers":None,"version":VERSION}
                st["attempts"][attempt_key]=attempted
                self.save()  # claim before API dispatch, no retry after uncertain billing
                if attempted["sent"]:
                    try:
                        answers,u,m=call(items)
                        attempted.update(answers=answers,usage=u,model=m)
                    except Exception as exc:
                        print("EW_AI_REQUEST_FAILED",type(exc).__name__,flush=True)
                    self.save()
            answers=attempted["answers"] if attempted.get("version")==VERSION else None
            # If the response falls after freshness cutoff it isn't used.
            if time.time()-boundary>300 and call is ask: answers=None
            new=make_rows(boundary,items,answers,revision=True)
            st["rows"].extend(new)
            changed.extend(new)
            usage={"boundary":boundary,**attempted,"inputs":{k:dict(v) for k,v in items.items()}}
        # Save event before marking slot handled; retry R2 independent of model.
        dest=self.pending/(str(boundary)+".json")
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(dump({"boundary":boundary,"changed":changed,"usage":usage,"version":VERSION,"prompt_hash":PROMPT_HASH}))
        os.replace(tmp,dest)
        st["last"]=boundary
        self.save()


def archive_pending(study,client,bucket):
    import pyarrow as pa
    import pyarrow.parquet as pq
    for path in sorted(study.pending.glob("*.json"))[:12]:
        evt=json.loads(path.read_text())
        b=evt["boundary"]
        rows=[]
        for r in evt["changed"]:
            rows.append(dict(boundary=b,kind="outcome",record_id=r["id"],pair=r["pair"],timeframe=r["tf"],
                model=r["model"],issued=r["boundary"],status=r["status"],side=r["side"],entry=r["entry"],
                target=r["target"],stop=r["stop"],mae=r["mae"],tp_at=r["tp_at"],fib_result=r["fib_result"],
                fib_at=r["fib_at"],direction8=r["dir8"],tp8=r["outcomes"]["8"],tp24=r["outcomes"]["24"],
                tp48=r["outcomes"]["48"],tp72=r["outcomes"]["72"],data_gap=r["gap"],
                payload=dump(r),prompt_hash=LEGACY_PROMPT_HASH if r["model"] in LEGACY_MODELS else PROMPT_HASH))
        if evt["usage"] is not None:
            rows.append(dict(boundary=b,kind="request",record_id=str(b),payload=dump(evt["usage"]),prompt_hash=PROMPT_HASH if evt["usage"].get("version")==VERSION else LEGACY_PROMPT_HASH))
        if not rows:
            path.unlink(); continue
        I,S,F,B=pa.int64(),pa.string(),pa.float64(),pa.bool_()
        schema=pa.schema([(k,t) for k,t in [
            ("boundary",I),("kind",S),("record_id",S),("pair",S),("timeframe",S),("model",S),("issued",I),
            ("status",S),("side",I),("entry",F),("target",F),("stop",F),("mae",F),("tp_at",I),("fib_result",S),
            ("fib_at",I),("direction8",I),("tp8",I),("tp24",I),("tp48",I),("tp72",I),("data_gap",B),
            ("payload",S),("prompt_hash",S)]])
        buf=io.BytesIO()
        pq.write_table(pa.Table.from_pylist(rows,schema=schema),buf,compression="zstd")
        raw=buf.getvalue()
        # Unique immutable event partitions: previously archived snapshots never overwritten.
        day=datetime.fromtimestamp(b,timezone.utc).strftime("%Y/%m/%d")
        sha=hashlib.sha256(raw).hexdigest()
        key=PREFIX+day+"/"+str(b)+"-"+sha[:16]+".parquet"
        try:
            client.put_object(Bucket=bucket,Key=key,Body=raw,ContentType="application/vnd.apache.parquet",Metadata={"sha256":sha},IfNoneMatch="*")
        except Exception as exc:
            if getattr(exc,"response",{}).get("ResponseMetadata",{}).get("HTTPStatusCode")!=412: raise
        head=client.head_object(Bucket=bucket,Key=key)
        if head["ContentLength"]!=len(raw) or head.get("Metadata",{}).get("sha256")!=sha: raise ValueError("R2 verification")
        path.unlink()
        print("EW_AI_PARQUET",b,len(rows),len(raw),flush=True)


def publish(rows):
    import gspread
    from google.oauth2.service_account import Credentials
    from crash_sheets_dashboard import DEFAULT_EMA_FILTER_ID
    raw=os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON","").strip()
    if not raw: raise RuntimeError("missing service account")
    scope=["https://www.googleapis.com/auth/spreadsheets"]
    creds=Credentials.from_service_account_info(json.loads(raw),scopes=scope) if raw.startswith("{") else Credentials.from_service_account_file(raw,scopes=scope)
    client=gspread.authorize(creds)
    if hasattr(client,"set_timeout"): client.set_timeout(15)
    book=client.open_by_key(os.getenv("CRASH_SHEETS_TARGET_ID") or DEFAULT_EMA_FILTER_ID)
    try: tab=book.worksheet(SHEET)
    except gspread.WorksheetNotFound:
        tab=book.add_worksheet(title=SHEET,rows=40,cols=len(HEADER)); tab.freeze(rows=1)
    existing=tab.row_values(1)
    if existing and existing!=HEADER: raise ValueError("unexpected sheet schema")
    if tab.row_count<len(rows):tab.resize(rows=len(rows))
    tab.update(range_name=f"A1:AJ{len(rows)}",values=rows,raw=True)
    print("EW_AI_SHEETS",len(rows)-1,flush=True)


def loop():
    study=Study(Path(os.getenv("DATA_DIR") or "/data")/"elliott_ai_v1")
    last_publish=0
    client=bucket=None
    while True:
        try:
            data,boundary=Q.get(timeout=45)
            study.process(data,boundary,int(time.time()))
        except queue.Empty: pass
        except Exception as exc: print("EW_AI_PROCESS",type(exc).__name__,flush=True)
        try:
            if client is None:
                from btc_st_ai_prediction import storage
                client,bucket=storage()
            archive_pending(study,client,bucket)
        except Exception as exc: print("EW_AI_ARCHIVE_RETRY",type(exc).__name__,flush=True)
        if study.state["start"] and study.state["last"]!=last_publish:
            try:
                publish(report(study.state,int(time.time())))
                last_publish=study.state["last"]
            except Exception as exc: print("EW_AI_SHEET_RETRY",type(exc).__name__,flush=True)


def offer(data,boundary):
    global _started
    if os.getenv("ELLIOTT_AI_COMPARE_ENABLED","1")!="1": return
    with _lock:
        if not _started:
            threading.Thread(target=loop,name="elliott-ai-paper",daemon=True).start()
            _started=True
    try: Q.put_nowait((data,boundary))
    except queue.Full: pass

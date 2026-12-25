"""Independent BTCUSDT USD-M paper study. No credentials for orders, no broker calls."""
import datetime as dt
import hashlib, io, json, math, os, re, time
from pathlib import Path
from zoneinfo import ZoneInfo

TITLE="BTC AI Scalp V2"
PREFIX="btc-ai-scalp-v2/paper"
INITIAL=1000.0
TP=.002
STOP=.002
DAILY_TARGET=.02
DAILY_LOSS=.01
FEE=.0005   # paper assumptions, not an exchange account quote
SLIP=.0001
HOLD=1800
ZONE=ZoneInfo("Europe/Paris")
PROMPT_VERSION="btc-scalp-paper-v2-1"
PROMPT="""You are an isolated BTCUSDT paper scalping research model. Never execute or recommend real orders.
Use only the provided closed candles, computed indicators and matured paper outcomes. Predict the mutually
exclusive first +0.2% move, first -0.2% move, or neither in the next 30 minutes. Prefer WAIT when unclear.
Consider volatility, trend, momentum and cost estimates. Do not force trades to meet a daily target.
Return JSON with decision LONG/SHORT/WAIT, p_up, p_down, p_neither (sum 1), regime, and concise Turkish reason.
The probabilities are experimental estimates, not calibrated guarantees. Do not change rules or invent data."""
HEADER=["kind","payload"]
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)
def localday(t):return dt.datetime.fromtimestamp(t,ZONE).date().isoformat()
def cap():return min(480,max(0,int(os.getenv("BTC_SCALP_V2_GEMINI_DAILY_LIMIT","96"))))
def new_state(now):
    return dict(version=PROMPT_VERSION,balance=INITIAL,day=localday(now),day_start=INITIAL,
                calls=0,last_slot=0,last_bar=0,position=None,pending=None,events=[],last=None,
                closed=0,wins=0,net=0.0,peak=INITIAL,drawdown=0.0,r2="pending")

def save(path,state):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        f.write(dump(state));f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def archive(state,client,bucket):
    import pyarrow as pa, pyarrow.parquet as pq
    def put(key,rows):
        buf=io.BytesIO()
        table=pa.Table.from_pylist(rows,schema=pa.schema([("utc",pa.int64()),("kind",pa.string()),("payload",pa.string())]))
        pq.write_table(table,buf,compression="zstd")
        raw=buf.getvalue(); sha=hashlib.sha256(raw).hexdigest()
        client.put_object(Bucket=bucket,Key=key,Body=raw,ContentType="application/vnd.apache.parquet",Metadata={"sha256":sha})
        head=client.head_object(Bucket=bucket,Key=key)
        if head["ContentLength"]!=len(raw) or head.get("Metadata",{}).get("sha256")!=sha:raise ValueError("R2_VERIFY")
    day=dt.datetime.fromtimestamp(state["last_slot"],dt.timezone.utc).date().isoformat()
    rows=[dict(utc=r["t"],kind=r["kind"],payload=dump(r)) for r in state["events"]
          if dt.datetime.fromtimestamp(r["t"],dt.timezone.utc).date().isoformat()==day]
    put(PREFIX+"/daily/"+day[:4]+"/"+day[5:7]+"/"+day+".parquet",rows)
    put(PREFIX+"/latest.parquet",[dict(utc=state["last_slot"],kind="state",payload=dump(state))])

def restore(path,client,bucket):
    if path.exists():return json.loads(path.read_text())
    import pyarrow.parquet as pq
    try:res=client.get_object(Bucket=bucket,Key=PREFIX+"/latest.parquet")
    except Exception as exc:
        if getattr(exc,"response",{}).get("Error",{}).get("Code") in ("404","NoSuchKey","NotFound"):
            return new_state(int(time.time()))
        raise
    body=res["Body"]
    try:raw=body.read(4_000_001)
    finally:body.close()
    if len(raw)>4_000_000 or hashlib.sha256(raw).hexdigest()!=res.get("Metadata",{}).get("sha256"):
        raise ValueError("R2_RESTORE_VERIFY")
    rows=pq.read_table(io.BytesIO(raw)).to_pylist()
    if len(rows)!=1 or rows[0]["kind"]!="state":raise ValueError("R2_RESTORE_SCHEMA")
    state=json.loads(rows[0]["payload"])
    if state["version"]!=PROMPT_VERSION:raise ValueError("R2_RESTORE_VERSION")
    return state

def event(st,kind,t,**fields):
    item=dict(kind=kind,t=int(t),**fields)
    st["events"].append(item)
    st["events"]=st["events"][-2500:]
    if kind=="decision":st["last"]=item
    # Controlled fields only. No prompt, secret, API response or order state.
    print("BTC_SCALP_V2",dump(item),flush=True)
    return item

def market(slot):
    import requests
    from crash_rest_budget import BUDGET,estimated_weight
    path="/fapi/v1/klines";params={"symbol":"BTCUSDT","interval":"1m","limit":480,"endTime":slot*1000-1}
    BUDGET.reserve("paper",estimated_weight(path,params),"scalp_v2_klines")
    r=requests.get("https://fapi.binance.com"+path,params=params,timeout=(5,12))
    BUDGET.observe(r.headers,r.status_code,r.headers.get("Retry-After",0))
    r.raise_for_status()
    out=[]
    for v in r.json():
        t=int(v[0])//1000;o,h,l,c,vol=map(float,v[1:6])
        if int(v[6])!=t*1000+59999 or not all(math.isfinite(x) for x in (o,h,l,c,vol)) or not 0<l<=min(o,c)<=max(o,c)<=h or vol<0:raise ValueError("INVALID_BAR")
        out.append((t,o,h,l,c,vol))
    if len(out)<120 or out[-1][0]+60!=slot or any(b[0]-a[0]!=60 for a,b in zip(out,out[1:])):
        raise ValueError("STALE_OR_GAP")
    return out

def ema(xs,n):
    v=xs[0]
    for x in xs[1:]:v+=(x-v)*2/(n+1)
    return v

def features(bars):
    out={}
    for n in (1,3,5,15,60):
        size=n*60; groups={}
        for x in bars:groups.setdefault(x[0]//size*size,[]).append(x)
        b=[(rs[0][1],max(x[2] for x in rs),min(x[3] for x in rs),rs[-1][4],sum(x[5] for x in rs)) for t,rs in sorted(groups.items()) if len(rs)==n and rs[0][0]==t and rs[-1][0]+60==t+size]
        if len(b)<2:continue
        cs=[x[3] for x in b];d=[y-x for x,y in zip(cs,cs[1:])][-14:]
        gains=sum(max(x,0) for x in d);loss=sum(max(-x,0) for x in d)
        tr=[max(y[1]-y[2],abs(y[1]-x[3]),abs(y[2]-x[3])) for x,y in zip(b,b[1:])]
        atr=sum(tr[-14:])/len(tr[-14:]);rsi=100-100/(1+gains/loss) if loss else (100 if gains else 50)
        out[str(n)+"m"]=dict(close=cs[-1],change_pct=(cs[-1]/cs[-2]-1)*100,ema9=ema(cs,9),
            ema21=ema(cs,21),macd=ema(cs,12)-ema(cs,26),rsi=rsi,atr=atr,volume=b[-1][4],samples=len(b))
    return out

def ask(st,bars,ft):
    import requests
    key=os.getenv("GEMINI_API_KEY","").strip()
    model=os.getenv("BTC_SCALP_V2_GEMINI_MODEL",os.getenv("BTC_SCALP_GEMINI_MODEL","gemini-2.5-flash")).strip()
    if not key:raise RuntimeError("GEMINI_KEY_MISSING")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}",model):raise ValueError("MODEL")
    schema={"type":"OBJECT","properties":{"decision":{"type":"STRING","enum":["LONG","SHORT","WAIT"]},
            "p_up":{"type":"NUMBER"},"p_down":{"type":"NUMBER"},"p_neither":{"type":"NUMBER"},
            "regime":{"type":"STRING"},"reason":{"type":"STRING"}},"required":["decision","p_up","p_down","p_neither","regime","reason"]}
    closed=[{k:r.get(k) for k in ("side","net","result","regime","confidence","reason")} for r in st["events"] if r["kind"]=="close"][-24:]
    payload=dict(symbol="BTCUSDT",price=bars[-1][4],features=ft,closed_1m=bars[-30:],
                 outcomes=closed,fee_per_side=FEE,slippage_per_side=SLIP,tp=TP,stop=STOP)
    r=requests.post("https://generativelanguage.googleapis.com/v1beta/models/"+model+":generateContent",
        headers={"x-goog-api-key":key},json={"systemInstruction":{"parts":[{"text":PROMPT}]},
        "contents":[{"parts":[{"text":dump(payload)}]}],"generationConfig":{"responseMimeType":"application/json","responseSchema":schema,"temperature":.1,"maxOutputTokens":1024}},timeout=(5,30))
    r.raise_for_status();obj=r.json()
    parts=obj["candidates"][0]["content"]["parts"]
    d=json.loads("".join(p.get("text","") for p in parts if not p.get("thought")))
    probs=[d.get(k) for k in ("p_up","p_down","p_neither")]
    if d.get("decision") not in ("LONG","SHORT","WAIT") or any(not isinstance(p,(int,float)) or isinstance(p,bool) or not math.isfinite(p) or not 0<=p<=1 for p in probs) or abs(sum(probs)-1)>.03:raise ValueError("GEMINI_SCHEMA")
    for k in ("reason","regime"):
        if not isinstance(d.get(k),str) or not d[k].strip():raise ValueError("GEMINI_SCHEMA")
        d[k]=" ".join(d[k].split())[:300 if k=="reason" else 40]
    d["model"]=model
    d["tokens"]=int((obj.get("usageMetadata",{}).get("totalTokenCount") or 0))
    return d

def advance(st,bars):
    # Only future closed 1m candles are eligible for a paper fill.
    if not st["position"] and not st["pending"]:st["last_bar"]=bars[-1][0];return
    after=[b for b in bars if b[0]>st["last_bar"]]
    if after and st["last_bar"] and after[0][0]!=st["last_bar"]+60:raise ValueError("UNRESOLVED_PAPER_GAP")
    for t,o,h,l,c,v in after:
        p=st["pending"]
        if p and t>=p["eligible"]:
            if t-p["eligible"]>180:
                event(st,"cancel",t,reason="Sanal giriş zamanında doğrulanamadı");st["pending"]=None
            else:
                side=1 if p["side"]=="LONG" else -1
                entry=o*(1+side*SLIP)
                notional=min(st["balance"],st["balance"]*.002/(STOP+2*(FEE+SLIP)))
                st["position"]=dict(**p,entry=entry,qty=notional/entry,opened=t,target=entry*(1+side*TP),stop=entry*(1-side*STOP))
                st["pending"]=None;event(st,"open",t,side=p["side"],entry=entry,target=st["position"]["target"],stop=st["position"]["stop"],reason=p["reason"])
        p=st["position"]
        if p:
            side=1 if p["side"]=="LONG" else -1
            hit=h>=p["target"] if side==1 else l<=p["target"]
            stop=l<=p["stop"] if side==1 else h>=p["stop"]
            if hit or stop or t+60>=p["opened"]+HOLD:
                # If both touched, assume the adverse outcome; gap-through stop fills at the worse open.
                level=(min(o,p["stop"]) if side==1 else max(o,p["stop"])) if stop else p["target"] if hit else c
                exit_price=level*(1-side*SLIP)
                net=side*(exit_price-p["entry"])*p["qty"]-FEE*(p["entry"]+exit_price)*p["qty"]
                st["balance"]+=net;st["net"]+=net;st["closed"]+=1;st["wins"]+=int(net>0)
                st["peak"]=max(st["peak"],st["balance"]);st["drawdown"]=max(st["drawdown"],st["peak"]-st["balance"])
                event(st,"close",t+60,side=p["side"],entry=p["entry"],exit=exit_price,net=net,
                      result="STOP_BOTH" if hit and stop else "STOP" if stop else "TP" if hit else "TIMEOUT",
                      confidence=p["confidence"],regime=p["regime"],reason=p["reason"])
                st["position"]=None
        st["last_bar"]=t

def report(st):
    pos=st["position"]; pending=st["pending"]
    return dict(paper=True,model=PROMPT_VERSION,balance=st["balance"],initial=INITIAL,day=st["day"],
                day_start=st["day_start"],day_net=st["balance"]-st["day_start"],daily_target=st["day_start"]*DAILY_TARGET,
                stop_daily=st["day_start"]*DAILY_LOSS,calls=st["calls"],cap=cap(),closed=st["closed"],wins=st["wins"],
                net=st["net"],drawdown=st["drawdown"],last=st["last"],position=pos,pending=pending,archive=st["r2"],
                updated=st["last_slot"],fee=FEE,slip=SLIP,tp=TP,stop=STOP)
def publish(st):
    from __main__ import _get_gspread_client, GOOGLE_SHEETS_ID
    from gspread.exceptions import WorksheetNotFound
    cli=_get_gspread_client()
    if hasattr(cli,"set_timeout"):cli.set_timeout(15)
    book=cli.open_by_key(GOOGLE_SHEETS_ID)
    try:tab=book.worksheet(TITLE)
    except WorksheetNotFound:tab=book.add_worksheet(title=TITLE,rows=160,cols=2);tab.freeze(rows=1)
    head=tab.row_values(1)
    if head and head!=HEADER:raise ValueError("SCALP_SHEET_SCHEMA")
    rows=[HEADER,["summary",dump(report(st))]]+[[r["kind"],dump(r)] for r in st["events"][-120:][::-1]]
    rows += [["",""]]*(122-len(rows))
    tab.update(range_name="A1:B122",values=rows,raw=True)

def step(st,path,slot):
    if slot<=st["last_slot"]:return
    # Claim first: a terminated Gemini request is never automatically billed twice.
    st["last_slot"]=slot
    if st["day"]!=localday(slot):
        st["day"]=localday(slot);st["day_start"]=st["balance"];st["calls"]=0
    save(path,st)
    d=None; price=None; reason=""; decision="WAIT"; gate=""
    try:
        bars=market(slot);price=bars[-1][4];advance(st,bars);ft=features(bars)
        diff=st["balance"]-st["day_start"]
        if st["position"] or st["pending"]:gate="Sanal pozisyon/giriş bekliyor"
        elif diff>=st["day_start"]*DAILY_TARGET:gate="Günlük hedefe ulaşıldı"
        elif diff<=-st["day_start"]*DAILY_LOSS:gate="Günlük zarar limiti"
        elif st["r2"]=="error":gate="R2 arşiv onayı bekleniyor"
        elif st["calls"]>=cap():gate="Gemini günlük kotası doldu"
        elif slot%(8*3600)>=8*3600-2400:gate="Varsayılan fonlama penceresi yaklaşıyor"
        elif ft.get("3m",{}).get("atr",0)<price*.0004:gate="3 dakika volatilitesi yetersiz"
        elif time.time()-slot>140:gate="Gecikmiş karar"
        else:
            st["calls"]+=1;save(path,st);d=ask(st,bars,ft);reason=d["reason"]
            proposed=d["decision"];p=d["p_up"] if proposed=="LONG" else d["p_down"]
            # Conservative estimated net edge; uncalibrated probabilities used only in this paper experiment.
            ev=p*TP-(1-p)*STOP-2*(FEE+SLIP)
            if proposed=="WAIT":gate="Gemini bekliyor"
            elif ev<=0 or p<.8:gate="Tahmini net avantaj yetersiz"
            elif time.time()-slot>150:gate="Gemini yanıtı gecikti"
            else:
                decision=proposed
                st["pending"]=dict(side=decision,eligible=(int(time.time())//60+1)*60,
                    confidence=p,regime=d["regime"],reason=reason)
                gate="Sanal giriş onaylandı; sonraki mum bekleniyor"
    except Exception as exc:
        known={"INVALID_BAR","STALE_OR_GAP","UNRESOLVED_PAPER_GAP","GEMINI_SCHEMA","GEMINI_KEY_MISSING","MODEL"}
        tag=str(exc) if str(exc) in known else type(exc).__name__
        code=getattr(getattr(exc,"response",None),"status_code",None)
        gate="Veri veya Gemini erişimi: "+tag+(" HTTP "+str(code) if code else "")
    event(st,"decision",slot,decision=decision,price=price,reason=reason or gate,gate=gate,
          model_decision=d.get("decision") if d else None,p_up=d.get("p_up") if d else None,
          p_down=d.get("p_down") if d else None,p_neither=d.get("p_neither") if d else None,
          regime=d.get("regime") if d else None,gemini_model=d.get("model") if d else None,
          tokens=d.get("tokens") if d else None,balance=st["balance"])
    save(path,st)
def run():
    from btc_st_ai_prediction import storage
    root=Path(os.getenv("DATA_DIR") or "/data")/"btc_ai_scalp_v2"
    root.mkdir(parents=True,exist_ok=True);path=root/"state.json"
    st=client=bucket=None;last_published=0
    print("BTC_SCALP_V2 START PAPER_ONLY",flush=True)
    while True:
        try:
            if st is None:
                client,bucket=storage();st=restore(path,client,bucket)
                if st["last_slot"] and (not st["last"] or st["last"]["t"]!=st["last_slot"]):
                    event(st,"decision",st["last_slot"],decision="WAIT",reason="Önceki karar yeniden başlatma nedeniyle tamamlanmadı",gate="INTERRUPTED",balance=st["balance"])
                save(path,st)
            slot=int((time.time()-10)//180)*180
            if slot>st["last_slot"]:
                step(st,path,slot)
                try:
                    st["r2"]="ok";archive(st,client,bucket)
                except Exception as exc:
                    st["r2"]="error";print("BTC_SCALP_V2 R2_ERROR",type(exc).__name__,flush=True)
                save(path,st)
            if st["last_slot"]!=last_published:
                try:publish(st);last_published=st["last_slot"];print("BTC_SCALP_V2 SHEET_OK",last_published,flush=True)
                except Exception as exc:print("BTC_SCALP_V2 SHEET_ERROR",type(exc).__name__,flush=True)
        except Exception as exc:print("BTC_SCALP_V2 ERROR",type(exc).__name__,flush=True)
        time.sleep(max(2,min(30,180-(time.time()-10)%180)))

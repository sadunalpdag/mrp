"""BTC ST research only. No broker, order, or exchange API calls."""
import os
import time
import json
import math
import hashlib
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO

STEP = 900000
HORIZONS = (1, 4)
TARGETS = ("st", "ma", "price")
VERSION = "btc-st-v1"
PREFIX = "btc-ai-trend-prediction/v1"
_lock = threading.Lock()
_started = False

def log(*args):
    print("[BTC AI TREND]", *args, flush=True)

def dump(v):
    return json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

def num(v):
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None

def features(snap):
    t, st, ma, series = snap
    row = series[t]
    if st not in ("BUY", "SELL") or ma not in ("BUY", "SELL"):
        raise ValueError("bad direction")
    price = num(row[17])
    if not price or price <= 0:
        raise ValueError("bad price")
    out = {"st": st, "ma": ma, "price": price}
    for name, offset in (("st", 0), ("ma", 8)):
        for field, index in (("distance", 0), ("atr", 1), ("speed", 2), ("threshold", 4)):
            out[name+"_"+field] = num(row[offset+index])
        out[name+"_trend"] = row[offset+3]
    if any(out[k] is None for k in ("st_distance", "ma_distance", "st_atr", "ma_atr")):
        raise ValueError("missing distance")
    # Only closed-candle contemporaneous values. Never include forward-result fields.
    out["history"] = [
        {"t": k, "price": num(v[17]), "st_distance": num(v[0]),
         "st_atr": num(v[1]), "st_speed": num(v[2]), "ma_distance": num(v[8]),
         "ma_atr": num(v[9]), "ma_speed": num(v[10])}
        for k, v in sorted(series.items()) if k <= t
    ][-20:]
    return out

def day(t):
    return datetime.fromtimestamp(t/1000, timezone.utc).strftime("%Y-%m-%d")

def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS research (t INTEGER PRIMARY KEY, payload TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS obs (t INTEGER PRIMARY KEY, payload TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS attempts (t INTEGER PRIMARY KEY, created INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS predictions (
      t INTEGER NOT NULL, h INTEGER NOT NULL, target TEXT NOT NULL,
      baseline REAL NOT NULL, stat REAL NOT NULL, ai REAL, hybrid REAL NOT NULL,
      weight REAL NOT NULL, model TEXT, version TEXT NOT NULL, actual INTEGER,
      evaluated_at INTEGER, PRIMARY KEY(t,h,target));
    CREATE TABLE IF NOT EXISTS dirty (d TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY);
    """)

def mark(db, t):
    db.execute("INSERT OR IGNORE INTO dirty VALUES (?)", (day(t),))

def resolve(db, t, f):
    for h in HORIZONS:
        old_t = t-h*STEP
        old = db.execute("SELECT payload FROM obs WHERE t=?", (old_t,)).fetchone()
        if not old:
            continue
        start = json.loads(old[0])
        values = {"st": int(f["st"]=="BUY"), "ma": int(f["ma"]=="BUY"),
                  "price": int(f["price"]>start["price"])}
        for k, v in values.items():
            # Exclude exact-flat prices from binary direction scoring.
            if k == "price" and f["price"] == start["price"]:
                continue
            if db.execute("UPDATE predictions SET actual=?, evaluated_at=? WHERE t=? AND h=? AND target=? AND actual IS NULL",
                          (v,t,old_t,h,k)).rowcount:
                mark(db, old_t)

def bucket(f, target):
    if target == "price":
        return (f["st"], f["ma"])
    d = f[target+"_distance"]
    return (f[target], 0 if d<.3 else 1 if d<.6 else 2 if d<1 else 3 if d<2 else 4)

def training(db, t, h, target):
    return db.execute("""SELECT o.payload,p.actual,p.stat,p.ai,p.baseline,p.hybrid
       FROM predictions p JOIN obs o ON p.t=o.t
       WHERE p.h=? AND p.target=? AND p.actual IS NOT NULL AND p.evaluated_at<=?
       AND p.t<? ORDER BY p.t DESC LIMIT 2000""", (h,target,t,t)).fetchall()

def stat_model(f, target, samples):
    baseline = .5 if target=="price" else float(f[target]=="BUY")
    # Smoothed empirical probability, with persistence prior and state/distance buckets.
    prior = .5 if target=="price" else (.95 if baseline else .05)
    broad = [(json.loads(x[0]), x[1]) for x in samples]
    same = [y for x,y in broad if (x["st"],x["ma"])==(f["st"],f["ma"])] if target=="price" else [y for x,y in broad if x[target]==f[target]]
    prior = (sum(same)+20*prior)/(len(same)+20)
    group = [y for x,y in broad if bucket(x,target)==bucket(f,target)]
    p = (sum(group)+10*prior)/(len(group)+10)
    if target != "price":
        speed=f.get(target+"_speed")
        atr=f.get(target+"_atr")
        if speed is not None and atr is not None:
            matched=[y for x,y in broad if bucket(x,target)==bucket(f,target)
                     and x.get(target+"_speed") is not None and x.get(target+"_atr") is not None
                     and (x[target+"_speed"]>0)==(speed>0)
                     and (x[target+"_atr"]<1)==(atr<1)]
            p=(sum(matched)+20*p)/(len(matched)+20)
    return baseline, p, len(group)

def scores(samples):
    paired = [x for x in samples if x[3] is not None][:500]
    if not paired:
        return {"n":0, "weight":0.5}
    n = len(paired)
    losses = {name: sum((x[i]-x[1])**2 for x in paired)/n
              for name,i in (("stat",2),("ai",3),("baseline",4),("hybrid",5))}
    # Do not change the initial weight based on tiny samples.
    w = 0.5 if n<30 else min(.8,max(.2,(losses["stat"]+.02)/(losses["stat"]+losses["ai"]+.04)))
    return dict(brier_losses=losses,n=n,weight=w)

def ask_gemini(f, stats):
    from google import genai
    from google.genai import types
    key = os.getenv("GEMINI_API_KEY","").strip()
    if not key:
        raise RuntimeError("missing Gemini key")
    model = os.getenv("BTC_ST_GEMINI_MODEL",os.getenv("BTC_SCALP_GEMINI_MODEL","gemini-2.5-flash")).strip()
    fields = [f"{h}_{k}" for h in HORIZONS for k in TARGETS]
    prompt = (
        "You are a probabilistic BTC spot trend research model, not an order executor. "
        "Forecast probabilities of BUY (st and ma) or price strictly above current close (price) "
        "at +15 min (1) and +60 min (4), using only supplied closed candles and matured aggregate scores. "
        "Return JSON object with exactly these six numeric probabilities from 0 to 1: "
        + ",".join(fields) + ". Do not claim certainty. Data: " + dump(f) +
        " Historical model summary: " + dump(stats))
    client = genai.Client(api_key=key,http_options=types.HttpOptions(timeout=20000))
    try:
        response = client.models.generate_content(model=model,contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1,response_mime_type="application/json",
                                               max_output_tokens=512))
        usage=getattr(response,"usage_metadata",None)
        if usage:
            log("GEMINI_USAGE",model,"input",getattr(usage,"prompt_token_count",None),
                "output",getattr(usage,"candidates_token_count",None),
                "total",getattr(usage,"total_token_count",None))
        obj = json.loads(response.text)
        if not isinstance(obj,dict) or set(obj)!=set(fields):
            raise ValueError("unexpected response keys")
        for k in fields:
            if isinstance(obj[k],bool) or not isinstance(obj[k],(int,float)) or not math.isfinite(obj[k]) or not 0<=obj[k]<=1:
                raise ValueError("invalid probability")
        return obj, model
    finally:
        # Older google-genai releases have no public close() method.
        # Cleanup must never override a successfully validated forecast.
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                log("GEMINI_CLOSE_WARNING", type(exc).__name__)

def predict(db, t, f):
    if db.execute("SELECT 1 FROM predictions WHERE t=?",(t,)).fetchone():
        return
    now = int(time.time()*1000)
    if now<t or now-t>180000:
        return
    summaries = {}
    for h in HORIZONS:
        for k in TARGETS:
            s = training(db,t,h,k)
            base,p,n = stat_model(f,k,s)
            summaries[f"{h}_{k}"] = dict(baseline=base,stat=p,group_n=n,**scores(s))
    ai, model = {}, None
    # Persist claim before request: no duplicate billing after process restart.
    with db:
        used = db.execute("SELECT count(*) FROM attempts WHERE t>=? AND t<?",
                          (t//86400000*86400000,(t//86400000+1)*86400000)).fetchone()[0]
        limit = max(0,min(96,int(os.getenv("BTC_ST_GEMINI_DAILY_LIMIT","96"))))
        claimed = used<limit and db.execute("INSERT OR IGNORE INTO attempts VALUES (?,?)",(t,now)).rowcount
    if claimed:
        try:
            ai,model = ask_gemini(f,summaries)
        except Exception as exc:
            log("GEMINI_FALLBACK",type(exc).__name__)
    if int(time.time()*1000)>=t+STEP:
        log('LATE_FORECAST_DISCARDED',t)
        return
    with db:
        for h in HORIZONS:
            for k in TARGETS:
                name = f"{h}_{k}"
                s = summaries[name]
                a = ai.get(name)
                w = s["weight"] if a is not None else 0.
                hybrid = (1-w)*s["stat"] + w*a if a is not None else s["stat"]
                db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
                           (t,h,k,s["baseline"],s["stat"],a,hybrid,w,model,VERSION))
        mark(db,t)
    log("FORECAST",t,"gemini",bool(ai),"p_buy_or_up",{
        k: round((1-v["weight"])*v["stat"]+v["weight"]*ai[k],3) if k in ai else round(v["stat"],3)
        for k,v in summaries.items()})

def storage():
    import boto3
    from botocore.config import Config
    from crash_report_storage import R2_ENV_NAMES,r2_configured
    if not r2_configured():
        raise RuntimeError("R2_NOT_CONFIGURED")
    account,bucket_name,access,secret = [os.environ[n].strip() for n in R2_ENV_NAMES]
    return boto3.client("s3",endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
       aws_access_key_id=access,aws_secret_access_key=secret,region_name="auto",
       config=Config(connect_timeout=5,read_timeout=20,retries={"max_attempts":2})),bucket_name

def restore(db, client, bucket_name):
    """Recover last 30 days when local disk is empty; fail closed on storage errors."""
    import pyarrow.parquet as pq
    from datetime import timedelta
    today = datetime.now(timezone.utc).date()
    for delta in range(29,-1,-1):
        d = (today-timedelta(days=delta)).isoformat()
        key = f"{PREFIX}/daily/{d[:4]}/{d[5:7]}/{d}.parquet"
        try:
            obj = client.get_object(Bucket=bucket_name,Key=key)
        except client.exceptions.ClientError as exc:
            if str(exc.response.get("Error",{}).get("Code")) in ("NoSuchKey","404","NotFound"):
                continue
            raise
        if obj.get("ContentLength",0)>8*1024*1024:
            raise ValueError("oversize archive")
        raw=obj["Body"].read(8*1024*1024+1)
        if len(raw)>8*1024*1024:
            raise ValueError("oversize archive")
        expected=obj.get("Metadata",{}).get("sha256")
        if not expected or hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError("archive checksum mismatch")
        rows=pq.read_table(BytesIO(raw)).to_pylist()
        with db:
            for r in rows:
                t=int(r["timestamp_ms"])
                f={k:r[k] for k in ("st","ma","price","st_distance","st_atr","st_speed","st_threshold","st_trend",
                                      "ma_distance","ma_atr","ma_speed","ma_threshold","ma_trend")}
                f["history"]=json.loads(r["history_json"])
                db.execute("INSERT OR IGNORE INTO obs VALUES (?,?)",(t,dump(f)))
                if r.get("research_json"):
                    db.execute("INSERT OR IGNORE INTO research VALUES (?,?)", (t,r["research_json"]))
                if r["target"] is not None:
                    db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (t,r["horizon_bars"],r["target"],r["baseline_probability"],r["stat_probability"],
                         r["gemini_probability"],r["hybrid_probability"],r["gemini_weight"],
                         r["gemini_model"],r["version"],r["actual"],r["evaluated_at_ms"]))
                    db.execute("INSERT OR IGNORE INTO attempts VALUES (?,?)",(t,t))
    log("RESTORE",db.execute("SELECT count(*) FROM obs").fetchone()[0])

def save_research(db, t):
    """Side channel only. Never change the Gemini prompt, predictions or orders."""
    try:
        import btc_flag_context as feed
        import btc_virtual_direction as virtual
        from btc_research_features import compute
        sample = feed._research_bars
        if sample and sample[0] == t:
            result = compute(t, sample[1], virtual.at(t))
            with db:
                db.execute("INSERT OR IGNORE INTO research VALUES (?,?)", (t,dump(result)))
            log("RESEARCH",t,result["version"],result.get("virtual_direction"),"fields",len(result))
    except Exception as exc:
        log("RESEARCH_SKIP",type(exc).__name__)


def archive(db, client, bucket_name):
    import pyarrow as pa
    import pyarrow.parquet as pq
    for (d,) in db.execute("SELECT d FROM dirty ORDER BY d LIMIT 2").fetchall():
        start=int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()*1000)
        items=db.execute("SELECT t,payload FROM obs WHERE t>=? AND t<? ORDER BY t",(start,start+86400000)).fetchall()
        if not items:
            continue
        research = dict(db.execute("SELECT t,payload FROM research WHERE t>=? AND t<?", (start,start+86400000)))
        rows=[]
        for t, raw in items:
            f=json.loads(raw)
            history=f.pop("history")
            extra = json.loads(research.get(t, "{}"))
            base=dict(timestamp_ms=t,**f,history_json=dump(history),research_json=research.get(t),
                      kalman_price=extra.get("kalman_price"),kalman_15m=extra.get("kalman_15m"),
                      kalman_60m=extra.get("kalman_60m"),virtual_direction=extra.get("virtual_direction"))
            ps=db.execute("SELECT h,target,baseline,stat,ai,hybrid,weight,model,version,actual,evaluated_at FROM predictions WHERE t=? ORDER BY h,target",(t,)).fetchall()
            if not ps:
                ps=[(None,)*11]
            for p in ps:
                rows.append(dict(base,**dict(zip(("horizon_bars","target","baseline_probability","stat_probability","gemini_probability","hybrid_probability","gemini_weight","gemini_model","version","actual","evaluated_at_ms"),p))))
        schema=pa.schema([
            ("timestamp_ms",pa.int64()),("st",pa.string()),("ma",pa.string()),("price",pa.float64()),
            ("st_distance",pa.float64()),("st_atr",pa.float64()),("st_speed",pa.float64()),("st_threshold",pa.float64()),("st_trend",pa.string()),
            ("ma_distance",pa.float64()),("ma_atr",pa.float64()),("ma_speed",pa.float64()),("ma_threshold",pa.float64()),("ma_trend",pa.string()),
            ("history_json",pa.string()),("horizon_bars",pa.int64()),("target",pa.string()),
            ("baseline_probability",pa.float64()),("stat_probability",pa.float64()),("gemini_probability",pa.float64()),
            ("hybrid_probability",pa.float64()),("gemini_weight",pa.float64()),("gemini_model",pa.string()),
            ("version",pa.string()),("actual",pa.int64()),("evaluated_at_ms",pa.int64()),
            ("research_json",pa.string()),("kalman_price",pa.float64()),("kalman_15m",pa.float64()),
            ("kalman_60m",pa.float64()),("virtual_direction",pa.string())])
        table=pa.Table.from_pylist(rows,schema=schema)
        buf=BytesIO()
        pq.write_table(table,buf,compression="zstd")
        data=buf.getvalue()
        sha=hashlib.sha256(data).hexdigest()
        key=f"{PREFIX}/daily/{d[:4]}/{d[5:7]}/{d}.parquet"
        client.put_object(Bucket=bucket_name,Key=key,Body=data,
                          ContentType="application/vnd.apache.parquet",Metadata={"sha256":sha})
        remote=client.head_object(Bucket=bucket_name,Key=key)
        if remote["ContentLength"]!=len(data) or remote.get("Metadata",{}).get("sha256")!=sha:
            raise ValueError("archive verification failed")
        with db:
            db.execute("DELETE FROM dirty WHERE d=?",(d,))
        log("ARCHIVED",key,len(rows),len(data),"research_bars",len(research))

# Sheets is a bounded, read-only research view; R2 retains the full archive.
REPORT_TITLE = "BTC AI Prediction"
REPORT_HEADER = ["UTC", "Horizon min", "Target", "Current ST", "Current ST-MA",
                 "BTC close", "ST distance", "ST-MA distance", "Stat p", "Gemini p",
                 "Hybrid p", "Gemini weight", "Actual", "Stat result", "Gemini result",
                 "Hybrid result", "Gemini model", "Evaluated UTC", "Stat accuracy 7d",
                 "Gemini accuracy 7d", "Hybrid accuracy 7d", "Stat N", "Gemini N", "Hybrid N"]

def stamp(t):
    return datetime.fromtimestamp(t/1000, timezone.utc).strftime("%Y-%m-%d %H:%M")

def outcome(p, actual):
    if p is None or actual is None or p == .5:
        return ""
    return "DOGRU" if int(p>.5)==actual else "YANLIS"

def report_data(db, t):
    records = db.execute("""SELECT p.t,p.h,p.target,o.payload,p.stat,p.ai,p.hybrid,
        p.weight,p.actual,p.model,p.evaluated_at FROM predictions p JOIN obs o ON p.t=o.t
        WHERE p.t>? AND p.t<=? ORDER BY p.t DESC,p.h,p.target""",
        (t-7*86400000,t)).fetchall()
    summary = {}
    for _,h,k,_,stat,ai,hybrid,_,actual,_,_ in records:
        cells = summary.setdefault((h,k), [[0,0],[0,0],[0,0]])
        # Compare all three on the same resolved Gemini-available sample.
        if actual is None or ai is None:
            continue
        for cell,p in zip(cells,(stat,ai,hybrid)):
            result=outcome(p,actual)
            if result:
                cell[0]+=int(result=="DOGRU")
                cell[1]+=1
    rows=[REPORT_HEADER]
    for ts,h,k,payload,stat,ai,hybrid,w,actual,model,evaluated in records:
        f=json.loads(payload)
        cells=summary[(h,k)]
        probs=[round(p,4) if p is not None else "" for p in (stat,ai,hybrid)]
        label="" if actual is None else (("UP" if actual else "DOWN") if k=="price" else ("BUY" if actual else "SELL"))
        rows.append([stamp(ts),h*15,k,f["st"],f["ma"],f["price"],f["st_distance"],f["ma_distance"],
                     *probs,round(w,4),label,*[outcome(p,actual) for p in (stat,ai,hybrid)],
                     model or "",stamp(evaluated) if evaluated is not None else "",
                     *[round(100*a/n,2) if n else "" for a,n in cells],*[n for _,n in cells]])
    return rows,summary

def publish_sheet(rows):
    from __main__ import _get_gspread_client, GOOGLE_SHEETS_ID
    from gspread.exceptions import WorksheetNotFound
    client=_get_gspread_client()
    if hasattr(client,"set_timeout"):
        client.set_timeout(15)
    book=client.open_by_key(GOOGLE_SHEETS_ID)
    try:
        tab=book.worksheet(REPORT_TITLE)
    except WorksheetNotFound:
        tab=book.add_worksheet(title=REPORT_TITLE,rows=max(1000,len(rows)),cols=len(REPORT_HEADER))
        tab.freeze(rows=1)
    header=tab.row_values(1)
    if header and header!=REPORT_HEADER:
        raise ValueError("unexpected prediction sheet header")
    if not header and tab.get("A2:A20"):
        raise ValueError("unexpected existing sheet data")
    if tab.row_count<len(rows):
        tab.resize(rows=len(rows)+100)
    if tab.col_count<len(REPORT_HEADER):
        tab.resize(cols=len(REPORT_HEADER))
    # Fixed schema A:X; remove stale rows after a bounded-window refresh.
    tab.update(range_name=f"A1:X{len(rows)}",values=rows,raw=True)
    if len(rows)<tab.row_count:
        tab.batch_clear([f"A{len(rows)+1}:X{tab.row_count}"])
    log("SHEETS_OK",len(rows)-1)

def send_report(db,key,message):
    # At most once per persistent local DB. Mark before send to avoid duplicates
    # when delivery is ambiguous; never retry a possibly delivered notification.
    token=os.getenv("BOT_TOKEN","").strip()
    chat=os.getenv("CHAT_ID","").strip()
    if not token or not chat:
        log("TELEGRAM_NOT_CONFIGURED")
        return
    with db:
        if not db.execute("INSERT OR IGNORE INTO meta VALUES (?)",(key,)).rowcount:
            return
    try:
        import requests
        response=requests.post("https://api.telegram.org/bot"+token+"/sendMessage",
                               data={"chat_id":chat,"text":message},timeout=12)
        response.raise_for_status()
        if not response.json().get("ok"):
            raise RuntimeError("telegram rejected")
        log("TELEGRAM_OK",key)
    except Exception as exc:
        log("TELEGRAM_ERROR",type(exc).__name__)

def publish_telegram(db,t,summary):
    # Only fresh predictions. A 70% opposite-direction probability is an alert,
    # not a trading instruction; notify only on entry into that state.
    if not 0<=int(time.time()*1000)-t<=180000:
        return
    rows=db.execute("""SELECT p.h,p.target,p.hybrid,o.payload FROM predictions p
       JOIN obs o ON o.t=p.t WHERE p.t=? AND p.target IN ('st','ma')""",(t,)).fetchall()
    prev=db.execute("SELECT max(t) FROM predictions WHERE t<?",(t,)).fetchone()[0]
    previous={}
    if prev==t-STEP:
        for h,k,p,raw in db.execute("""SELECT p.h,p.target,p.hybrid,o.payload FROM predictions p
                JOIN obs o ON p.t=o.t WHERE p.t=? AND p.target IN ('st','ma')""",(prev,)):
            previous[(h,k)]=(p,json.loads(raw)[k])
    alerts=[]
    for h,k,p,raw in rows:
        current=json.loads(raw)[k]
        direction="SELL" if current=="BUY" and p<=.30 else ("BUY" if current=="SELL" and p>=.70 else "")
        old=previous.get((h,k))
        old_direction=("SELL" if old[1]=="BUY" and old[0]<=.30 else ("BUY" if old[1]=="SELL" and old[0]>=.70 else "")) if old else ""
        if direction and direction!=old_direction:
            alerts.append(f"{h*15}dk {k.upper()}: {direction} olasiligi %{100*(p if direction=='BUY' else 1-p):.1f}")
    if alerts:
        send_report(db,f"tg-flip:{t}","BTC AI Prediction | SANAL\\n".replace("\\n","\n")+"\n".join(alerts))
    if rows and t%(4*3600000)==0:
        lines=["BTC AI Prediction | 4 saatlik rapor (son 7 gun, ortak ornek)"]
        for (h,k),cells in sorted(summary.items()):
            vals=["%s %s (n=%d)"%(name,("%%%0.1f"%(100*a/n)) if n else "-",n) for name,(a,n) in zip(("Stat","Gemini","Hibrit"),cells)]
            lines.append(f"{h*15}dk {k}: "+" | ".join(vals))
        send_report(db,f"tg-summary:{t}","\n".join(lines))

def run():
    import btc_flag_context
    root=Path(os.getenv("DATA_DIR") or "/data")
    root.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(str(root/"btc_st_ai_prediction.sqlite3"),timeout=15)
    init(db)
    client=bucket_name=None
    recovered=bool(db.execute("SELECT 1 FROM meta WHERE key=\'restored\'").fetchone())
    last=None
    sheet_last=None
    report_retry=0
    v2_last=None
    v2_retry=0
    v2_recovered=False
    log("START paper-only; no orders")
    try:
        while True:
            try:
                if not recovered:
                    client,bucket_name=storage()
                    restore(db,client,bucket_name)
                    with db:
                        db.execute("INSERT OR IGNORE INTO meta VALUES ('restored')")
                    recovered=True
                snap=btc_flag_context._snapshot
                if snap and snap[0]!=last:
                    t=snap[0]
                    f=features(snap)
                    with db:
                        db.execute("INSERT OR IGNORE INTO obs VALUES (?,?)",(t,dump(f)))
                        mark(db,t)
                        resolve(db,t,f)
                    save_research(db,t)
                    predict(db,t,f)
                    last=t
                # Optional isolated shadow model. Never feed this output into any order policy.
                if os.getenv("BTC_ST_AI_V2_ENABLED","0")=="1" and last is not None and time.monotonic()>=v2_retry:
                    try:
                        import btc_ai_prediction_v2 as v2
                        if not v2_recovered:
                            v2.init(db)
                            if client is None:
                                client,bucket_name=storage()
                            if not db.execute("SELECT 1 FROM meta WHERE key='v2_restored'").fetchone():
                                v2.restore(db,client,bucket_name)
                                with db:
                                    db.execute("INSERT OR IGNORE INTO meta VALUES ('v2_restored')")
                            v2_recovered=True
                        if last!=v2_last:
                            v2.step(db,last)
                            v2_last=last
                            log("V2_SHADOW",last,v2.report(db,last))
                            if last%(4*3600000)==0 and os.getenv("BTC_ST_AI_TELEGRAM_ENABLED","1")=="1" and 0<=int(time.time()*1000)-last<=180000:
                                send_report(db,f"tg-v2-summary:{last}",v2.report_text(db,last))
                        if db.execute("SELECT 1 FROM v2_dirty LIMIT 1").fetchone():
                            if client is None:
                                client,bucket_name=storage()
                            v2.archive(db,client,bucket_name)
                    except Exception as exc:
                        v2_retry=time.monotonic()+60
                        log("V2_RETRY",type(exc).__name__)
                if db.execute("SELECT 1 FROM dirty LIMIT 1").fetchone():
                    if client is None:
                        client,bucket_name=storage()
                    archive(db,client,bucket_name)
                if last is not None and last!=sheet_last and time.monotonic()>=report_retry:
                    report_retry=time.monotonic()+60
                    try:
                        rows,summary=report_data(db,last)
                        if os.getenv("BTC_ST_AI_TELEGRAM_ENABLED","1")=="1":
                            publish_telegram(db,last,summary)
                        if os.getenv("BTC_ST_AI_SHEETS_ENABLED","1")=="1":
                            publish_sheet(rows)
                        sheet_last=last
                    except Exception as exc:
                        log("REPORT_RETRY",type(exc).__name__)
            except Exception as exc:
                log("RETRY",type(exc).__name__)
                time.sleep(60)
            time.sleep(10)
    finally:
        db.close()

def start():
    global _started
    if os.getenv("BTC_ST_AI_PREDICTION_ENABLED","0")!="1":
        return False
    with _lock:
        if _started:
            return True
        threading.Thread(target=run,daemon=True,name="btc-st-ai-prediction").start()
        _started=True
    return True

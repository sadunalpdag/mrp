"""BTC closed-candle shadow research. No exchange calls, orders or live policy imports."""
import hashlib
import json
import math
import time
from datetime import datetime, timezone, timedelta
from io import BytesIO

STEP = 900_000
DAY = 96 * STEP
HORIZONS = (1, 4)
TARGETS = ("st", "ma")
PREFIX = "btc-ai-trend-prediction/v2"
VERSION = "btc-shadow-v2.0"
QUIET = .005
PRICE_MARGIN = .05
TRAIN_DAYS = 14
MIN_EVENTS = 8
MIN_ALERTS = 8


def day(t):
    return datetime.fromtimestamp(t / 1000, timezone.utc).date().isoformat()


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def finite(x):
    return isinstance(x, (float, int)) and math.isfinite(x)


def probability(x):
    return finite(x) and 0 <= x <= 1


def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS v2_forecasts(
      t INTEGER NOT NULL, h INTEGER NOT NULL, payload TEXT NOT NULL,
      result TEXT, PRIMARY KEY(t,h));
    CREATE TABLE IF NOT EXISTS v2_dirty(d TEXT PRIMARY KEY);
    """)


def mark(db, t):
    db.execute("INSERT OR IGNORE INTO v2_dirty VALUES (?)", (day(t),))


def data(db, t):
    # All query ranges end at the current finalized candle. No future fields.
    start = t - TRAIN_DAYS * DAY
    obs = {ts: json.loads(raw) for ts, raw in db.execute(
        "SELECT t,payload FROM obs WHERE t BETWEEN ? AND ?", (start, t))}
    ps = {}
    for ts, h, k, p in db.execute(
        "SELECT t,h,target,hybrid FROM predictions WHERE t BETWEEN ? AND ?", (start, t)):
        ps.setdefault((ts, h), {})[k] = p
    research = {ts: json.loads(raw) for ts, raw in db.execute(
        "SELECT t,payload FROM research WHERE t BETWEEN ? AND ?", (start, t))}
    return obs, ps, research


def actual_path(obs, t, h):
    """Any intermediate closed ST/MA flip counts, even if it flips back."""
    rows = [obs.get(t + i * STEP) for i in range(h + 1)]
    if any(r is None for r in rows):
        return None
    if any(not finite(r.get("price")) or r["price"] <= 0 or
           any(r.get(k) not in ("BUY", "SELL") for k in TARGETS) for r in rows):
        return None
    start = rows[0]
    ret = rows[-1]["price"] / start["price"] - 1
    excursion = max(abs(r["price"] / start["price"] - 1) for r in rows[1:])
    y = dict(return_pct=100 * ret, max_abs_close_move_pct=100 * excursion,
             price_actual=int(ret > 0) if ret != 0 else None,
             quiet=excursion < QUIET, evaluated_at_ms=t+h*STEP)
    for k in TARGETS:
        steps = [i for i in range(1, h + 1) if rows[i][k] != start[k]]
        y[k+"_flip"] = bool(steps)
        y[k+"_first_flip_min"] = 15*steps[0] if steps else None
        y[k+"_endpoint_continues"] = rows[-1][k] == start[k]
    return y


def scores(f, p, k):
    q = p.get(k)
    return {"opposite_endpoint": (1-q if f[k]=="BUY" else q) if probability(q) else None,
            "near_atr": -abs(f[k+"_atr"]) if finite(f.get(k+"_atr")) else None}


def price_models(f, p, r, h):
    # Use only same-candle model outputs, no additional API requests.
    values = {"v1_hybrid": p.get("price"), "bayes15": r.get("bayes_up_15m"),
              "monte_carlo": r.get("mc_up_15m" if h==1 else "mc_up_60m")}
    return {k:v for k,v in values.items() if probability(v)}


def select_rule(samples):
    """Select an F1 threshold on matured history only; score is not calibrated probability."""
    best = None
    for name in ("opposite_endpoint", "near_atr"):
        pairs = sorted([(x[name], bool(y)) for x,y in samples if finite(x.get(name))],
                       key=lambda pair: pair[0], reverse=True)
        positives = sum(y for _,y in pairs)
        if positives < MIN_EVENTS or len(pairs) < 96:
            continue
        tp = 0
        for i,(q,y) in enumerate(pairs,1):
            tp += y
            if i < len(pairs) and pairs[i][0] == q:
                continue
            if i < MIN_ALERTS:
                continue
            f1 = 2*tp/(i+positives)
            candidate = (f1,tp/i,-i,name,q,positives,len(pairs))
            if best is None or candidate[:3] > best[:3]:
                best = candidate
    if best is None or best[0] <= 0:
        return None
    f1,precision,neg_alerts,name,q,n_events,n = best
    return dict(feature=name, threshold=q, train_f1=f1,
                train_precision=precision, train_events=n_events,
                train_n=n, train_alerts=-neg_alerts)


def model_weights(samples, available):
    # Common matured sample for available models, shrink losses toward 0.25.
    paired = [(x,y) for x,y in samples if y is not None and all(k in x for k in available)]
    if not available:
        return {}, 0
    if len(paired) < 30:
        return {k:1/len(available) for k in available},len(paired)
    skill = {k: 1 / max(.05,(sum((x[k]-y)**2 for x,y in paired)+30*.25)/(len(paired)+30))
             for k in available}
    return {k:v/sum(skill.values()) for k,v in skill.items()},len(paired)


def forecast(t, h, obs, ps, research):
    if t not in obs or (t,h) not in ps:
        return None
    f,p,r = obs[t],ps[t,h],research.get(t,{})
    if any(k not in p for k in (*TARGETS,"price")):
        return None
    history = []
    for ts in sorted(obs):
        if ts >= t or ts+h*STEP > t or (ts,h) not in ps:
            continue
        y = actual_path(obs,ts,h)
        if y is not None:
            history.append((obs[ts],ps[ts,h],research.get(ts,{}),y))
    out = dict(version=VERSION, timestamp_ms=t, horizon_min=h*15,
               training_end_ms=t, st=f["st"], ma=f["ma"], price=f["price"],
               quiet_limit_pct=100*QUIET, price_margin=PRICE_MARGIN)
    for k in TARGETS:
        curr = scores(f,p,k)
        rule = select_rule([(scores(a,b,k),y[k+"_flip"]) for a,b,_,y in history])
        score = curr.get(rule["feature"]) if rule else None
        warning = score >= rule["threshold"] if rule and finite(score) else None
        out.update({k+"_rule":rule,k+"_scores":curr,k+"_warning":warning,
                    k+"_continuation_prediction":not warning if warning is not None else None})
    candidates = price_models(f,p,r,h)
    weights,n = model_weights([(price_models(a,b,c,h),y["price_actual"]) for a,b,c,y in history], candidates)
    prob = sum(candidates[k]*w for k,w in weights.items()) if weights else None
    out.update(price_probability=prob, price_models=candidates, price_weights=weights, price_train_n=n,
               price_prediction=("Yukarı" if prob>.5 else "Aşağı" if prob<.5 else None) if prob is not None else None)
    risk = any(out[k+"_warning"] is not False for k in TARGETS)
    out["decision"] = ("Bekle" if risk or prob is None or abs(prob-.5)<PRICE_MARGIN
                       else ("Yukarı" if prob>.5 else "Aşağı"))
    out["wait_reason"] = ("reversal_or_untrained" if risk else "low_price_confidence"
                          if out["decision"]=="Bekle" else None)
    return out


def step(db, t, now=None):
    """Persist immutable predictions; resolve only after all required closes exist."""
    live_clock = now is None
    now = int(time.time()*1000) if live_clock else now
    obs,ps,research = data(db,t)
    with db:
        for ts,h in db.execute("SELECT t,h FROM v2_forecasts WHERE result IS NULL AND t+h*?<=?",
                               (STEP,t)).fetchall():
            y = actual_path(obs,ts,h)
            # Missing snapshots remain unresolved (never counted as negative outcomes).
            if y is not None:
                db.execute("UPDATE v2_forecasts SET result=? WHERE t=? AND h=? AND result IS NULL",
                           (dump(y),ts,h))
                mark(db,ts)
        if not 0<=now-t<=180_000:
            return
        for h in HORIZONS:
            if db.execute("SELECT 1 FROM v2_forecasts WHERE t=? AND h=?", (t,h)).fetchone():
                continue
            p = forecast(t,h,obs,ps,research)
            if p is not None:
                issued = int(time.time()*1000) if live_clock else now
                if not 0<=issued-t<=180_000:
                    continue
                p["issued_at_ms"]=issued
                db.execute("INSERT OR IGNORE INTO v2_forecasts VALUES (?,?,?,NULL)",(t,h,dump(p)))
                mark(db,t)


def report(db,t,days=7):
    rows = db.execute("SELECT h,payload,result FROM v2_forecasts WHERE t>? AND t<=?",
                      (t-days*DAY,t)).fetchall()
    groups={}
    for h in HORIZONS:
        g = [(json.loads(p),json.loads(r)) for k,p,r in rows if k==h and r is not None]
        s = {"resolved":len(g),"pending":sum(k==h and r is None for k,p,r in rows)}
        for k in TARGETS:
            valid = [(p,y) for p,y in g if p[k+"_warning"] is not None]
            s[k] = dict(n=len(valid),actual_flips=sum(y[k+"_flip"] for p,y in g),
                        scored_flips=sum(y[k+"_flip"] for p,y in valid),
                        alerts=sum(p[k+"_warning"] for p,y in valid),
                        hits=sum(p[k+"_warning"] and y[k+"_flip"] for p,y in valid),
                        continuation_correct=sum(not p[k+"_warning"] and not y[k+"_flip"] for p,y in valid),
                        continuation_predicted=sum(not p[k+"_warning"] for p,y in valid))
        priced = [(p,y) for p,y in g if p["price_prediction"] is not None and y["price_actual"] is not None]
        waits = [(p,y) for p,y in g if p["decision"]=="Bekle"]
        s.update(price_n=len(priced),price_correct=sum((p["price_prediction"]=="Yukarı")==bool(y["price_actual"]) for p,y in priced),
                 wait_n=len(waits),wait_quiet=sum(y["quiet"] for p,y in waits),
                 wait_missed_move=sum(not y["quiet"] for p,y in waits))
        groups[h*15]=s
    return groups


def report_text(db,t):
    def rate(a,b):
        return f"%{100*a/b:.1f}" if b else "-"
    lines=["BTC AI Prediction V2 | SANAL | 7 gün"]
    for h,s in report(db,t).items():
        lines.append(f"{h}dk | sonuç {s['resolved']} | bekleyen/eksik {s['pending']}")
        for k in TARGETS:
            x=s[k]
            lines.append(f"{k.upper()} devam {x['continuation_correct']}/{x['continuation_predicted']} | dönüş {x['hits']}/{x['actual_flips']} ({rate(x['hits'],x['actual_flips'])}) | uyarı isabeti {x['hits']}/{x['alerts']} ({rate(x['hits'],x['alerts'])})")
        lines.append(f"Fiyat {s['price_correct']}/{s['price_n']} ({rate(s['price_correct'],s['price_n'])}) | BEKLE sakin {s['wait_quiet']}/{s['wait_n']} | hareket kaçan {s['wait_missed_move']}")
    return "\n".join(lines)


def archive(db,client,bucket):
    import pyarrow as pa
    import pyarrow.parquet as pq
    for (d,) in db.execute("SELECT d FROM v2_dirty ORDER BY d LIMIT 2").fetchall():
        start=int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()*1000)
        rows=[]
        for t,h,p,r in db.execute("SELECT t,h,payload,result FROM v2_forecasts WHERE t>=? AND t<? ORDER BY t,h",(start,start+DAY)):
            f=json.loads(p); y=json.loads(r) if r else {}
            rows.append(dict(timestamp_ms=t,horizon_min=h*15,version=f["version"],
                             st_warning=f["st_warning"],ma_warning=f["ma_warning"],
                             price_probability=f["price_probability"],decision=f["decision"],
                             st_flip=y.get("st_flip"),ma_flip=y.get("ma_flip"),quiet=y.get("quiet"),
                             price_actual=y.get("price_actual"),forecast_json=p,result_json=r))
        if not rows:
            continue
        schema=pa.schema([("timestamp_ms",pa.int64()),("horizon_min",pa.int64()),("version",pa.string()),
                          ("st_warning",pa.bool_()),("ma_warning",pa.bool_()),("price_probability",pa.float64()),
                          ("decision",pa.string()),("st_flip",pa.bool_()),("ma_flip",pa.bool_()),("quiet",pa.bool_()),
                          ("price_actual",pa.int64()),("forecast_json",pa.string()),("result_json",pa.string())])
        buf=BytesIO(); pq.write_table(pa.Table.from_pylist(rows,schema=schema),buf,compression="zstd")
        raw=buf.getvalue(); sha=hashlib.sha256(raw).hexdigest()
        key=f"{PREFIX}/daily/{d[:4]}/{d[5:7]}/{d}.parquet"
        client.put_object(Bucket=bucket,Key=key,Body=raw,ContentType="application/vnd.apache.parquet",Metadata={"sha256":sha})
        remote=client.head_object(Bucket=bucket,Key=key)
        if remote["ContentLength"]!=len(raw) or remote.get("Metadata",{}).get("sha256")!=sha:
            raise ValueError("V2 archive verification failed")
        with db:
            db.execute("DELETE FROM v2_dirty WHERE d=?",(d,))


def restore(db,client,bucket):
    import pyarrow.parquet as pq
    today=datetime.now(timezone.utc).date()
    for delta in range(29,-1,-1):
        d=(today-timedelta(days=delta)).isoformat()
        key=f"{PREFIX}/daily/{d[:4]}/{d[5:7]}/{d}.parquet"
        try:
            obj=client.get_object(Bucket=bucket,Key=key)
        except client.exceptions.ClientError as exc:
            if str(exc.response.get("Error",{}).get("Code")) in ("NoSuchKey","404","NotFound"):
                continue
            raise
        raw=obj["Body"].read(8*1024*1024+1)
        if len(raw)>8*1024*1024 or hashlib.sha256(raw).hexdigest()!=obj.get("Metadata",{}).get("sha256"):
            raise ValueError("V2 archive checksum/size")
        with db:
            for r in pq.read_table(BytesIO(raw)).to_pylist():
                db.execute("INSERT OR IGNORE INTO v2_forecasts VALUES (?,?,?,?)",
                           (r["timestamp_ms"],r["horizon_min"]//15,r["forecast_json"],r["result_json"]))

"""Read-only public BTC AI Prediction summary from the existing research sheet.

No Gemini calls, no trading APIs, no strategy gates. Compare exactly the same
matured, non-tie samples for all three models; separate ST persistence from
actual changes. Timestamps in the source are UTC.
"""
from datetime import datetime, timezone
import json
import math
import os
import re
from urllib.parse import urlencode
from urllib.request import urlopen

HEADER = ["UTC","Horizon min","Target","Current ST","Current ST-MA","BTC close",
          "ST distance","ST-MA distance","Stat p","Gemini p","Hybrid p","Gemini weight",
          "Actual","Stat result","Gemini result","Hybrid result","Gemini model","Evaluated UTC"]
MODELS = ("stat","gemini","hybrid")
TARGETS = ("price","st","ma")
HORIZONS = (15,60)


def stamp(value):
    if not isinstance(value,str): return None
    try:
        if value.startswith("Date(") and value.endswith(")"):
            parts=[int(v.strip()) for v in value[5:-1].split(",")]
            if len(parts)<3 or len(parts)>6: return None
            parts[1]+=1  # gviz JavaScript-style month index
            return int(datetime(*parts,tzinfo=timezone.utc).timestamp())
        if not re.fullmatch(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d)?",value): return None
        return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp())
    except (ValueError,OverflowError): return None


def numeric(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def prob(value):
    return float(value) if numeric(value) and 0<=value<=1 else None


def parse_rows(raw):
    if not raw or raw[0]!=HEADER: raise ValueError("prediction sheet header")
    seen={}
    for row in raw[1:]:
        if not row or not row[0]: continue
        r=(list(row)+[None]*18)[:18]
        t=stamp(r[0]); h=r[1]; target=r[2]
        if t is None or h not in HORIZONS or target not in TARGETS: continue
        if r[3] not in ("BUY","SELL") or r[4] not in ("BUY","SELL") or not numeric(r[5]) or r[5]<=0: continue
        label=r[12] if r[12] in (("UP","DOWN") if target=="price" else ("BUY","SELL")) else None
        resolved=stamp(r[17])
        if label is not None and (resolved is None or resolved<t+int(h)*60): label=None
        model=r[16] if isinstance(r[16],str) and re.fullmatch(r"[A-Za-z0-9._-]{1,80}",r[16]) else None
        p=dict(zip(MODELS,[prob(v) for v in r[8:11]]))
        entry=dict(t=t,h=int(h),target=target,st=r[3],ma=r[4],close=float(r[5]),
                   p=p,actual=label,evaluated=resolved if label else None,model=model)
        key=(t,int(h),target)
        if key in seen and seen[key]!=entry: raise ValueError("conflicting duplicate prediction")
        seen[key]=entry
    if not seen: raise ValueError("no prediction rows")
    return sorted(seen.values(),key=lambda r:(r["t"],r["h"],r["target"]),reverse=True)


def positive(r):
    return r["actual"] in ("BUY","UP")


def matched(r):
    return r["actual"] is not None and all(v is not None and v!=.5 for v in r["p"].values())


def metric(rows,target):
    available=[r for r in rows if r["actual"] is not None]
    common=[r for r in available if matched(r)]
    correct={m:sum((r["p"][m]>.5)==positive(r) for r in common) for m in MODELS}
    out=dict(n=len(common),resolved=len(available),correct=correct,
             coverage={m:sum(r["p"][m] is not None and r["p"][m]!=.5 for r in available) for m in MODELS},
             same=sum(r["p"]["gemini"]==r["p"]["stat"] for r in common),baseline=None,
             flips=None,flip_hits=None,flip_pred=None,flip_false=None)
    if target!="price":
        current=lambda r:r[target]=="BUY"
        flips=[r for r in common if current(r)!=positive(r)]
        out.update(baseline=sum(current(r)==positive(r) for r in common),flips=len(flips),
                   flip_hits={m:sum((r["p"][m]>.5)==positive(r) for r in flips) for m in MODELS},
                   flip_pred={m:sum((r["p"][m]>.5)!=current(r) for r in common) for m in MODELS},
                   flip_false={m:sum((r["p"][m]>.5)!=current(r) and current(r)==positive(r) for r in common) for m in MODELS})
    return out


def summarize(rows):
    newest=rows[0]["t"]
    predictions={}
    for h in HORIZONS:
        candidates=[r for r in rows if r["h"]==h and r["target"]=="price"]
        if not candidates: raise ValueError("missing price horizon")
        p=candidates[0]
        same_time=[r for r in rows if r["h"]==h and r["t"]==p["t"]]
        predictions[str(h)]=dict(price=p,indicators={r["target"]:r for r in same_time if r["target"]!="price"})
    stats={}
    for days in (1,7):
        recent=[r for r in rows if newest-days*86400<=r["t"]<=newest]
        stats[str(days)]={str(h):{target:metric([r for r in recent if r["h"]==h and r["target"]==target],target)
                                      for target in TARGETS} for h in HORIZONS}
    recent={str(h):[r for r in rows if r["h"]==h and r["target"]=="price" and r["actual"] is not None][:16] for h in HORIZONS}
    return dict(updated=newest,latest=predictions,stats=stats,recent=recent)


def decode_gviz(raw):
    prefix="google.visualization.Query.setResponse("
    start=raw.index(prefix)+len(prefix)
    obj=json.loads(raw[start:raw.rindex(")")])
    if obj.get("status")!="ok": raise ValueError("sheet unavailable")
    tab=obj["table"]
    return [[c.get("label") for c in tab["cols"]]]+[[c.get("v") if c else None for c in r["c"]] for r in tab["rows"]]


def read():
    args=urlencode(dict(tqx="out:json",sheet="BTC AI Prediction",range="A1:R4100",headers="1"))
    url="https://docs.google.com/spreadsheets/d/"+os.environ["SOURCE_ID"]+"/gviz/tq?"+args
    with urlopen(url,timeout=18) as r:
        body=r.read(6000001)
    if len(body)>6000000: raise ValueError("prediction sheet too large")
    return summarize(parse_rows(decode_gviz(body.decode("utf-8-sig"))))

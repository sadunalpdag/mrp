"""Daily private R2 archives, independent of Crash and all real execution."""
import gzip
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

PARIS = ZoneInfo("Europe/Paris")
REVIEW_PROMPT = """Review this PAPER-ONLY trading day using the provided observed outcomes.
Return JSON only: {"summary":"Turkish summary","winning_patterns":[],"losing_patterns":[],
"data_limitations":[],"suggested_experiments":[]}. Distinguish hypotheses from evidence,
note sample size, news/Bull Trap evidence in the decision reasons, and simulated fees/slippage.
Do not infer causal impact from correlation, and never claim retraining, guarantee returns,
or suggest executing live trades. Explain reasons behind wins/losses using the supplied evidence."""

def day_of(at):
    return datetime.fromtimestamp(at,PARIS).date().isoformat()

def key_for(day):
    return f"llm-auto-paper/daily/{day[:4]}/{day[5:7]}/llm_auto_paper_{day}.json.gz"

def upload(key, body):
    from crash_report_storage import R2_ENV_NAMES, r2_configured
    if not r2_configured():
        raise RuntimeError("R2_NOT_CONFIGURED")
    import boto3
    from botocore.config import Config
    account,bucket,access,secret = [os.environ[n].strip() for n in R2_ENV_NAMES]
    client = boto3.client("s3",endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
                          aws_access_key_id=access,aws_secret_access_key=secret,
                          region_name="auto",config=Config(connect_timeout=5,read_timeout=30,
                                                           retries={"max_attempts":2}))
    client.put_object(Bucket=bucket,Key=key,Body=body,ContentType="application/gzip")
    if client.head_object(Bucket=bucket,Key=key)["ContentLength"] != len(body):
        raise RuntimeError("R2_SIZE_MISMATCH")

class DailyArchive:
    def __init__(self,directory,log,review,put=upload,clock=time.time):
        self.path=str(directory/"archive.sqlite")
        self.log,self.review,self.put,self.clock=log,review,put,clock
        self.lock=threading.Lock()
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS events(
                id TEXT PRIMARY KEY, day TEXT NOT NULL, at REAL NOT NULL, payload TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS events_day ON events(day,at)")
            db.execute("""CREATE TABLE IF NOT EXISTS archives(
                day TEXT PRIMARY KEY, reviewed_count INTEGER DEFAULT 0, review TEXT,
                uploaded_count INTEGER DEFAULT 0, attempted_at REAL DEFAULT 0)""")
    def db(self):
        return sqlite3.connect(self.path,timeout=5)
    def record(self,events):
        with self.lock, self.db() as db:
            db.executemany("INSERT OR IGNORE INTO events VALUES (?,?,?,?)",
                [(e["id"],day_of(e["at"]),e["at"],json.dumps(e,ensure_ascii=False,allow_nan=False,separators=(",",":"))) for e in events])
    def sync(self,now):
        local=datetime.fromtimestamp(now,PARIS)
        if local.hour==0 and local.minute<5:
            return False
        today=local.date().isoformat()
        with self.db() as db:
            row=db.execute("""SELECT e.day,COUNT(*) FROM events e LEFT JOIN archives a ON e.day=a.day
                WHERE e.day<? GROUP BY e.day HAVING COUNT(*)>COALESCE(MAX(a.uploaded_count),0)
                AND COALESCE(MAX(a.attempted_at),0)<=? ORDER BY e.day LIMIT 1""",(today,now-300)).fetchone()
            if not row:
                return False
            day,count=row
            db.execute("INSERT INTO archives(day,attempted_at) VALUES (?,?) ON CONFLICT(day) DO UPDATE SET attempted_at=excluded.attempted_at",(day,now))
            events=[json.loads(r[0]) for r in db.execute("SELECT payload FROM events WHERE day=? ORDER BY at,id",(day,))]
            count=len(events)
            reviewed=db.execute("SELECT reviewed_count,review FROM archives WHERE day=?",(day,)).fetchone()
        opens=[e["trade"] for e in events if e["kind"]=="OPEN"]
        closes=[e["trade"] for e in events if e["kind"]=="CLOSE"]
        decisions=[e for e in events if e["kind"]=="DECISION"]
        dispatches=[e for e in events if e["kind"]=="DISPATCH"]
        external=[(e.get("input") or {}).get("external_context",{}) for e in dispatches]
        summary={"grounded_news_cycles":sum(x.get("news",{}).get("status")=="OK" for x in external),
                 "cycles_with_confirmed_bull_traps":sum(any(r.get("signal")=="BULL_TRAP"
                     for r in x.get("coinbeacon",{}).get("matching_signals",[])) for x in external),
                 "opens":len(opens),"closes":len(closes),"wins":sum(t["pnl"]>0 for t in closes),
                 "realized_pnl_usdt":sum(t["pnl"] for t in closes),"cycles":len(decisions),
                 "gemini_successes":sum(e.get("status")=="OK" for e in decisions)}
        if reviewed[0]==count and reviewed[1]:
            review=json.loads(reviewed[1])
        else:
            try:
                review=self.review({"day":day,"summary":summary,"opens":opens[-100:],
                    "closes":closes[-100:],"decisions":[{"at":e["at"],"status":e.get("status"),
                        "assessment":(e.get("answer") or {}).get("assessment"),
                        "actions":[a for a in (e.get("answer") or {}).get("actions",[])
                                   if isinstance(a,dict) and a.get("action")!="WAIT"][:10]} for e in decisions[-96:]]})
                if not isinstance(review,dict):
                    raise ValueError("INVALID_REVIEW")
                json.dumps(review,allow_nan=False)
            except Exception as exc:
                review={"status":"ERROR","error":type(exc).__name__}
            with self.db() as db:
                db.execute("UPDATE archives SET reviewed_count=?,review=? WHERE day=?",
                           (count,json.dumps(review,ensure_ascii=False,allow_nan=False),day))
        payload={"schema":"llm_auto_paper_daily_v1","mode":"PAPER_ONLY","day":day,"timezone":"Europe/Paris",
            "summary":summary,"gemini_daily_review":review,"events":events,
            "notes":["Trade fills are observed ticker approximations with modeled fee/slippage.",
                     "AI reasoning is a hypothesis, not model retraining. Missing data remains missing.",
                     "Trades are archived on their entry and exit days; exit records include entry details."]}
        body=gzip.compress(json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode(),mtime=0)
        self.put(key_for(day),body)
        with self.db() as db:
            db.execute("UPDATE archives SET uploaded_count=? WHERE day=?",(count,day))
            # Remove only this module's events for fully uploaded days older than 7 calendar days.
            cutoff=(local.date()-timedelta(days=7)).isoformat()
            db.execute("""DELETE FROM events WHERE day<? AND day IN
                (SELECT a.day FROM archives a JOIN events e ON a.day=e.day
                GROUP BY a.day HAVING a.uploaded_count=COUNT(*))""",(cutoff,))
        self.log(f"[LLM AUTO PAPER R2] uploaded day={day} events={count} bytes={len(body)} review={review.get('status','OK')}")
        return True
    def start(self):
        def loop():
            while True:
                try:
                    self.sync(self.clock())
                except Exception as exc:
                    self.log("[LLM AUTO PAPER R2 ERROR] "+type(exc).__name__)
                time.sleep(60)
        threading.Thread(target=loop,name="llm-auto-paper-archive",daemon=True).start()

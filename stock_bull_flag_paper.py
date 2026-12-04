"""Isolated daily stock Bull Flag paper research. No trading endpoints."""
import json
import logging
import math
import os
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

LOG = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
TITLE = "STOCK_BULL_FLAG_DAILY"
FIELDS = ["ticker", "asset_class", "pattern_bull_flag_state",
          "pattern_bull_flag_breakout", "support_level_price", "resistance_level_price",
          "support_type", "resistance_type"]
_STARTED = False

def key():
    return next((os.environ[k].strip() for k in ("TICKERDB_API_KEY", "Tickerdb", "TickerDB", "TICKERDB", "tickerdb")
                 if os.getenv(k, "").strip()), "")

def levels(support, resistance):
    s, r = float(support), float(resistance)
    if not (math.isfinite(s) and math.isfinite(r) and 0 < s < r):
        raise ValueError("invalid levels")
    return [s + (r-s)*i/8 for i in range(1, 5)]

def simulate(entry, bars):
    """Bars (ISO time, open, high, low, close); ambiguous same-bar TP is not a win."""
    fill = target = None
    entered = ""
    ambiguous = False
    for stamp, o, h, l, c in bars:
        if fill is None:
            if l > entry:
                continue
            fill = min(entry, o)  # opening gap gives price improvement
            target = fill * 1.01
            entered = stamp
            if h >= target:
                if o <= entry or c >= target:
                    return ("TP", fill, target, entered, stamp, 1.0)
                ambiguous = True
            continue
        if h >= target:
            return ("TP", fill, target, entered, stamp, 1.0)
    if fill is None:
        return ("NO_ENTRY", None, None, "", "", None)
    return ("AMBIGUOUS" if ambiguous else "OPEN_EOD", fill, target, entered, "",
            (bars[-1][4]/fill-1)*100)

def get_json(url, headers, params=None):
    import requests
    response = requests.get(url, headers=headers, params=params, timeout=15)
    endpoint = url.rsplit("/", 1)[-1]
    if not response.ok:
        # Never log headers, API keys, account email or arbitrary response bodies.
        try:
            error = response.json().get("error", {})
            kind = str(error.get("type", "unknown"))
            if not kind.replace("_", "").isalnum() or len(kind) > 80:
                kind = "unknown"
            message = str(error.get("message", "")).replace(key() or "\0", "[REDACTED]")
            message = " ".join(message.split())[:240]
        except (ValueError, AttributeError, TypeError):
            kind, message = "non_json", ""
        LOG.warning("[STOCK BULL FLAG TICKERDB] endpoint=%s HTTP=%s error_type=%s message=%s",
                    endpoint, response.status_code, kind, message)
    response.raise_for_status()
    print("[STOCK BULL FLAG TICKERDB] endpoint=%s HTTP=%s" %
          (endpoint, response.status_code), flush=True)
    return response.json()

def binance_symbols():
    token = os.getenv("BINANCE_STOCKS_API_KEY") or os.getenv("BINANCE_API_KEY")
    if not token:
        raise RuntimeError("Binance stocks market-data key absent")
    from crash_paper_rest_priority import paper_rest_available
    from crash_rest_budget import BUDGET
    if not paper_rest_available():
        LOG.info("[STOCK BULL FLAG BINANCE] deferred: Crash priority or REST budget")
        raise RuntimeError("Crash priority")
    import requests
    path = "/sapi/v1/equity/market/exchangeInfo"
    BUDGET.reserve("paper", 1, endpoint="GET:"+path)
    response = requests.get("https://api.binance.com"+path,
                            headers={"X-MBX-APIKEY": token}, timeout=15)
    BUDGET.observe(response.headers, response.status_code, response.headers.get("Retry-After", 0))
    if not response.ok:
        # Keep credentials and arbitrary response contents out of logs.
        try:
            code = response.json().get("code", "unknown")
            if not isinstance(code, int):
                code = "unknown"
        except (ValueError, AttributeError, TypeError):
            code = "non_json"
        LOG.warning("[STOCK BULL FLAG BINANCE] HTTP=%s code=%s", response.status_code, code)
    response.raise_for_status()
    data = response.json()
    symbols = {r["symbol"] for r in data["symbols"] if r.get("tradability") in ("BUY", "BUY_SELL")}
    print("[STOCK BULL FLAG BINANCE] HTTP=%s eligible_symbols=%d" % (response.status_code,len(symbols)),flush=True)
    return symbols

def scan_rows(day):
    result = []
    offset = 0
    headers = {"Authorization": "Bearer "+key()}
    account = get_json("https://api.tickerdb.com/v1/account", headers)
    print("[STOCK BULL FLAG TICKERDB] account verified plan=%s credits_remaining=%s" %
          (account.get("plan"), account.get("usage", {}).get("monthly_requests_remaining")), flush=True)
    while offset <= 10000:
        data = get_json("https://api.tickerdb.com/v1/search", headers,
                        {"timeframe":"daily", "date":day, "adjustment":"raw",
                         "sort_by":"ticker", "sort_direction":"asc",
                         "filters":json.dumps([{"field":"asset_class","op":"eq","value":"stock"},
                                               {"field":"pattern_bull_flag_state","op":"in",
                                                "value":["immature","mature"]}]),
                         "fields":",".join(FIELDS), "limit":100, "offset":offset})
        stock_date = (data.get("row_dates_by_asset_class") or {}).get("stock", data.get("date"))
        if stock_date != day or not isinstance(data.get("results"), list):
            raise ValueError("stale or invalid TickerDB snapshot")
        rows = data["results"]
        result.extend(rows)
        if data.get("has_more") is False:
            return result
        if data.get("has_more") is not True:
            raise ValueError("missing TickerDB pagination metadata")
        next_offset = data.get("next_offset")
        if not isinstance(next_offset, int) or next_offset <= offset:
            raise ValueError("invalid TickerDB pagination")
        offset = next_offset
    raise ValueError("Incomplete TickerDB pagination")

def tickerdb_snapshot(db, day):
    cache_key = "tickerdb_snapshot:" + day
    cached = db.execute("SELECT v FROM meta WHERE k=?", (cache_key,)).fetchone()
    if cached is not None:
        return json.loads(cached[0])
    rows = scan_rows(day)
    db.execute("INSERT INTO meta(k,v) VALUES(?,?)", (cache_key, json.dumps(rows)))
    dirty(db)
    db.commit()
    print("[STOCK BULL FLAG TICKERDB] scan saved date=%s candidates=%d immature=%d mature=%d" %
          (day, len(rows), sum(r.get("pattern_bull_flag_state") == "immature" for r in rows),
           sum(r.get("pattern_bull_flag_state") == "mature" for r in rows)), flush=True)
    print("[STOCK BULL FLAG TICKERDB] sample=" + ",".join(str(r.get("ticker","")) for r in rows[:30]), flush=True)
    return rows

def tickerdb_only():
    # Optional diagnostic mode; normal paper operation requires Binance matching.
    return os.getenv("STOCK_BULL_FLAG_TICKERDB_ONLY", "0") == "1"

def database():
    root = Path(os.getenv("DATA_DIR", "/data"))
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "stock_bull_flag_paper.sqlite3", timeout=15)
    db.row_factory = sqlite3.Row
    db.executescript("""CREATE TABLE IF NOT EXISTS scans(session TEXT PRIMARY KEY, source TEXT,
                     count INTEGER, matched INTEGER, scanned_at TEXT);
                     CREATE TABLE IF NOT EXISTS paper(session TEXT, ticker TEXT, level INTEGER,
                     source TEXT, state TEXT, support REAL, resistance REAL, level_source TEXT,
                     planned REAL, planned_target REAL, status TEXT, fill REAL, target REAL,
                     entered TEXT, exited TEXT, eod_pct REAL,
                     PRIMARY KEY(session,ticker,level));
                     CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT);""")
    return db

def record_scan(db, session, source, rows, symbols, now):
    matched = set()
    for r in rows:
        ticker = r.get("ticker")
        if (ticker not in symbols or r.get("asset_class") != "stock"
                or r.get("pattern_bull_flag_state") not in ("immature","mature")
                or r.get("pattern_bull_flag_breakout") is not False):
            continue
        try:
            entries = levels(r["support_level_price"], r["resistance_level_price"])
        except (TypeError, ValueError, KeyError):
            continue
        matched.add(ticker)
        source_type = "TickerDB general levels: "+str(r.get("support_type"))+"/"+str(r.get("resistance_type"))
        for i, entry in enumerate(entries, 1):
            db.execute("INSERT OR IGNORE INTO paper VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (session,ticker,i,source,r["pattern_bull_flag_state"],
                        float(r["support_level_price"]),float(r["resistance_level_price"]),
                        source_type,entry,entry*1.01,"WAITING",None,None,"","",None))
    db.execute("INSERT INTO scans VALUES(?,?,?,?,?)",(session,source,len(rows),len(matched),now))
    dirty(db)
    db.commit()

def dirty(db):
    db.execute("INSERT INTO meta VALUES('dirty','1') ON CONFLICT(k) DO UPDATE SET v='1'")

def session_schedule(start, end):
    import pandas_market_calendars as mcal
    return mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)

def yahoo_bars(ticker, day, market_open, market_close):
    import yfinance as yf
    from datetime import date
    next_day = (date.fromisoformat(day)+timedelta(days=1)).isoformat()
    # Yahoo uses '-' for shares that use '.' as class delimiter.
    df = yf.Ticker(ticker.replace(".","-")).history(start=day, end=next_day,
                       interval="5m", auto_adjust=False, prepost=False, raise_errors=True)
    expected = int((market_close-market_open).total_seconds()/300)
    bars = []
    for ix, row in df.iterrows():
        if not market_open <= ix < market_close:
            continue
        vals = tuple(float(row[k]) for k in ("Open","High","Low","Close"))
        if not all(math.isfinite(x) and x > 0 for x in vals):
            raise ValueError("invalid Yahoo bar")
        if not vals[2] <= min(vals[0], vals[3]) <= max(vals[0], vals[3]) <= vals[1]:
            raise ValueError("invalid OHLC")
        bars.append((ix.to_pydatetime().astimezone(timezone.utc), *vals))
    bars.sort()
    if len(bars) != expected or any(t[0] != market_open+timedelta(minutes=5*i) for i,t in enumerate(bars)):
        raise ValueError("incomplete Yahoo session")
    return [(t.isoformat(),o,h,l,c) for t,o,h,l,c in bars]

def report(db, today):
    due = db.execute("SELECT DISTINCT session,ticker FROM paper WHERE status='WAITING' AND session<? ORDER BY session,ticker",(today,)).fetchall()
    for row in due[:50]:
        day, ticker = row
        try:
            schedule = session_schedule(day,day)
            if schedule.empty:
                raise ValueError("not a market session")
            bars = yahoo_bars(ticker,day,schedule.iloc[0]["market_open"],schedule.iloc[0]["market_close"])
            for p in db.execute("SELECT level,planned FROM paper WHERE session=? AND ticker=?",(day,ticker)).fetchall():
                status,fill,target,entered,exited,pct = simulate(p["planned"],bars)
                db.execute("UPDATE paper SET status=?,fill=?,target=?,entered=?,exited=?,eod_pct=? WHERE session=? AND ticker=? AND level=?",
                           (status,fill,target,entered,exited,pct,day,ticker,p["level"]))
            dirty(db)
            db.commit()
            print("[STOCK BULL FLAG] Yahoo results saved %s %s" % (ticker,day),flush=True)
        except Exception as exc:
            LOG.warning("[STOCK BULL FLAG] Yahoo missing for %s %s: %s",ticker,day,type(exc).__name__)

def sheet(db):
    import gspread
    from google.oauth2.service_account import Credentials
    from crash_sheets_dashboard import DEFAULT_EMA_FILTER_ID
    raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON","").strip()
    sid = (os.getenv("STOCK_BULL_FLAG_SHEETS_ID") or os.getenv("BULL_FLAG_SHEETS_ID")
           or os.getenv("CRASH_SHEETS_TARGET_ID") or DEFAULT_EMA_FILTER_ID).strip()
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds = (Credentials.from_service_account_info(json.loads(raw),scopes=scopes) if raw.startswith("{")
             else Credentials.from_service_account_file(raw,scopes=scopes))
    book = gspread.authorize(creds).open_by_key(sid)
    try:
        tab = book.worksheet(TITLE)
    except gspread.WorksheetNotFound:
        tab = book.add_worksheet(title=TITLE,rows=100,cols=40)
    # Persistent DB is source of truth; only rewrite when a scan/result changes.
    header = ["Session NY","Ticker","Level","Signal date","Bull Flag status","Support","Resistance",
              "Levels source","Planned entry","Planned TP","Result","Paper fill","Actual TP",
              "Entry UTC","TP UTC","EOD/TP %"]
    values = [header]+[[x if x is not None else "" for x in tuple(r)]
                      for r in db.execute("SELECT * FROM paper ORDER BY session DESC,ticker,level")]
    stats = [["Session NY","Signal date","TickerDB candidates","Binance matched","Entries filled","TP","Ambiguous","Not entered","Open at close","Pending"]]
    for scan in db.execute("SELECT * FROM scans ORDER BY session DESC"):
        counts = dict(db.execute("SELECT status,count(*) FROM paper WHERE session=? GROUP BY status",(scan["session"],)).fetchall())
        stats.append([scan["session"],scan["source"],scan["count"],scan["matched"],
                      sum(counts.get(k,0) for k in ("TP","AMBIGUOUS","OPEN_EOD")),
                      *[counts.get(k,0) for k in ("TP","AMBIGUOUS","NO_ENTRY","OPEN_EOD","WAITING")]])
    completed = {r[0] for r in db.execute("SELECT source FROM scans")}
    for cached in db.execute("SELECT k,v FROM meta WHERE k LIKE 'tickerdb_snapshot:%' ORDER BY k DESC"):
        source = cached[0].split(":", 1)[1]
        if source not in completed:
            label = "TEST ONLY" if tickerdb_only() else "BINANCE PENDING"
            stats.append([label, source, len(json.loads(cached[1])), "NOT VERIFIED",
                          "", "", "", "", "", ""])
    performance = [["Level","Planned","Filled","TP","Ambiguous","Not entered",
                    "Open EOD","Pending","TP / filled (%)"]]
    for i in range(1,5):
        counts = dict(db.execute("SELECT status,count(*) FROM paper WHERE level=? GROUP BY status",(i,)).fetchall())
        filled = sum(counts.get(k,0) for k in ("TP","AMBIGUOUS","OPEN_EOD"))
        wins = counts.get("TP",0)
        performance.append([i,sum(counts.values()),filled,wins,
                            *[counts.get(k,0) for k in ("AMBIGUOUS","NO_ENTRY","OPEN_EOD","WAITING")],
                            round(100*wins/filled,2) if filled else ""])
    if tab.row_count < max(len(values),len(stats)) or tab.col_count < 37:
        tab.resize(rows=max(tab.row_count,len(values)+100,len(stats)+100),cols=max(tab.col_count,40))
    tab.batch_update([{"range":"A1","values":values},{"range":"R1","values":stats},
                      {"range":"AC1","values":performance}])
    print("[STOCK BULL FLAG SHEETS] updated tab=%s rows=%d daily_scans=%d" %
          (TITLE,len(values)-1,len(stats)-1),flush=True)
    db.execute("INSERT INTO meta VALUES('dirty','0') ON CONFLICT(k) DO UPDATE SET v='0'")
    db.commit()

def step(now=None):
    now = now or datetime.now(NY)
    today = now.date().isoformat()
    with closing(database()) as db:
        mode = "tickerdb_only" if tickerdb_only() else "binance_matching"
        previous_mode = db.execute("SELECT v FROM meta WHERE k='paper_mode'").fetchone()
        if previous_mode is None or previous_mode[0] != mode:
            db.execute("INSERT INTO meta VALUES('paper_mode',?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",(mode,))
            dirty(db)
            db.commit()
        # Evaluate yesterday's regular-market session on the following calendar day.
        report(db,today)
        # TickerDB publishes overnight. Never create a retroactive session plan.
        if now.hour >= 1 and not db.execute("SELECT 1 FROM scans WHERE session=?",(today,)).fetchone():
            cal = session_schedule(today, today)
            if not cal.empty and now.astimezone(timezone.utc) < cal.iloc[0]["market_open"]:
                prev = session_schedule((now.date()-timedelta(days=14)).isoformat(),
                                        (now.date()-timedelta(days=1)).isoformat())
                source = prev.index[-1].date().isoformat()
                try:
                    rows = tickerdb_snapshot(db,source)
                    if tickerdb_only():
                        # Do not touch Binance or create any paper entry during this test.
                        if db.execute("SELECT v FROM meta WHERE k='dirty'").fetchone()[0] == "1":
                            print("[STOCK BULL FLAG TICKERDB] TEST ONLY: Binance skipped, candidates=%d" % len(rows), flush=True)
                    else:
                        symbols = binance_symbols()
                        record_scan(db,today,source,rows,symbols,now.isoformat())
                        print("[STOCK BULL FLAG] daily scan saved for %s candidates=%d matched=%d" %
                              (today,len(rows),db.execute("SELECT matched FROM scans WHERE session=?",(today,)).fetchone()[0]),flush=True)
                except Exception as exc:
                    LOG.warning("[STOCK BULL FLAG] daily scan deferred: %s",type(exc).__name__)
        flag = db.execute("SELECT v FROM meta WHERE k='dirty'").fetchone()
        if flag is None or flag[0] == "1":
            sheet(db)

def start():
    global _STARTED
    if _STARTED or os.getenv("STOCK_BULL_FLAG_PAPER_ENABLED","0") != "1":
        return False
    if not key():
        LOG.warning("[STOCK BULL FLAG] TickerDB key missing")
        return False
    _STARTED = True
    def loop():
        while True:
            try:
                step()
            except Exception as exc:
                LOG.warning("[STOCK BULL FLAG] deferred: %s",type(exc).__name__)
            time.sleep(900)
    threading.Thread(target=loop,daemon=True,name="stock-bull-flag-paper").start()
    return True

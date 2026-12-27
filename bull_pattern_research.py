"""Bull Flag + Bull Pennant paper research; optional new-signal notification hook."""
import gzip
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import btc_flag_context
import btc_virtual_direction as virtual
import eth_pattern_context as eth
import formation_filters_v2 as filters
import formation_paper_ohlcv as paper_candles
import bull_flag_paper as legacy
import bull_pattern_entry_policy as bull_entry
import bull_flag_video_shadow as video_shadow
import coinbeacon_scan_schedule as cb_scan

LOG = logging.getLogger("bull_pattern_research")
FRAMES = ("15m", "1h", "4h", "1d")
STEP_MS = 900_000
EIGHT = 8 * 3600_000
DAY = 24 * 3600_000
MAX_NEW_PER_SCAN = 12
BEARS = ("bear-flag", "bear-pennant")
_STARTED = False


def database():
    root = Path(os.getenv("DATA_DIR", "/data"))
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "bull_pattern_research.sqlite3", timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS patterns(
      id TEXT PRIMARY KEY, symbol TEXT NOT NULL, tf TEXT NOT NULL,
      kind TEXT NOT NULL, first_ms INTEGER NOT NULL, last_ms INTEGER NOT NULL,
      status TEXT NOT NULL, entry REAL, entry_ms INTEGER, target REAL,
      outcome_8h TEXT, outcome_24h TEXT, archived INTEGER DEFAULT 0,
      payload TEXT NOT NULL)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_patterns_pending ON patterns(first_ms,archived)")
    db.commit()
    return db


def identity(row, item, tf):
    # Prefer provider ID; otherwise use stable pole geometry, never changing price/score.
    provider_id = row.get("id") or item.get("id") or item.get("patternId")
    if provider_id is not None and str(provider_id).strip():
        anchor = str(provider_id)
    else:
        flag = item.get("flag") or {}
        a, b = flag.get("poleStart") or {}, flag.get("poleEnd") or {}
        if not a.get("time") or not b.get("time"):
            return None  # do not invent identity or suppress separate formations
        anchor = str(a["time"]) + ":" + str(b["time"])
    sym = row.get("symbol")
    kind = str(item.get("type", "")).lower().replace(" ", "-")
    return hashlib.sha256(("%s|%s|%s|%s" % (sym, tf, kind, anchor)).encode()).hexdigest()[:32]


def level(obj):
    if isinstance(obj, (int, float, str)):
        return legacy._number(obj)
    if isinstance(obj, dict):
        for k in ("price", "value", "current", "endPrice", "lastPrice"):
            v = legacy._number(obj.get(k))
            if v:
                return v
    return None


def extract(row, tf):
    if not isinstance(row, dict) or not isinstance(row.get("item"), dict):
        return None
    item = row["item"]
    kind = str(item.get("type", "")).lower().replace(" ", "-")
    sym = row.get("symbol", "")
    if kind not in ("bull-flag", "bull-pennant", *BEARS) or not isinstance(sym, str) or not sym.endswith("USDT"):
        return None
    if row.get("exchange") != "binance-futures" or row.get("tf") != tf:
        return None
    lower, upper = level(item.get("lower")), level(item.get("upper"))
    status = str(item.get("status") or "unknown").lower()
    if status not in ("forming", "near", "broken", "retest", "failed"):
        status = "unknown"
    flag = item.get("flag") or {}
    position = flag.get("position")
    if not isinstance(position, (int, float)) or not 0 <= position <= 1:
        position = None
    return sym, kind, status, lower, upper, position, item


def _paper_market_price(symbol):
    """Fetch a fresh last-traded futures price solely for a virtual entry."""
    try:
        response = legacy.requests.get(
            "https://fapi.binance.com/fapi/v1/ticker/price",
            params={"symbol": symbol}, timeout=7)
        response.raise_for_status()
        quote = response.json()
        if not isinstance(quote, dict) or quote.get("symbol") != symbol:
            return None
        return legacy._number(quote.get("price"))
    except Exception as exc:
        LOG.warning("Bull paper quote unavailable %s: %s", symbol, type(exc).__name__)
        return None


def _paper_open(obj, symbol, status, now):
    """Open paper-only at signal on new NEAR/FORMING patterns, never BROKEN."""
    if (obj["entry"] or
            obj["payload"].get("entry_model") != "SIGNAL_MARKET_V2" or
            obj["payload"].get("initial_status") not in ("near", "forming") or
            status not in ("near", "forming") or
            now != obj["payload"].get("first_ms")):
        return False
    price = _paper_market_price(symbol)
    if price is None:
        return False
    obj["entry"] = price
    obj["entry_ms"] = now
    obj["target"] = price * (0.99 if obj["payload"].get("kind") in BEARS else 1.01)
    obj["payload"]["entry_reason"] = "SIGNAL_MARKET_NEAR_FORMING"
    obj["payload"]["entry_quote_at_ms"] = now
    obj["payload"]["entry_price_source"] = "BINANCE_FUTURES_LAST_PRICE"
    obj["payload"]["tp_evaluation_from_ms"] = (now // STEP_MS + 1) * STEP_MS
    return True


def _closed(now):
    return now // STEP_MS * STEP_MS


def _outcome(bars, entry, target, entry_ms):
    if not entry or not target or not entry_ms:
        return "NO_ENTRY"
    # The partially formed signal candle is not a valid subsequent TP observation.
    first_eligible_bar = ((entry_ms + STEP_MS - 1) // STEP_MS) * STEP_MS
    for b in bars:
        if b[0] < first_eligible_bar:
            continue
        if (target < entry and b[3] <= target) or (target > entry and b[2] >= target):
            return "TP_1_PERCENT"
    return "NO_TP"


def _store(db, obj):
    db.execute("UPDATE patterns SET last_ms=?,status=?,entry=?,entry_ms=?,target=?,"
               "outcome_8h=?,outcome_24h=?,archived=?,payload=? WHERE id=?",
               (obj["last_ms"],obj["status"],obj["entry"],obj["entry_ms"],
                obj["target"],obj["outcome_8h"],obj["outcome_24h"],obj["archived"],
                json.dumps(obj["payload"], separators=(",", ":"), allow_nan=False),obj["id"]))
    db.commit()


def _r2(db, obj):
    if obj["archived"] or not obj["outcome_24h"]:
        return
    try:
        from btc_hourly_direction import _r2_client
        client, bucket = _r2_client()
        if client is None:
            return
        stamp = datetime.fromtimestamp(obj["first_ms"]/1000, timezone.utc).strftime("%Y-%m")
        key = "bull-patterns-learning/%s/%s.json.gz" % (stamp,obj["id"])
        obj["payload"].update(result_8h=obj["outcome_8h"], entry=obj["entry"], target=obj["target"])
        body = gzip.compress(json.dumps(obj["payload"], separators=(",", ":"), allow_nan=False).encode())
        client.put_object(Bucket=bucket,Key=key,Body=body,
                          ContentType="application/json",ContentEncoding="gzip")
        obj["archived"] = 1
        obj["payload"]["r2_key"] = key
        _store(db,obj)
    except Exception as exc:
        LOG.warning("Bull patterns R2 pending: %s",type(exc).__name__)


def _video_shadow_followup(obj, budget):
    p = obj["payload"]
    if not p.get("video_shadow_enabled"):
        return
    if "video_shadow" not in p:
        if budget[0] <= 0:
            return
        budget[0] -= 1
        cutoff = _closed(obj["first_ms"])
        try:
            history, complete = paper_candles.window(obj["symbol"], cutoff-160*STEP_MS, cutoff)
            if not complete:
                return
            p["historical_source"] = paper_candles.SOURCE
            p["historical_15m"] = history
            p["historical_complete"] = complete
            p["video_shadow"] = video_shadow.setup(history, obj["tf"], obj["first_ms"])
        except Exception as exc:
            LOG.warning("Bull flag video history unavailable: %s", type(exc).__name__)
            # Temporary lack of data is not a final result, even after 24h.
            return
    m = p["video_shadow"]
    if p.get("complete_24h") and "outcome_8h" not in m:
        m["outcome_8h"] = video_shadow.outcome(
            m, p["candles_24h"], obj["first_ms"], EIGHT)
    for hours, horizon in ((8, EIGHT), (24, DAY)):
        if p.get("complete_%dh" % hours) and "outcome_%dh" % hours not in m:
            m["outcome_%dh" % hours] = video_shadow.outcome(
                m, p["candles_%dh" % hours], obj["first_ms"], horizon)
    print("[BULL FLAG VIDEO SHADOW] %s %s setup=%s 8h=%s 24h=%s" %
          (obj["symbol"], obj["tf"], m.get("setup_status"),
           m.get("outcome_8h", {}).get("result"), m.get("outcome_24h", {}).get("result")), flush=True)


def _wick_shadow(bars, first_ms, horizon):
    """Retrospective paper-only confirmation; no price or order API."""
    start = ((first_ms + STEP_MS - 1) // STEP_MS) * STEP_MS
    # Both candles must close within one hour of discovery.
    for a, b in zip(bars, bars[1:]):
        if a[0] < start or b[0] != a[0] + STEP_MS:
            continue
        entry_ms = b[0] + STEP_MS
        if entry_ms > first_ms + 4 * STEP_MS:
            break
        _, o, h, l, c, v = a
        body = abs(c-o)
        wick = min(o,c)-l
        if body <= 0 or wick < 3*body or b[4] <= b[1]:
            continue
        entry = b[4]
        target = entry * 1.01
        result = dict(result="PENDING", entry=entry, entry_ms=entry_ms,
                      target=target, wick_ratio=wick/body,
                      wick_range_ratio=wick/(h-l) if h>l else 0,
                      wick_volume=v, wick_ms=a[0],
                      confirmation_body_pct=100*(b[4]/b[1]-1))
        eligible = [x for x in bars if entry_ms <= x[0] < start+horizon]
        low = entry
        for x in eligible:
            if x[2] >= target:
                result.update(result="TP_1_PERCENT",
                              tp_minutes=(x[0]+STEP_MS-entry_ms)/60000,
                              pre_tp_drawdown_pct=100*(low/entry-1),
                              tp_bar_low_pct=100*(x[3]/entry-1))
                return result
            low = min(low,x[3])
        result.update(result="NO_TP", pre_tp_drawdown_pct=100*(low/entry-1))
        return result
    return {"result":"NO_CONFIRMATION"}


def _wick_followup(obj):
    p = obj["payload"]
    if p.get("initial_status") not in ("near", "forming"):
        return
    m = p.setdefault("wick_shadow", {"mode":"PAPER_ONLY","strategy":"BULL_WICK_CONFIRMATION",
                                     "window_basis":"discovery","entry_model":"CONFIRMATION_CLOSE"})
    for hours, horizon in ((8,EIGHT),(24,DAY)):
        key = "outcome_%dh" % hours
        if p.get("complete_%dh" % hours) and key not in m:
            m[key] = _wick_shadow(p["candles_%dh" % hours],obj["first_ms"],horizon)
            print("[BULL WICK SHADOW] %s %s %s %s" %
                  (obj["symbol"],obj["tf"],key,m[key]["result"]),flush=True)


def followups(db, now):
    for row in db.execute("SELECT * FROM patterns WHERE archived=0 ORDER BY first_ms").fetchall():
        obj = dict(row)
        obj["payload"] = json.loads(obj["payload"])
        age = now - obj["first_ms"]
        if age >= EIGHT + STEP_MS and not obj["outcome_8h"]:
            try:
                start = ((obj["first_ms"] + STEP_MS-1)//STEP_MS)*STEP_MS
                bars, _ = paper_candles.window(obj["symbol"], start, start+EIGHT)
                obj["payload"]["candles_8h"] = bars
                obj["payload"]["complete_8h"] = len(bars) == 32 and all(
                    b[0] - a[0] == STEP_MS for a, b in zip(bars, bars[1:]))
                if obj["payload"]["complete_8h"]:
                    obj["payload"]["candles_8h_source"] = paper_candles.SOURCE
                    obj["outcome_8h"] = _outcome(bars,obj["entry"],obj["target"],obj["entry_ms"])
                    _store(db,obj)
            except Exception as exc:
                LOG.warning("Bull patterns 8h followup: %s",type(exc).__name__)
        if age >= DAY + STEP_MS and not obj["outcome_24h"]:
            try:
                # Fetch all closed 15m bars after discovery; 96 bars for 24 hours.
                start = ((obj["first_ms"] + STEP_MS-1)//STEP_MS)*STEP_MS
                bars, complete = paper_candles.window(obj["symbol"], start, start+DAY)
                obj["payload"]["candles_24h"] = bars
                obj["payload"]["complete_24h"] = len(bars) == 96 and all(
                    b[0]-a[0] == STEP_MS for a,b in zip(bars,bars[1:]))
                if obj["payload"]["complete_24h"]:
                    obj["payload"]["candles_24h_source"] = paper_candles.SOURCE
                    if not obj["outcome_8h"]:
                        early = bars[:32]
                        obj["payload"].update(candles_8h=early, complete_8h=True,
                                              candles_8h_source=paper_candles.SOURCE)
                        obj["outcome_8h"] = _outcome(early,obj["entry"],obj["target"],obj["entry_ms"])
                    obj["outcome_24h"] = _outcome(bars,obj["entry"],obj["target"],obj["entry_ms"])
                    obj["payload"]["result_24h"] = obj["outcome_24h"]
                    _store(db,obj)
            except Exception as exc:
                LOG.warning("Bull patterns 24h followup: %s",type(exc).__name__)
        if obj["payload"].get("complete_8h") or obj["payload"].get("complete_24h"):
            # Bull Wick Learning paused. Keep the parent research records.
            _store(db,obj)
        if obj["outcome_24h"]:
            # Allow the bounded research queue to catch up before archiving.
            if (obj["payload"].get("video_shadow_enabled") and
                    "outcome_24h" not in obj["payload"].get("video_shadow", {})):
                continue
            _r2(db,obj)


def video_followups(db):
    # Run after discovery/entry notification, never in the real entry path.
    # Enqueue bounded asynchronous history work, never synchronous API calls.
    budget = [512]
    for row in db.execute("SELECT * FROM patterns WHERE archived=0 AND "
                          "tf IN ('15m','1h') AND kind='bull-flag' AND "
                          "(outcome_8h IS NOT NULL OR outcome_24h IS NOT NULL) "
                          "ORDER BY first_ms").fetchall():
        obj = dict(row)
        obj["payload"] = json.loads(obj["payload"])
        p = obj["payload"]
        if not p.get("video_shadow_enabled"):
            continue
        if "outcome_24h" in p.get("video_shadow", {}):
            continue
        try:
            _video_shadow_followup(obj, budget)
            _store(db, obj)
            if obj["outcome_24h"] and "outcome_24h" in p.get("video_shadow", {}):
                _r2(db, obj)
        except Exception as exc:
            LOG.warning("Bull flag video observer: %s", type(exc).__name__)


def _sheet(db):
    try:
        import gspread
        from google.oauth2.service_account import Credentials
        from crash_sheets_dashboard import DEFAULT_EMA_FILTER_ID
        raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON","").strip()
        sid = (os.getenv("BULL_FLAG_SHEETS_ID") or os.getenv("CRASH_SHEETS_TARGET_ID")
               or DEFAULT_EMA_FILTER_ID).strip()
        if not raw or not sid:
            print("[BULL PATTERN SHEETS] missing credentials or sheet ID",flush=True)
            LOG.warning("Bull patterns Sheets not configured")
            return
        try:
            info = json.loads(raw)
        except json.JSONDecodeError:
            info = None
        scopes = ["https://www.googleapis.com/auth/spreadsheets"]
        creds = (Credentials.from_service_account_info(info,scopes=scopes) if isinstance(info,dict)
                 else Credentials.from_service_account_file(raw,scopes=scopes))
        book = gspread.authorize(creds).open_by_key(sid)
        width = 42 + len(virtual.SIGNAL) + len(eth.HEADERS) + 3
        try:
            sheet = book.worksheet("BULL_PATTERNS_LEARNING")
        except gspread.WorksheetNotFound:
            sheet = book.add_worksheet(title="BULL_PATTERNS_LEARNING",rows=1500,cols=width)
        if sheet.col_count < width:
            sheet.resize(cols=width)
        if not getattr(_sheet, "_history", None):
            _sheet._history = virtual.replay(book)
        values = [["ID","Coin","Pattern","TF","First UTC","Last UTC","Status",
                   "Position","Lower","Upper","TP 1% target","Paper entry",
                   "TP 8h","TP 24h","Observations","24h closed bars",
                   "Video shadow setup","Video shadow 24h","BTC SuperTrend 15m (ilk sinyal)","BTC ST MA 15m (ilk sinyal)","BTC Ortak 15m","BTC SuperTrend 1h (ilk sinyal)","BTC SuperTrend 4h (ilk sinyal)","BTC SuperTrend 1D (ilk sinyal)"] + btc_flag_context.HEADERS + virtual.SIGNAL + eth.HEADERS + ["İlk durum","V2 filtre","V2 sürüm"]]
        for row in db.execute("SELECT * FROM patterns ORDER BY first_ms DESC LIMIT 1000"):
            r=dict(row); p=json.loads(r["payload"]); latest=p.get("latest",{})
            values.append([r["id"],r["symbol"],r["kind"],r["tf"],
                datetime.fromtimestamp(r["first_ms"]/1000,timezone.utc).isoformat(),
                datetime.fromtimestamp(r["last_ms"]/1000,timezone.utc).isoformat(),
                r["status"],latest.get("position",""),latest.get("lower",""),
                latest.get("upper",""),r["target"] or "",r["entry"] or "",
                r["outcome_8h"] or "",r["outcome_24h"] or "",
                len(p.get("observations",[])),len(p.get("candles_24h",[])),
                p.get("video_shadow",{}).get("setup_status",""),
                p.get("video_shadow",{}).get("outcome_24h",{}).get("result",""),p.get("btc_st",""),p.get("btc_ma",""),p.get("btc_direction",""),
                *[p.get("btc_st_"+tf,"") for tf in ("1h","4h","1d")],
                *(p.get("btc_distance") or [""]*18),
                *virtual.signal_values(p.get("btc_virtual", _sheet._history.get(_closed(r["first_ms"])))),
                *eth.cells(p.get("eth_context")),p.get("initial_status",""),p.get("v2_match",""),p.get("v2_version","")])
        sheet.update(range_name="A1",values=values)
        # Preserve existing BULL_WICK_LEARNING history without further writes.
        print("[BULL PATTERN SHEETS] updated rows=%d" % (len(values)-1),flush=True)
        LOG.info("Bull patterns Sheets updated rows=%d",len(values)-1)
    except Exception as exc:
        print("[BULL PATTERN SHEETS ERROR] %s: %s" % (type(exc).__name__,str(exc)[:130]),flush=True)
        LOG.warning("Bull patterns sheet update failed: %s",type(exc).__name__)


def step():
    now = int(time.time()*1000)
    print("[BULL PATTERN SCAN] begin at_ms=%d" % now,flush=True)
    db=database()
    try:
        due=cb_scan.due_frames(now)
        st, ma, btc = btc_flag_context.direction(now)
        higher = {'btc_distance': btc_flag_context.lookup(now), 'btc_virtual': virtual.at(now), 'eth_context': eth.at(now)}
        deadline = time.monotonic() + 15
        while True:
            cache = getattr(btc_flag_context, "higher_st", {})
            for tf, period in (("1h",3600000),("4h",14400000),("1d",86400000)):
                higher["btc_st_"+tf] = cache.get((tf,now//period*period),"VERİ YOK")
            if "VERİ YOK" not in higher.values() or time.monotonic() >= deadline:
                break
            time.sleep(0.25)
        print("[FLAG BTC HTF]", higher, flush=True)
        print("[FLAG BTC] direction=%s" % btc, flush=True)
        fresh=0
        bear_count=0
        for tf in due:
            if not cb_scan.claim_frame(db,tf,now):
                continue
            try:
                params = {"exchange":"binance-futures","timeframe":tf,"quote":"USDT",
                          "type":"bull-flag,bull-pennant,bear-flag,bear-pennant"}
                try:
                    data = cb_scan.board("patterns", params)
                except legacy.requests.HTTPError as exc:
                    if getattr(exc.response, "status_code", None) not in (400, 422):
                        raise
                    LOG.warning("Bear Pennant query rejected on %s; keeping prior detectors", tf)
                    data = cb_scan.board("patterns",
                                       dict(params,type="bull-flag,bull-pennant,bear-flag"))
                observed_at = time.time()
                if data.get("kind")!="patterns" or data.get("timeframe")!=tf:
                    raise ValueError("INVALID_COINBEACON_BOARD")
                items=data.get("items",[])
                print("[BULL PATTERN API] tf=%s kind=%s total=%s returned=%s" % (tf,data.get("kind"),data.get("total"),len(items) if isinstance(items,list) else "invalid"),flush=True)
                if not isinstance(items,list):
                    raise ValueError("INVALID_PATTERN_ITEMS")
                if int(data.get("total",len(items)))>len(items):
                    LOG.warning("Bull patterns coverage truncated tf=%s %s/%s",
                                tf,len(items),data.get("total"))
                for raw in items:
                    got=extract(raw,tf)
                    if not got:
                        continue
                    sym,kind,status,lower,upper,position,item=got
                    ident=identity(raw,item,tf)
                    if not ident:
                        continue
                    found=db.execute("SELECT * FROM patterns WHERE id=?",(ident,)).fetchone()
                    # Ignore newly discovered BROKEN/RETEST/FAILED/unknown:
                    # they neither open paper orders nor consume scan capacity.
                    if not found and status not in ("near", "forming"):
                        continue
                    if not found and (bear_count if kind in BEARS else fresh)>=MAX_NEW_PER_SCAN:
                        continue
                    latest={"at_ms":now,"status":status,"position":position,
                            "lower":lower,"upper":upper,
                            "measuredTarget":item.get("measuredTarget"),
                            "flag":item.get("flag")}
                    if found:
                        obj=dict(found);obj["payload"]=json.loads(obj["payload"])
                        # Preserve every 15m observation, but avoid duplicate sampling after restart.
                        obs=obj["payload"].setdefault("observations",[])
                        if not obs or _closed(obs[-1]["at_ms"])!=_closed(now):
                            obs.append(latest)
                        obj["payload"]["latest"]=latest
                        obj["last_ms"]=now
                        obj["status"]=status
                        # Never enter old or already-observed signals retroactively.
                        _paper_open(obj, sym, status, now)
                        _store(db,obj)
                        continue
                    bars,complete=[],False
                    payload={**higher,"btc_st":st,"btc_ma":ma,"btc_direction":btc,"schema":"bull_patterns_learning_v2","id":ident,
                             "symbol":sym,"tf":tf,"kind":kind,
                             "first_ms":now,"original_pattern":item,
                             "initial_status":status,"entry_model":"SIGNAL_MARKET_V2",
                             "latest":latest,"observations":[latest],
                             "historical_15m":bars,"historical_complete":complete,
                             "candles_8h":[],"candles_24h":[],"mode":"PAPER_ONLY"}
                    payload.update(v2_match=filters.match(kind,tf,status,now/1000,higher["btc_virtual"]),v2_version=filters.VERSION)
                    if (kind == "bull-flag" and tf in ("15m", "1h") and
                            os.getenv("BULL_FLAG_VIDEO_SHADOW_ENABLED", "1") == "1"):
                        payload["video_shadow_enabled"] = True
                    obj={"entry":None,"entry_ms":None,"target":None,"payload":payload}
                    _paper_open(obj, sym, status, now)
                    inserted = db.execute("INSERT OR IGNORE INTO patterns(id,symbol,tf,kind,first_ms,last_ms,status,entry,entry_ms,target,payload)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (ident,sym,tf,kind,now,now,status,obj["entry"],obj["entry_ms"],
                         obj["target"],json.dumps(payload,separators=(",",":"))))
                    db.commit()
                    if kind in BEARS:
                        bear_count += 1
                        continue  # Research only, never offer to long entry or Telegram
                    fresh+=1
                    # Only a successfully persisted, never-before-seen formation.
                    if inserted.rowcount == 1:
                        try:
                            candidate = filters.candidate(ident,sym,kind,tf,status,position,observed_at,
                                                          higher["btc_virtual"],higher["eth_context"])
                            if payload["v2_match"]:
                                candidate["signal_price"] = obj["entry"]
                                bull_entry.offer(candidate,time.time())
                        except Exception as exc:
                            LOG.warning("Bull entry notification failed: %s",type(exc).__name__)
                    print("[BULL PATTERN NEW] %s %s %s saved=%s status=%s position=%r" % (sym,tf,kind,ident,status,position),flush=True)
                    legacy._telegram(("🚩 YENİ SANAL FORMASYON\n%s %s %s\n"
                        "Durum: %s | Konum: %s\nAlt: %s | Üst: %s\n" %
                        (sym,tf,kind,status,position,lower,upper)) +
                        bull_entry.format_limit_prices(obj["entry"]))
            except cb_scan.QuotaDeferred as exc:
                print("[BULL PATTERN QUOTA] tf=%s detail=%s" % (tf,str(exc)),flush=True)
                break
            except Exception as exc:
                print("[BULL PATTERN SCAN ERROR] tf=%s error=%s detail=%s" % (tf,type(exc).__name__,str(exc)[:160]),flush=True)
                LOG.warning("Bull patterns scan %s failed: %s",tf,type(exc).__name__)
        followups(db,now)
        video_followups(db)
        try:
            btc_flag_context.enrich(db)
        except Exception:
            LOG.exception('BTC distance followup failed')
        _sheet(db)
        print("[BULL PATTERN SCAN] cycle finished new=%s" % fresh,flush=True)
        LOG.info("Bull patterns cycle finished new=%s",fresh)
    finally:
        db.close()


def start():
    global _STARTED
    if _STARTED or os.getenv("BULL_FLAG_PAPER_ENABLED","0")!="1":
        return False
    if not (os.getenv("api2") or os.getenv("API2") or os.getenv("COINBEACON_API_KEY")):
        return False
    _STARTED=True
    print("[BULL FLAG VIDEO SHADOW] enabled=%s mode=PAPER_ONLY" %
          (os.getenv("BULL_FLAG_VIDEO_SHADOW_ENABLED", "1") == "1"), flush=True)
    def run():
        while True:
            try:
                step()
            except Exception:
                LOG.exception("Bull pattern observer error")
            time.sleep(cb_scan.seconds_to_close())
    threading.Thread(target=run,name="bull-pattern-research",daemon=True).start()
    return True


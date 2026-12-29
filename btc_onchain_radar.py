"""Read-only BTC market/on-chain pilot. No order API or account data.
Known wallet net movement is a sample, not spot deposits or exchange-wide flows.
"""
import os, time, json, queue, sqlite3, threading
from datetime import datetime, timezone, timedelta
import requests

# Binance publicly announced these destination cold wallets on 2026-12-06.
# https://www.binance.com/en/square/post/12-06-2026-binance-to-move-btc-to-new-cold-wallet-addresses-in-batches-over-coming-days-395897461148553
BINANCE = (
    "bc1qa49ctl3tejed67xq7var6vvfjq6cfr54ady55w",
    "bc1q3rmpl50ppalxsd7szg6w3wyu00s6e0c0wme6mz",
    "bc1qa48crqszqflx93ytzhwwr5lnkkjzaq9qg37mdd",
    "bc1qjvwl8s36vpd22m7sxjfg7pencmfatspst4tpe5",
    "bc1q70wy90qqr4vh5js7mkull8t27uagvdhxvmaejh",
    "bc1qhauqjz4wae4tr4f52pjze5fwsfvq44lm4ajr8y",
    "bc1qnpzv8j5q0m05s8axksa8z56mgr8h4crgpqz5mc",
    "bc1qthemhrvrfjprg8jgnph2pxvxl2phkznf3t77ph",
    "bc1qufj6y9n2l7r738n53gydte9j65qar6ja06m33m",
    "bc1qvymnhqx5r0w26yklqurxwkf2p34sagtlnnpnkr",
)
Q = queue.Queue(maxsize=4)
HIGHER = {}
HORIZONS = (15, 60, 240, 1440)
PERIOD = 900000
LIMIT = 100.0

def offer(boundary, bars, st, ma):
    # Only closed bars, copied; no blocking or external I/O on trading thread.
    item = (boundary, [list(b) for b in bars[-110:]], st, ma, HIGHER.get(boundary // 3600000 * 3600000))
    try:
        Q.put_nowait(item)
    except queue.Full:
        pass

def higher(end, side):
    HIGHER.clear()
    HIGHER[end] = side

def wallet_map():
    # Optional additional verified addresses only; provenance maintained by operator.
    labels = {a: "Binance cold" for a in BINANCE}
    extra = json.loads(os.getenv("BTC_RADAR_VERIFIED_WALLETS", "{}"))
    if not isinstance(extra, dict) or len(extra) > 30:
        raise ValueError("invalid wallet configuration")
    for a, label in extra.items():
        if not isinstance(a, str) or not a.startswith(("bc1", "1", "3")) or not a.isalnum():
            raise ValueError("invalid wallet address")
        if label not in ("Binance cold", "Binance", "Bybit"):
            raise ValueError("invalid wallet label")
        labels[a] = label
    return labels

def wallet_delta(tx, labels):
    ins = tx.get("vin", [])
    outs = tx.get("vout", [])
    if not ins or any(not isinstance(i.get("prevout"), dict) for i in ins):
        return None
    inp = sum(i["prevout"]["value"] for i in ins
              if i["prevout"].get("scriptpubkey_address") in labels)
    out = sum(o["value"] for o in outs if o.get("scriptpubkey_address") in labels)
    # Any known exchange input is ambiguous (change, custody, internal shuffle).
    # Do not classify such transactions as external inflow or a market sell.
    return (out - inp) / 1e8, bool(inp), out / 1e8, inp / 1e8

def estimate_cdd(tx, incoming, session, observed):
    # Coin age is confirmation time of each spent output. Proportional allocation
    # to the tracked destination is an estimate, not a UTXO-level assignment.
    inputs = tx["vin"]
    if incoming < LIMIT or not 1 <= len(inputs) <= 5:
        return None
    total = age = 0.0
    for item in inputs:
        prev = item["prevout"]["value"] / 1e8
        r = session.get("https://mempool.space/api/tx/" + item["txid"] + "/status", timeout=(3, 5))
        r.raise_for_status()
        status = r.json()
        stamp = status.get("block_time")
        if not status.get("confirmed") or not stamp or stamp > observed:
            return None
        total += prev
        age += prev * (observed - stamp) / 86400
    return round(age * min(1.0, incoming / total), 3) if total else None

def candle_metrics(bars, boundary):
    closed = [b for b in bars if int(b[6]) < boundary]
    if not closed or int(closed[-1][6]) != boundary - 1:
        raise ValueError("stale spot candle")
    b = closed[-1]
    total, buy = float(b[5]), float(b[9])
    if not 0 <= buy <= total:
        raise ValueError("invalid volume")
    delta = 2 * buy - total
    return float(b[4]), delta, (delta / total if total else None), {
        int(x[6]) + 1: float(x[4]) for x in closed
    }

def open_db(path):
    db = sqlite3.connect(path, timeout=5)
    db.execute("pragma journal_mode=WAL")
    db.executescript("""
    create table if not exists txs(txid text primary key, seen integer, net real,
      tracked_input integer, incoming real, outgoing real, cdd real, source text);
    create table if not exists samples(bar integer primary key, observed integer,
      price real, delta real, imbalance real, st text, stma text, st1h text,
      coverage text, net real, candidates integer, cdd real, cdd_count integer,
      r15 real, r60 real, r240 real, r1440 real);
    """)
    return db

def poll_wallet(db, session, address, labels, started, log):
    r = session.get("https://mempool.space/api/address/" + address + "/txs/chain", timeout=(3, 8))
    r.raise_for_status()
    txs = r.json()
    now = int(time.time())
    # First poll does not invent historical detections. A full page means
    # history may have been truncated; report partial coverage.
    for tx in txs:
        stamp = tx.get("status", {}).get("block_time", 0)
        if not stamp or stamp < started or stamp > now:
            continue
        txid = tx["txid"]
        if db.execute("select 1 from txs where txid=?", (txid,)).fetchone():
            continue
        movement = wallet_delta(tx, labels)
        if movement is None:
            continue
        net, tracked, incoming, outgoing = movement
        # At most one CDD lookup per wallet polling pass; missing values stay null.
        cdd = None
        if not tracked and incoming >= LIMIT:
            if not getattr(session, "_radar_cdd_used", False):
                session._radar_cdd_used = True
                try:
                    cdd = estimate_cdd(tx, incoming, session, stamp)
                except (requests.RequestException, ValueError, KeyError):
                    pass
        with db:
            db.execute("insert or ignore into txs values(?,?,?,?,?,?,?,?)",
                       (txid, now, net, int(tracked), incoming, outgoing, cdd, labels[address]))
    return len(txs) < 25 or min((t.get("status", {}).get("block_time", 0) for t in txs), default=0) < now - 1800

def record(db, item, coverage):
    boundary, bars, st, ma, st1h = item
    price, delta, imbalance, closes = candle_metrics(bars, boundary)
    observed = int(time.time())
    # No future information; chain detections are used only after observed.
    tx = db.execute("select sum(net),sum(case when tracked_input=0 and incoming>=? then 1 else 0 end),sum(cdd),count(cdd) from txs where seen>? and seen<=?",
                    (LIMIT, boundary // 1000 - 900, boundary // 1000)).fetchone()
    usable = bool(coverage["recent_wallets"])
    net, alerts, cdd, count = tx
    with db:
        db.execute("insert or ignore into samples values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (boundary, observed, price, delta, imbalance, st, ma, st1h,
                    json.dumps(coverage, ensure_ascii=False), (net or 0) if usable else None,
                    (alerts or 0) if usable else None, cdd, count, None, None, None, None))
        for h in HORIZONS:
            col = "r" + str(h)
            for bar, base in db.execute("select bar,price from samples where "+col+" is null and bar<=?", (boundary-h*60000,)).fetchall():
                target = closes.get(bar+h*60000)
                if target is not None and base > 0:
                    db.execute("update samples set "+col+"=? where bar=?", (round((target/base-1)*100,4),bar))

def publish(db, client_factory, book_id):
    from gspread.exceptions import WorksheetNotFound
    book = client_factory().open_by_key(book_id)
    title = "BTC On-Chain Radar"
    header = ["Mum kapanış TSİ","Gözlem UTC epoch","BTCUSDT spot","Spot CVD delta BTC 15m","Spot delta oranı",
              "ST 15m","STMA 15m","ST 1h","Kapsam / veri durumu","İzlenen adres net BTC",
              "Büyük giriş adayı >=100 BTC","Tahmini CDD BTC-gün","CDD örnek sayısı",
              "15m getiri %","1h getiri %","4h getiri %","24h getiri %"]
    try:
        tab = book.worksheet(title)
    except WorksheetNotFound:
        tab = book.add_worksheet(title=title, rows=700, cols=len(header))
        tab.freeze(rows=1)
    existing = tab.row_values(1)
    if existing and existing != header:
        raise ValueError("unexpected radar worksheet header")
    rows = [header]
    for row in db.execute("select * from samples order by bar desc limit 672"):
        row = list(row)
        row[0] = datetime.fromtimestamp(row[0]/1000,timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M")
        rows.append(["" if v is None else v for v in row])
    if tab.row_count < len(rows) or tab.col_count < len(header):
        tab.resize(rows=max(tab.row_count,len(rows)),cols=max(tab.col_count,len(header)))
    tab.update(range_name="A1:Q"+str(len(rows)), values=rows, raw=True)

def run(data_dir, log, client_factory, book_id):
    labels = wallet_map()
    db = open_db(os.path.join(data_dir,"btc_onchain_radar.sqlite"))
    session = requests.Session()
    session.headers["User-Agent"] = "BTC-onchain-research/1.0"
    started = int(time.time())
    index, next_poll, next_publish = 0, 0, 0
    last_ok = {}
    log("[BTC RADAR] paper-only; known-wallet sample; no trading access")
    while True:
        try:
            item = Q.get(timeout=1)
            now = time.time()
            coverage = {"source":"confirmed tracked wallet sample; not spot deposits",
                        "wallets":len(labels),"bybit_wallets":sum(v=="Bybit" for v in labels.values()),
                        "recent_wallets":sum(now-t<2100 for t in last_ok.values()),
                        "cdd":"partial proportional estimate only"}
            record(db,item,coverage)
            log("[BTC RADAR] spot sample recorded "+str(item[0]))
        except queue.Empty:
            pass
        except Exception as exc:
            log("[BTC RADAR] sample error "+type(exc).__name__)
        now = time.time()
        if now >= next_poll:
            addresses = list(labels)
            session._radar_cdd_used = False
            next_poll = now + 180
            for _ in range(min(2,len(addresses))):
                address = addresses[index % len(addresses)]
                index += 1
                try:
                    if poll_wallet(db,session,address,labels,started,log):
                        last_ok[address] = time.time()
                    else:
                        last_ok.pop(address,None)
                except Exception as exc:
                    last_ok.pop(address,None)
                    log("[BTC RADAR] wallet source error "+type(exc).__name__)
                    if getattr(getattr(exc,"response",None),"status_code",None) == 429:
                        next_poll = time.time()+900
                        break
        if now >= next_publish:
            next_publish = now + 3600
            try:
                if db.execute("select 1 from samples limit 1").fetchone():
                    publish(db,client_factory,book_id)
                    log("[BTC RADAR] Sheets updated")
                else:
                    next_publish = now + 60
            except Exception as exc:
                next_publish = now + 300
                log("[BTC RADAR] Sheets error "+type(exc).__name__)

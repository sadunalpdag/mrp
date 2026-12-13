"""Isolated spot paper tracker. No account or order API."""
import os
import time
import json
import math
import sqlite3
import requests


def sample(key, symbol):
    names = ['supertrend', 'rsi', 'adx', 'price', 'high']
    items = [dict(id=n, indicator=n, backtrack=1) for n in names]
    items[1:1] = [dict(id=f"st{m}", indicator="supertrend", period=10,
                       multiplier=m, backtrack=1) for m in (2, 3)]
    items.insert(5, dict(id='dema', indicator='dema', period=200, backtrack=1))
    key = key.strip()
    if key.startswith('taapi_live_sk_'):
        construct = dict(id='scan', exchange='binance', symbol=symbol+'USDT',
                         timeframe='15m', indicators=items[:6])
        response = requests.post('https://v2.taapi.io/bulk', json={'constructs':[construct]},
                                 headers={'Authorization':'Bearer '+key}, timeout=12,
                                 allow_redirects=False)
        response.raise_for_status()
        data = response.json()['scan']
        time.sleep(8)
        candles = requests.get('https://v2.taapi.io/candles',
                               headers={'Authorization':'Bearer '+key},
                               params=dict(exchange='binance', symbol=symbol+'USDT',
                                           timeframe='15m', results=1, backtrack=1),
                               timeout=12, allow_redirects=False)
        candles.raise_for_status()
        candle = candles.json()[-1]
        data['price'] = {'value': candle['close']}
        data['high'] = {'value': candle['high']}
    else:
        payload = dict(secret=key, construct=dict(exchange='binance', symbol=symbol+'/USDT',
                                                  interval='15m', indicators=items))
        response = requests.post('https://api.taapi.io/bulk', json=payload, timeout=12,
                                 allow_redirects=False)
        response.raise_for_status()
        data = {x['id']: x['result'] for x in response.json()['data'] if not x.get('errors')}
    def scalar(v):
        return v[-1] if isinstance(v, list) else v
    directions = {v: str(scalar(data[v]['valueAdvice'])).lower()
                  for v in ('supertrend', 'st2', 'st3')}
    values = [float(scalar(data[n]['value'])) for n in names[1:]]
    if not set(directions.values()) <= {'long', 'short'} or not all(map(math.isfinite, values)):
        raise ValueError()
    try:
        dema = float(scalar(data['dema']['value']))
        if not math.isfinite(dema) or dema <= 0:
            dema = None
    except (KeyError, TypeError, IndexError, ValueError):
        dema = None
    return {v: (direction, *values, dema) for v, direction in directions.items()}


def record(db, symbol, slot, quote, eligible=True, *, require_flip=True):
    direction, rsi, adx, price, high, dema = quote
    if price <= 0 or high < price:
        raise ValueError()
    with db:
        if not db.execute('insert or ignore into samples values (?,?,?,?,?,?,?)',
                          (symbol, slot, *quote[:5])).rowcount:
            return
        trade = db.execute('select opened,entry from trades where symbol=? and closed is null',
                           (symbol,)).fetchone()
        if trade:
            opened, entry = trade
            if slot > opened and high >= entry * 1.01:
                db.execute('update trades set closed=? where symbol=? and opened=?',
                           (slot, symbol, opened))
                return 'TP'
        elif eligible and direction == 'long':
            if require_flip:
                previous = db.execute(
                    'select direction from samples where symbol=? and slot=?',
                    (symbol, slot - 1),
                ).fetchone()
                if previous != ('short',) or dema is None or not price > dema:
                    return
                db.execute('insert into flip_entries values (?,?,?)', (symbol, slot, dema))
            elif rsi < 50 or adx < 20:
                return
            db.execute('insert into trades values (?,?,?,null)', (symbol, slot, price))
            return 'LONG'


def setup(db):
    db.executescript("""
    create table if not exists flip_entries(symbol,slot,dema,primary key(symbol,slot));
    create table if not exists samples(symbol,slot,direction,rsi,adx,price,high,primary key(symbol,slot));
    create table if not exists trades(symbol,opened,entry,closed,primary key(symbol,opened));
    """)


def sheet_rows(db, filtered=False):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Europe/Paris")

    def stamp(slot):
        return datetime.fromtimestamp(slot * 900, tz).strftime("%Y-%m-%d %H:%M")

    rows = [["Sanal giriş (Paris)", "Coin", "Durum", "Giriş USDT", "TP %1 USDT",
             "RSI", "ADX", "Son kapanış", "Son mum kapanışı (Paris)", "TP (Paris)", "TP dakika"]]
    for sym, start, entry, end, rsi, adx, last, slot in db.execute("""
        SELECT t.symbol,t.opened,t.entry,t.closed,s.rsi,s.adx,q.price,q.slot
        FROM trades t LEFT JOIN samples s ON s.symbol=t.symbol AND s.slot=t.opened
        LEFT JOIN samples q ON q.symbol=t.symbol AND q.slot=coalesce(t.closed,
            (SELECT max(slot) FROM samples WHERE symbol=t.symbol))
        ORDER BY t.opened DESC,t.symbol
    """):
        rows.append([stamp(start), sym, "TP" if end else "Açık", entry, round(entry*1.01, 14),
                     round(rsi, 2) if rsi is not None else "",
                     round(adx, 2) if adx is not None else "", last,
                     stamp(slot) if slot else "", stamp(end) if end else "",
                     (end-start)*15 if end else ""])
    if filtered:
        rows[0].extend(["Giriş DEMA 200", "Sinyal"])
        for row, (dema,) in zip(rows[1:], db.execute("""
            SELECT f.dema FROM trades t LEFT JOIN flip_entries f
            ON t.symbol=f.symbol AND t.opened=f.slot ORDER BY t.opened DESC,t.symbol
        """)):
            row.extend([dema or "", "SELL → BUY" if dema else "Eski kural"])
    return rows


def publish(db, log, title):
    try:
        from __main__ import _get_gspread_client, GOOGLE_SHEETS_ID
        from gspread.exceptions import WorksheetNotFound
        client = _get_gspread_client()
        if hasattr(client, "set_timeout"):
            client.set_timeout(12)
        book = client.open_by_key(GOOGLE_SHEETS_ID)
        rows = sheet_rows(db, title in ('ST 2 Sanal', 'ST 3 Sanal'))
        try:
            tab = book.worksheet(title)
        except WorksheetNotFound:
            tab = book.add_worksheet(title=title, rows=max(1000, len(rows)), cols=len(rows[0]))
            tab.freeze(rows=1)
        header = tab.row_values(1)
        if header and header not in (rows[0], rows[0][:11]):
            raise ValueError("unexpected header")
        if len(rows) > tab.row_count:
            tab.resize(rows=len(rows)+500)
        if tab.col_count < len(rows[0]):
            tab.resize(cols=len(rows[0]))
        last_col = 'M' if len(rows[0]) == 13 else 'K'
        tab.update(range_name=f"A1:{last_col}{len(rows)}", values=rows, raw=True)
        log(f"[ST PAPER] {title} Sheets OK trades={len(rows)-1} tab={tab.id}")
    except Exception as exc:
        log(f"[ST PAPER] {title} Sheets error {type(exc).__name__}")


def run(directory, log):
    key = os.getenv('supertrend') or os.getenv('Supertrend')
    if not key:
        log('[ST PAPER] missing key')
        return
    os.makedirs(directory, exist_ok=True)
    trackers = {}
    for variant, title in [('supertrend', 'SuperTrend Sanal'), ('st2', 'ST 2 Sanal'),
                           ('st3', 'ST 3 Sanal')]:
        db = sqlite3.connect(os.path.join(directory, variant + '_paper.sqlite'))
        setup(db)
        trackers[variant] = (db, title)
        publish(db, log, title)
    log('[ST PAPER] ST2/ST3 require consecutive 15m SELL->BUY and close > DEMA200')
    ranks, refresh = [], 0
    while True:
        slot = int(time.time() // 900)
        try:
            if time.time() >= refresh:
                try:
                    r = requests.get('https://api.coingecko.com/api/v3/coins/markets',
                                     params=dict(vs_currency='usd', order='market_cap_desc', per_page=50),
                                     timeout=12)
                    r.raise_for_status()
                    ranks = [x['symbol'].upper() for x in r.json()
                             if 25 <= (x.get('market_cap_rank') or 0) <= 50 and x['symbol'].isascii()
                             and x['symbol'].isalnum() and x['symbol'].lower() != 'usdt']
                    refresh = time.time() + 3600
                except Exception as exc:
                    log(f"[ST PAPER] rank error {type(exc).__name__} {getattr(getattr(exc, 'response', None), 'status_code', '')}")
            opened = [x[0] for db, _ in trackers.values() for x in db.execute('select symbol from trades where closed is null')]
            symbols = list(dict.fromkeys(opened + ranks))
            ok = 0
            for symbol in symbols:
                if int(time.time() // 900) != slot:
                    break
                try:
                    quotes = sample(key, symbol)
                    if int(time.time() // 900) != slot:
                        break
                    for variant, (db, title) in trackers.items():
                        quote = quotes[variant]
                        event = record(db, symbol, slot, quote, symbol in ranks,
                                       require_flip=variant in ('st2', 'st3'))
                        if event or not ok:
                            log(f'[ST PAPER] {title} {symbol} {event or "data OK"} {quote}')
                    ok += 1
                except requests.HTTPError as exc:
                    code = exc.response.status_code
                    log(f'[ST PAPER] {symbol} HTTP {code}')
                    if code in (401,403,429):
                        break
                except Exception as exc:
                    log(f'[ST PAPER] {symbol} {type(exc).__name__}')
                time.sleep(8 if key.strip().startswith("taapi_live_sk_") else 16)
            log(f'[ST PAPER] slot={slot} valid={ok}/{len(symbols)}')
        except Exception as exc:
            log('[ST PAPER] ' + type(exc).__name__)
        for db, title in trackers.values():
            publish(db, log, title)
        time.sleep(max(5, (slot+1)*900 + 12 - time.time()))

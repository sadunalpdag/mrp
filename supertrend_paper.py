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
    key = key.strip()
    if key.startswith('taapi_live_sk_'):
        construct = dict(id='scan', exchange='binance', symbol=symbol+'USDT',
                         timeframe='15m', indicators=items[:3])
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
    direction = str(scalar(data['supertrend']['valueAdvice'])).lower()
    values = [float(scalar(data[n]['value'])) for n in names[1:]]
    if direction not in ('long', 'short') or not all(map(math.isfinite, values)):
        raise ValueError()
    return direction, *values


def record(db, symbol, slot, quote):
    direction, rsi, adx, price, high = quote
    if price <= 0 or high < price:
        raise ValueError()
    with db:
        if not db.execute('insert or ignore into samples values (?,?,?,?,?,?,?)',
                          (symbol, slot, *quote)).rowcount:
            return
        trade = db.execute('select opened,entry from trades where symbol=? and closed is null',
                           (symbol,)).fetchone()
        if trade:
            opened, entry = trade
            if slot > opened and high >= entry * 1.01:
                db.execute('update trades set closed=? where symbol=? and opened=?',
                           (slot, symbol, opened))
                return 'TP'
        elif direction == 'long' and rsi >= 50 and adx >= 20:
            db.execute('insert into trades values (?,?,?,null)', (symbol, slot, price))
            return 'LONG'


def setup(db):
    db.executescript("""
    create table if not exists samples(symbol,slot,direction,rsi,adx,price,high,primary key(symbol,slot));
    create table if not exists trades(symbol,opened,entry,closed,primary key(symbol,opened));
    """)


def sheet_rows(db):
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
    return rows


def publish(db, log):
    try:
        from __main__ import _get_gspread_client, GOOGLE_SHEETS_ID
        from gspread.exceptions import WorksheetNotFound
        client = _get_gspread_client()
        if hasattr(client, "set_timeout"):
            client.set_timeout(12)
        book = client.open_by_key(GOOGLE_SHEETS_ID)
        rows = sheet_rows(db)
        title = "SuperTrend Sanal"
        try:
            tab = book.worksheet(title)
        except WorksheetNotFound:
            tab = book.add_worksheet(title=title, rows=max(1000, len(rows)), cols=11)
            tab.freeze(rows=1)
        header = tab.row_values(1)
        if header and header != rows[0]:
            raise ValueError("unexpected header")
        if len(rows) > tab.row_count:
            tab.resize(rows=len(rows)+500)
        tab.update(range_name="A1:K"+str(len(rows)), values=rows, raw=True)
        log(f"[ST PAPER] Sheets OK trades={len(rows)-1} tab={tab.id}")
    except Exception as exc:
        log(f"[ST PAPER] Sheets error {type(exc).__name__}")


def run(directory, log):
    key = os.getenv('supertrend') or os.getenv('Supertrend')
    if not key:
        log('[ST PAPER] missing key')
        return
    os.makedirs(directory, exist_ok=True)
    db = sqlite3.connect(os.path.join(directory, 'supertrend_paper.sqlite'))
    setup(db)
    publish(db, log)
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
                    log('[ST PAPER] rank error ' + type(exc).__name__)
            opened = [x[0] for x in db.execute('select symbol from trades where closed is null')]
            symbols = list(dict.fromkeys(opened + ranks))
            ok = 0
            for symbol in symbols:
                if int(time.time() // 900) != slot:
                    break
                try:
                    quote = sample(key, symbol)
                    if int(time.time() // 900) != slot:
                        break
                    event = record(db, symbol, slot, quote)
                    ok += 1
                    if event or ok == 1:
                        log(f'[ST PAPER] {symbol} {event or "data OK"} {quote}')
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
        publish(db, log)
        time.sleep(max(5, (slot+1)*900 + 12 - time.time()))

import json
import re
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
import math
import threading
import time
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
from collections import Counter

MAX_COINS = 25
usage = Counter()
STEP = 900000
DAY = 96 * STEP
FAPI = 'https://fapi.binance.com'
MARKETS = 'https://api.coingecko.com/api/v3/coins/markets'
ALIASES = {'shiba-inu': '1000SHIBUSDT', 'pepe': '1000PEPEUSDT',
           'bonk': '1000BONKUSDT', 'floki': '1000FLOKIUSDT',
           'terra-luna': '1000LUNCUSDT', 'bittorrent': '1000BTTCUSDT'}
guard = threading.Lock()
snapshot = {'rows': [], 'coins': [], 'end': 0, 'rank_ts': 0, 'status': 'starting', 'errors': 0}
states = {}
universe = []
rank_ts = 0
retry_at = 0
api_pause_until = 0
rank_source = ''

blocked = {}

def log_failure(endpoint, err):
    now = time.time()
    status = getattr(err, 'code', None)
    headers = getattr(err, 'headers', None) or {}
    retry = headers.get('Retry-After', '')
    delay = 0
    if retry:
        try:
            delay = int(retry) if retry.isdigit() else math.ceil(parsedate_to_datetime(retry).timestamp()-now)
        except (ValueError, TypeError, OverflowError):
            pass
    body = {}
    if isinstance(err, HTTPError):
        try:
            payload = json.loads(err.read(8192))
            if isinstance(payload, dict):
                body = payload
        except Exception:
            pass
        finally:
            err.close()
    msg = str(body.get('msg',body.get('message',body.get('error',''))))
    match = re.search(r'banned until\s+(\d{10,13})',msg,re.I)
    until = int(match[1]) if match else 0
    if until > 10**11:
        until /= 1000
    host = endpoint.split('/')[0]
    if status in (418,429,451) or delay > 0 or until > now:
        floor = 900 if status==418 and delay<=0 and until<=now else 300
        blocked[host] = max(blocked.get(host,0),now+floor,now+delay,until+2)
    # Never log request queries, raw response bodies, credentials or network addresses.
    reason = next((label for token,label in [('banned','ip_banned'),('too many requests','too_many_requests'),
        ('rate limit','rate_limit'),('restricted location','location_restricted'),('invalid symbol','invalid_symbol')]
        if token in msg.lower()),type(err).__name__)
    weight = headers.get('X-MBX-USED-WEIGHT-1M','')
    code = body.get('code')
    print('ST_HTTP',json.dumps(dict(endpoint=endpoint,status=status,code=code if isinstance(code,int) else None,
        reason=reason,weight_1m=int(weight) if weight.isdigit() else None,retry_sec=max(0,delay) or None,
        ban_until_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(until)) if until else None,
        wait_sec=max(0,math.ceil(blocked.get(host,0)-now)),calls=dict(usage))),flush=True)

def get_json(url):
    parts = urlsplit(url)
    if time.time() < blocked.get(parts.hostname,0):
        raise RuntimeError('cooldown')
    usage['klines' if '/klines?' in url else 'exchange' if url.startswith(FAPI) else 'ranking'] += 1
    req = Request(url, headers={'User-Agent': 'MRP-market-supertrend/1.0', 'Accept': 'application/json'})
    try:
        with urlopen(req, timeout=10) as r:
            weight = r.headers.get('X-MBX-USED-WEIGHT-1M') if url.startswith(FAPI) else None
            if weight and weight.isdigit():
                usage['ip_peak_1m'] = max(usage['ip_peak_1m'],int(weight))
            return json.loads(r.read(4_000_000))
    except Exception as err:
        log_failure(parts.hostname+parts.path,err)
        raise

def get_universe():
    global rank_source
    try:
        markets = get_json(MARKETS + '?' + urlencode(dict(vs_currency='usd', order='market_cap_desc', per_page=100, page=1, sparkline='false')))
        if not isinstance(markets,list) or len(markets)<100:
            raise ValueError('Incomplete CoinGecko ranking')
        source = 'CoinGecko'
    except Exception:
        raw = get_json('https://api.coinpaprika.com/v1/tickers?quotes=USD')
        markets = [dict(id=x['name'].lower().replace(' ','-'),name=x['name'],symbol=x['symbol'],market_cap_rank=x['rank']) for x in raw if 1<=x.get('rank',0)<=100]
        source = 'CoinPaprika'
    result = match_universe(markets, get_json(FAPI + '/fapi/v1/exchangeInfo'))
    rank_source = source
    return result

def match_universe(markets, exchange):
    if not isinstance(markets, list) or len(markets) < 100:
        raise ValueError('Incomplete market cap list')
    contracts = {x['symbol']: x for x in exchange['symbols']
                 if x.get('status') == 'TRADING' and x.get('contractType') == 'PERPETUAL' and x.get('quoteAsset') == 'USDT'}
    counts = Counter(x['symbol'].upper() for x in markets)
    result = []
    used = set()
    for c in markets:
        rank = c.get('market_cap_rank')
        if not isinstance(rank, int) or not 1 <= rank <= 100:
            continue
        base = c['symbol'].upper()
        if counts[base] != 1:
            continue
        normal = base + 'USDT'
        symbol = normal if normal in contracts and contracts[normal]['baseAsset'] == base else ALIASES.get(c['id'])
        if symbol in contracts and symbol not in used:
            result.append({'rank': rank, 'symbol': symbol, 'name': c['name']})
            used.add(symbol)
    if not result:
        raise ValueError('No matching perpetual contracts')
    return sorted(result, key=lambda x: x['rank'])[:MAX_COINS]

def fetch_bars(symbol, end, n):
    return get_json(FAPI + '/fapi/v1/klines?' + urlencode(dict(symbol=symbol, interval='15m', limit=n, endTime=end-1)))

def calculate(bars, end, previous=None):
    if not isinstance(bars, list) or not bars:
        raise ValueError('Empty candles')
    if previous is None and len(bars) < 120:
        raise ValueError('Insufficient warmup')
    st = dict(previous) if previous else dict(end=0, atr=0.0, n=0, prev=None, lo=None, hi=None, side=None, events=[])
    events = [e for e in st['events'] if e['time'] > end-DAY]
    for i, b in enumerate(bars):
        t = int(b[0])
        if t != end-(len(bars)-i)*STEP or int(b[6]) != t+STEP-1 or (st['end'] and t != st['end']):
            raise ValueError('Non-contiguous or open candle')
        h,l,c = map(float,b[2:5])
        if not all(map(math.isfinite,(h,l,c))) or not 0 < l <= c <= h:
            raise ValueError('Invalid OHLC')
        prev = st['prev']
        tr = h-l if prev is None else max(h-l, abs(h-prev), abs(l-prev))
        st['n'] += 1
        st['atr'] = st['atr'] + tr/10 if st['n'] <= 10 else (9*st['atr'] + tr)/10
        if st['n'] >= 10:
            lo,hi = (h+l)/2-3*st['atr'], (h+l)/2+3*st['atr']
            old = st['side']
            if old is None:
                side = 'SELL'
            else:
                # Pine Supertrend carries bands forward, then tests the current close against the active band.
                if lo <= st['lo'] and prev >= st['lo']:
                    lo = st['lo']
                if hi >= st['hi'] and prev <= st['hi']:
                    hi = st['hi']
                side = ('BUY' if c > hi else 'SELL') if old == 'SELL' else ('SELL' if c < lo else 'BUY')
                if old != side and t+STEP > end-DAY and st['n'] >= 30:
                    events.append({'time': t+STEP, 'from': old, 'to': side})
            st.update(lo=lo, hi=hi, side=side)
        st.update(prev=c,end=t+STEP)
    st['events'] = events
    return st

def update_coin(symbol, end):
    prev = states.get(symbol)
    if prev and prev['end'] == end:
        return
    n = (end-prev['end'])//STEP if prev else 0
    if prev and 0 < n <= 96:
        rows = fetch_bars(symbol,end,n)
        if len(rows) != n:
            raise ValueError('Missing closed candles')
        states[symbol] = calculate(rows,end,prev)
    else:
        states[symbol] = calculate(fetch_bars(symbol,end,499),end)

def data():
    with guard:
        return json.dumps(snapshot,ensure_ascii=False).encode()

def cycle():
    global universe, rank_ts, retry_at, snapshot, api_pause_until
    usage.clear()
    now = time.time()
    end = (int((now-8)*1000)//STEP)*STEP
    if now < max(api_pause_until,blocked.get('fapi.binance.com',0)):
        return
    if not universe or now-rank_ts >= 3600:
        if now >= retry_at:
            try:
                universe = get_universe()
                rank_ts = int(now)
                states_keys = set(x['symbol'] for x in universe)
                for symbol in list(states):
                    if symbol not in states_keys:
                        del states[symbol]
            except Exception as err:
                retry_at = now+300
                print('supertrend ranking:',type(err).__name__,getattr(err,'code',''),flush=True)
    if not universe or time.time() < blocked.get('fapi.binance.com',0):
        if universe:
            return
        with guard:
            snapshot = dict(rows=[],coins=[],end=0,rank_ts=0,status='ranking_unavailable',errors=0)
        return
    if snapshot.get('end') == end and snapshot.get('errors') == 0 and snapshot.get('rank_ts') == rank_ts:
        return
    coins,events,errors = [],[],0
    paused = False
    for coin in universe:
        s = coin['symbol']
        try:
            if paused:
                raise ValueError('API pause')
            update_coin(s,end)
        except HTTPError as err:
            errors += 1
            print('supertrend candles:',s,err.code,flush=True)
            if err.code in (418,429,451):
                paused = True
                api_pause_until = blocked.get('fapi.binance.com',time.time()+300)
        except Exception as err:
            errors += 1
            print('supertrend candles:',s,type(err).__name__,flush=True)
        finally:
            time.sleep(.2)
        st = states.get(s)
        coins.append(dict(**coin,side=st['side'] if st and st['end']==end else None))
        if st:
            events.extend(dict(rank=coin['rank'],symbol=s,**e) for e in st['events'] if e['time']>end-DAY)
    with guard:
        snapshot=dict(rows=sorted(events,key=lambda e:(-e['time'],e['rank'])),coins=coins,end=end,rank_ts=rank_ts,rank_source=rank_source,status='partial' if errors else 'ok',errors=errors)
    print('ST_REST',dict(usage),'errors',errors,flush=True)
    print('supertrend scan:',len(coins),'contracts;',errors,'errors;',len(events),'changes',flush=True)

def run():
    # Respect the previous scan's pending cooldown across this rollout.
    while time.time() < 1797795026:
        time.sleep(2)
    while True:
        try:
            cycle()
        except Exception as err:
            print('supertrend cycle:',type(err).__name__,flush=True)
        time.sleep(90)

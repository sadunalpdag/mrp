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
FRAME, INTERVAL, STEP = '15m', '15', 900000
leader = None
DAY = 96 * STEP
import socket, ssl, os, base64, hashlib, select, struct, random
API = 'https://api.bybit.com/v5/market/'
WS_HOST = 'stream.bybit.com'
REFRESH = 7 * 86400
MARKETS = 'https://api.coingecko.com/api/v3/coins/markets'
ALIASES = {'shiba-inu': '1000SHIBUSDT', 'pepe': '1000PEPEUSDT',
           'bonk': '1000BONKUSDT', 'floki': '1000FLOKIUSDT',
           'terra-luna': '1000LUNCUSDT', 'bittorrent': '1000BTTCUSDT'}
guard = threading.Lock()
snapshot = {'rows': [], 'coins': [], 'end': 0, 'rank_ts': 0, 'status': 'starting', 'errors': 0}
states = {}
universe = []
rank_ts = 0
rank_source = ''

blocked = {}
bybit_gate = {'lock': threading.Lock(), 'next': 0.0}
BYBIT_GAP = 0.55

def shared_blocks():
    return leader.blocked if leader is not None else blocked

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
    if status in (403,418,429,451) or delay > 0 or until > now:
        floor = 900 if status==418 and delay<=0 and until<=now else 610
        shared_blocks()[host] = max(shared_blocks().get(host,0),now+floor,now+delay,until+2)
    # Never log request queries, raw response bodies, credentials or network addresses.
    reason = next((label for token,label in [('banned','ip_banned'),('too many requests','too_many_requests'),
        ('rate limit','rate_limit'),('restricted location','location_restricted'),('invalid symbol','invalid_symbol')]
        if token in msg.lower()),type(err).__name__)
    code = body.get('code')
    print('ST_HTTP',json.dumps(dict(endpoint=endpoint,status=status,code=code if isinstance(code,int) else None,
        reason=reason,retry_sec=max(0,delay) or None,
        ban_until_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(until)) if until else None,
        wait_sec=max(0,math.ceil(shared_blocks().get(host,0)-now)),calls=dict(usage))),flush=True)

def get_json(url):
    if not url.startswith(API):
        return _request_json(url)
    gate = leader.bybit_gate if leader is not None else bybit_gate
    # Hold through response so rate limits apply before the next request starts.
    with gate['lock']:
        delay = gate['next'] - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        gate['next'] = time.monotonic() + BYBIT_GAP
        return _request_json(url)

def _request_json(url):
    parts = urlsplit(url)
    if time.time() < shared_blocks().get(parts.hostname,0):
        raise RuntimeError('cooldown')
    usage['klines' if '/kline?' in url else 'exchange' if url.startswith(API) else 'ranking'] += 1
    req = Request(url, headers={'User-Agent': 'MRP-market-supertrend/1.0', 'Accept': 'application/json'})
    try:
        with urlopen(req, timeout=10) as r:
            result = json.loads(r.read(8_000_000))
            if url.startswith(API) and result.get('retCode') != 0:
                code = result.get('retCode')
                if code in (10006,10009,10018,10024):
                    shared_blocks()[parts.hostname] = time.time()+610
                print('ST_BYBIT_ERROR',FRAME,parts.path,code,flush=True)
                raise ValueError('Bybit response')
            return result
    except Exception as err:
        log_failure(parts.hostname+parts.path,err)
        raise


def ranked():
    try:
        raw = get_json('https://api.coinpaprika.com/v1/tickers?quotes=USD')
        markets = [dict(id=x['name'].lower().replace(' ','-'),name=x['name'],symbol=x['symbol'],market_cap_rank=x['rank']) for x in raw if isinstance(x.get('rank'),int) and 1<=x['rank']<=100]
        if len(markets)<100:
            raise ValueError('Incomplete ranking')
        return markets,'CoinPaprika'
    except Exception:
        return get_json(MARKETS+'?'+urlencode(dict(vs_currency='usd',order='market_cap_desc',per_page=100,page=1,sparkline='false'))),'CoinGecko'

def get_universe():
    try:
        markets, source = ranked()
    except Exception:
        raw = get_json('https://api.coinlore.net/api/tickers/?start=0&limit=100')['data']
        markets = [dict(id=x['nameid'],name=x['name'],symbol=x['symbol'],market_cap_rank=int(x['rank'])) for x in raw]
        source = 'CoinLore'
    if sorted(x['market_cap_rank'] for x in markets) != list(range(1,101)):
        raise ValueError('Invalid rankings')
    contracts = []
    cursor = ''
    for _ in range(10):
        page = get_json(API+'instruments-info?'+urlencode(dict(category='linear',limit=1000,cursor=cursor)))['result']
        contracts.extend(page['list'])
        cursor = page.get('nextPageCursor')
        if not cursor:
            coins = match_universe(markets,dict(symbols=contracts))
            if len(coins)!=MAX_COINS:
                raise ValueError('Incomplete selection')
            print('ST_LIST',source,json.dumps([[c['rank'],c['symbol']] for c in coins]),flush=True)
            return coins,source
    raise ValueError('Incomplete instruments')

def match_universe(markets, exchange):
    if not isinstance(markets, list) or len(markets) < 100:
        raise ValueError('Incomplete market cap list')
    contracts = {x['symbol']: x for x in exchange['symbols']
                 if x.get('status') == 'Trading' and x.get('contractType') == 'LinearPerpetual' and x.get('quoteCoin') == 'USDT'}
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
        symbol = normal if normal in contracts and contracts[normal]['baseCoin'] == base else ALIASES.get(c['id'])
        if symbol not in contracts and '1000'+normal in contracts:
            symbol = '1000'+normal
        if symbol in contracts and symbol not in used:
            result.append({'rank': rank, 'symbol': symbol, 'name': c['name']})
            used.add(symbol)
    if not result:
        raise ValueError('No matching perpetual contracts')
    return sorted(result, key=lambda x: x['rank'])[:MAX_COINS]


def fetch_bars(symbol,end,n):
    payload=get_json(API+'kline?'+urlencode(dict(category='linear',symbol=symbol,interval=INTERVAL,end=end-1,limit=n)))
    if payload['result']['symbol']!=symbol:
        raise ValueError('Symbol mismatch')
    return [[int(b[0]),b[1],b[2],b[3],b[4],b[5],int(b[0])+STEP-1]
            for b in reversed(payload['result']['list']) if int(b[0])+STEP<=end]

def calculate(bars, end, previous=None):
    if not isinstance(bars, list) or not bars:
        raise ValueError('Empty candles')
    if previous is None and len(bars) < 120:
        raise ValueError('Insufficient warmup')
    st = dict(previous) if previous else dict(end=0, atr=0.0, n=0, prev=None, lo=None, hi=None, side=None, events=[])
    events = [e for e in st['events'] if e['time'] > end-DAY]
    ma_events = [e for e in st.get('ma_events',[]) if e['time'] > end-DAY]
    paper_bars = list(st.get('paper_bars',[]))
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
        ema=st.get('ema',c)
        st['ema']=ema+(c-ema)*2/101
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
            ml,mh=st['ema']-.5*st['atr'],st['ema']+.5*st['atr']
            old_ma=st.get('ma_side','BUY')
            new_ma=old_ma
            if st.get('ma_lo') is not None:
                if old_ma=='SELL' and c>st['ma_hi']: new_ma='BUY'
                elif old_ma=='BUY' and c<st['ma_lo']: new_ma='SELL'
                if prev>st['ma_lo']: ml=max(ml,st['ma_lo'])
                if prev<st['ma_hi']: mh=min(mh,st['ma_hi'])
            if new_ma!=old_ma and st['n']>=200 and t+STEP>end-DAY:
                ma_events.append(dict(time=t+STEP,from_side=old_ma,to=new_ma,price=c))
            st.update(ma_side=new_ma,ma_lo=ml,ma_hi=mh)
        if FRAME=='15m':
            paper_bars.append([t,h,l,c])
        st.update(prev=c,end=t+STEP)
    st['events'] = events
    st['ma_events']=ma_events
    st['paper_bars']=paper_bars[-300:]  # 75h native candles for paper follow-up; no new market requests
    return st

def update_coin(symbol, end):
    prev = states.get(symbol)
    if prev and prev['end'] >= end:
        return
    n = (end-prev['end'])//STEP if prev else 0
    if prev and 0 < n <= 96:
        rows = fetch_bars(symbol,end,n)
        if len(rows) != n:
            raise ValueError('Missing closed candles')
        states[symbol] = calculate(rows,end,prev)
    else:
        states[symbol] = calculate(fetch_bars(symbol,end,500),end)

def data():
    with guard:
        return json.dumps(snapshot,ensure_ascii=False).encode()


# Public TLS WebSocket. No extensions negotiated, bounded incoming messages.
def send(sock,payload,op=1):
    raw=json.dumps(payload).encode() if op==1 else payload
    mask=os.urandom(4)
    size=len(raw)
    length=bytes([128+size]) if size<126 else b'\xfe'+struct.pack('!H',size)
    sock.sendall(bytes([128+op])+length+mask+bytes(v^mask[i%4] for i,v in enumerate(raw)))

def exact(sock,n):
    buf=bytearray()
    while len(buf)<n:
        part=sock.recv(n-len(buf))
        if not part:
            raise ConnectionError('EOF')
        buf.extend(part)
    return bytes(buf)

def handshake(sock):
    key=base64.b64encode(os.urandom(16)).decode()
    sock.sendall(('GET /v5/public/linear HTTP/1.1\r\nHost: '+WS_HOST+'\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: '+key+'\r\nSec-WebSocket-Version: 13\r\n\r\n').encode())
    header=bytearray()
    while not header.endswith(b'\r\n\r\n'):
        if len(header)>16384:
            raise ValueError('Header too large')
        header.extend(exact(sock,1))
    lines=header.decode('latin1').split('\r\n')
    fields={k.lower():v.strip() for k,v in (l.split(':',1) for l in lines if ':' in l)}
    accept=base64.b64encode(hashlib.sha1((key+'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()).decode()
    if lines[0].split()[1]!='101' or fields.get('sec-websocket-accept')!=accept or fields.get('upgrade','').lower()!='websocket':
        print('ST_WS handshake rejected',lines[0].split()[1][:3],flush=True)
        raise ConnectionError('Handshake')

def receive(sock):
    message=bytearray()
    while True:
        a,b=exact(sock,2)
        op=a&15
        if a&112 or b&128:
            raise ValueError('Invalid frame')
        n=b if b<126 else int.from_bytes(exact(sock,2 if b==126 else 8),'big')
        if len(message)+n>1048576:
            raise ValueError('Frame too large')
        data=exact(sock,n)
        if op==8:
            raise ConnectionError('Close')
        if op==9:
            send(sock,data,10)
            if not message:
                return {}
            continue
        if op==10:
            if not message:
                return {}
            continue
        if op not in (0,1):
            raise ValueError('Not text')
        message.extend(data)
        if a&128:
            return json.loads(message)

def boundary():
    return int(time.time()*1000)//STEP*STEP

def publish(connected):
    global snapshot
    end=boundary()
    coins,events,ma_events=[],[],[]
    paper_bars={}
    for coin in universe:
        s=coin['symbol']
        st=states.get(s)
        coins.append(dict(**coin,side=st['side'] if st and st['end']==end else None,ma=st.get('ma_side') if st and st['end']==end else None,price=st.get('prev') if st and st['end']==end else None))
        if st:
            events.extend(dict(rank=coin['rank'],symbol=s,**e) for e in st['events'] if e['time']>end-DAY)
            ma_events.extend(dict(rank=coin['rank'],symbol=s,**e) for e in st.get('ma_events',[]) if e['time']>end-DAY)
            if FRAME=='15m': paper_bars[s]=st.get('paper_bars',[])
    errors=sum(c['side'] is None for c in coins)
    state='ranking_unavailable' if not coins else 'ok' if connected and not errors else 'partial'
    with guard:
        snapshot=dict(rows=sorted(events,key=lambda e:(-e['time'],e['rank'])),coins=coins,end=end if coins else 0,
            ma_rows=ma_events, paper_bars=paper_bars, tf=FRAME,rank_ts=rank_ts,rank_source=rank_source,status=state,errors=errors,ws=connected,source='Bybit')

def repair(target):
    for coin in universe:
        symbol=coin['symbol']
        if states.get(symbol,{}).get('end',0)>=target:
            continue
        if shared_blocks().get('api.bybit.com',0)>time.time():
            break
        try:
            update_coin(symbol,target)
        except Exception as err:
            print('ST_REPAIR',FRAME,symbol,type(err).__name__,flush=True)
        time.sleep(.22)
    if usage:
        print('ST_REST Bybit',FRAME,dict(usage),'ready',sum(states.get(c['symbol'],{}).get('end',0)>=target for c in universe),'of',len(universe),rank_source,flush=True)
        usage.clear()

def apply_message(msg,symbols):
    topic=msg.get('topic','')
    if not topic.startswith(f'kline.{INTERVAL}.'):
        return False
    s=topic.split('.',2)[2]
    if s not in symbols:
        return False
    changed=False
    for b in msg.get('data',[]):
        if b.get('confirm') is not True:
            continue
        t=int(b['start'])
        st=states.get(s)
        if not st or st['end']!=t or int(b['end'])!=t+STEP-1:
            continue
        candle=[t,b['open'],b['high'],b['low'],b['close'],b['volume'],int(b['end'])]
        states[s]=calculate([candle],t+STEP,st)
        changed=True
    return changed

def listen(sock,subscribed_list):
    handshake(sock)
    symbols={c['symbol'] for c in universe}
    send(sock,dict(op='subscribe',args=[f'kline.{INTERVAL}.'+s for s in sorted(symbols)]))
    last=ping=started=time.monotonic()
    ready=False
    seen=set()
    next_repair=0
    published=boundary()
    while active_list()==subscribed_list:
        now=time.monotonic()
        if now-last>55 or (not ready and now-started>20):
            raise TimeoutError('No feed')
        if now-ping>=18:
            send(sock,dict(op='ping'))
            ping=now
        end=boundary()
        if end!=published:
            publish(ready)
            published=end
        if ready and time.time()>=next_repair and time.time()*1000-end>35000:
            missing=[s for s in symbols if states.get(s,{}).get('end',0)<end]
            if missing:
                repair(end)
                publish(ready)
            next_repair=time.time()+90
        if not sock.pending() and not select.select([sock],[],[],2)[0]:
            continue
        msg=receive(sock)
        last=time.monotonic()
        if msg.get('op')=='subscribe':
            if msg.get('success') is not True:
                raise ValueError('Subscription rejected')
            ready=True
            publish(True)
            print('ST_WS Bybit subscribed',FRAME,len(symbols),flush=True)
        if msg.get('topic','').startswith(f'kline.{INTERVAL}.'):
            symbol=msg['topic'].split('.',2)[2]
            if symbol in symbols and symbol not in seen:
                seen.add(symbol)
                if len(seen) in (1,len(symbols)):
                    print('ST_WS Bybit streaming',FRAME,len(seen),'of',len(symbols),flush=True)
        if apply_message(msg,symbols):
            publish(ready)
            if not snapshot['errors']:
                print('ST_WS closed',FRAME,len(symbols),snapshot['end'],'changes',len(snapshot['rows']),flush=True)

SEED = [[1, "BTCUSDT"], [2, "ETHUSDT"], [4, "USDCUSDT"], [5, "BNBUSDT"], [6, "XRPUSDT"], [7, "SOLUSDT"], [8, "TRXUSDT"], [9, "HYPEUSDT"], [10, "USDEUSDT"], [12, "ZECUSDT"], [13, "XMRUSDT"], [19, "LINKUSDT"], [21, "ADAUSDT"], [22, "XLMUSDT"], [23, "BCHUSDT"], [24, "LTCUSDT"], [25, "NEARUSDT"], [26, "UNIUSDT"], [27, "AVAXUSDT"], [28, "SUIUSDT"], [30, "HBARUSDT"], [33, "TAOUSDT"], [34, "OKBUSDT"], [35, "1000PEPEUSDT"], [37, "JSTUSDT"]]

def validate(rows):
    if len(rows)!=25 or len({s for r,s in rows})!=25 or len({r for r,s in rows})!=25:
        raise ValueError('Duplicate or missing coin')
    if not all(type(r)==int and 1<=r<=100 and re.fullmatch('[A-Z0-9]{1,30}USDT',s) for r,s in rows):
        raise ValueError('Invalid contract')
    return sorted(rows)

CACHE=os.path.join(os.environ.get('ST_DATA_DIR','/tmp'),'mrp-st25.json')
def read_fixed():
    try:
        with open(CACHE) as f:
            return validate(json.load(f))
    except Exception:
        return validate(SEED)

def save_fixed(rows):
    with open(CACHE+'.tmp','w') as f:
        json.dump(validate(rows),f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(CACHE+'.tmp',CACHE)

def weekly_check(active):
    global current_list
    # Monday 07:00 UTC, independent of the four live feeds
    while True:
        now=time.time()
        due=now-now%86400-time.gmtime(now).tm_wday*86400+7*3600
        if due<=now:
            due+=REFRESH
        time.sleep(max(0,due-time.time()))
        try:
            coins,source=get_universe()
            rows=validate([[c['rank'],c['symbol']] for c in coins])
            if {s for r,s in active} != {s for r,s in rows}:
                save_fixed(rows)
                current_list=rows
                print('ST_WEEKLY_CHANGE',json.dumps(dict(old=active,new=rows,source=source)),flush=True)
                active=rows
            else:
                print('ST_WEEKLY_SAME',source,flush=True)
        except Exception as err:
            print('ST_WEEKLY_KEEP',type(err).__name__,flush=True)

current_list=read_fixed()
def active_list():
    return leader.current_list if leader is not None else current_list

def run():
    global universe,rank_ts,rank_source
    active=None
    if leader is None:
        threading.Thread(target=weekly_check,args=(current_list,),daemon=True).start()
    backoff=5
    while True:
        subscribed_list=active_list()
        if active!=subscribed_list:
            active=subscribed_list
            universe=[dict(rank=r,symbol=s,name=s[:-4]) for r,s in active]
            for sym in set(states)-{s for r,s in active}:
                del states[sym]
            rank_source='Sabit 25'
            rank_ts=int(time.time())
        started=time.monotonic()
        try:
            repair(boundary())
            publish(False)
            with socket.create_connection((WS_HOST,443),timeout=12) as raw:
                with ssl.create_default_context().wrap_socket(raw,server_hostname=WS_HOST) as sock:
                    listen(sock,subscribed_list)
            backoff=5
        except Exception as err:
            publish(False)
            print('ST_WS offline',FRAME,type(err).__name__,flush=True)
            if time.monotonic()-started>120:
                backoff=5
            time.sleep(backoff+random.random()*3)
            backoff=min(300,backoff*2)

import csv, io, json, os, time, threading, re
from urllib.request import urlopen
from urllib.parse import urlencode, urlsplit, parse_qs
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import supertrend, waves, performance, ai_predict, elliott_stocks
import importlib.util

scanners = {'/supertrend': supertrend}
for frame, interval, seconds in [('1h','60',3600), ('4h','240',14400), ('1d','D',86400)]:
    # Independent candle caches and sockets with a single market-cap ranking.
    spec = importlib.util.spec_from_file_location('st_'+frame, supertrend.__file__)
    scanner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scanner)
    scanner.FRAME, scanner.INTERVAL, scanner.STEP = frame, interval, seconds*1000
    scanner.leader = supertrend
    scanners['/supertrend/'+frame] = scanner

lock=threading.Lock()
expires=0
cache=None
def read_rows():
    args=urlencode(dict(tqx='out:csv',sheet='BULL_PATTERNS_LEARNING',range='A1:AS101',headers='1'))
    url='https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args
    with urlopen(url,timeout=15) as result:
        raw=result.read(2000000).decode('utf-8-sig')
    rows=csv.reader(io.StringIO(raw))
    cols=[1,2,3,4,11,10,18,19,44]
    header=next(rows)
    names=['Coin','Pattern','TF','First UTC','Paper entry','TP 1% target','BTC SuperTrend 15m (ilk sinyal)','BTC ST MA 15m (ilk sinyal)','BTC sanal yön']
    if [header[i].strip() for i in cols]!=names: raise ValueError()
    clean=[]
    for row in rows:
        if len(row)<5 or not row[1]: continue
        vals=[row[i].strip() if i<len(row) else '' for i in cols]
        if not re.fullmatch(r'[^\W_]{2,30}',vals[0]) or not re.match(r'^\d{4}-\d\d-\d\d[T ]\d\d:\d\d',vals[3]): continue
        vals[3]=vals[3][:16].replace('T',' ')
        clean.append([v[:55] or '—' for v in vals])
    if not clean: raise ValueError()
    return json.dumps(dict(rows=sorted(clean,key=lambda r:r[3],reverse=True)[:100],ts=int(time.time())),ensure_ascii=False).encode()

daily_cache=None
daily_until=0
def read_daily():
    args=urlencode(dict(tqx='out:csv',sheet='Günlük Performans',range='A1:U31',headers='1'))
    url='https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args
    with urlopen(url,timeout=15) as result:
        rows=csv.reader(io.StringIO(result.read(250000).decode('utf-8-sig')))
    header=next(rows)
    if header[0]!='Tarih (Paris)' or header[3]!='Son gözlenen sermaye USDT' or header[14]!='Gerçek dolan giriş': raise ValueError()
    clean=[]
    counts={}
    for row in rows:
        if not row or not re.fullmatch(r'\d{4}-\d\d-\d\d',row[0]): continue
        if len(header)>20 and header[20]=='Günlük döngü' and len(row)>20 and row[20].isdigit():
            counts[row[0]]=int(row[20])
        row=(row+['']*19)[:19]
        clean.append([v.strip()[:48] or '—' for v in row])
    if not clean: raise ValueError()
    cycle={}
    try:
        args=urlencode(dict(tqx='out:csv',sheet='BOT_STATUS',range='D16:E22',headers='1'))
        with urlopen('https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args,timeout=12) as result:
            labels=dict(csv.reader(io.StringIO(result.read(16000).decode('utf-8-sig'))))
        target=labels['Takip edilen hedef'].replace(' USDT','').replace(',','.')
        total=labels['Tamamlanan dongu']
        pct=labels['Bir sonraki hedef artis orani']
        if total.isdigit() and re.fullmatch(r'\d+(\.\d+)?',target) and re.fullmatch(r'%[0-9.,]+',pct):
            cycle=dict(total=int(total),target=float(target),pct=pct)
    except Exception as err:
        print('ST_CYCLE',type(err).__name__,flush=True)
    return json.dumps(dict(rows=sorted(clean,reverse=True),counts=counts,cycle=cycle,ts=int(time.time())),ensure_ascii=False).encode()

direction_lock=threading.Lock()
direction_cache=None
direction_until=0
def read_direction():
    args=urlencode(dict(tqx='out:csv',sheet='BTCUSDT 15 dk',range='A1:AD2',headers='1'))
    url='https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args
    with urlopen(url,timeout=15) as result:
        rows=csv.reader(io.StringIO(result.read(30000).decode('utf-8-sig')))
    header=next(rows)
    if header[0].strip()!='Kapanış (TSİ)' or header[29].strip()!='Sanal yön':
        raise ValueError('Unexpected direction header')
    row=next(rows)
    ts,side=row[0].strip(),row[29].strip()
    if not re.fullmatch(r'\d{4}-\d\d-\d\d \d\d:\d\d',ts) or side not in ('Bekle','Yukarı','Aşağı'):
        raise ValueError('Invalid direction')
    return json.dumps(dict(time=ts,direction=side),ensure_ascii=False).encode()


closed_lock=threading.Lock()
closed_cache=None
closed_until=0
def read_closed():
    from datetime import datetime, timezone, timedelta
    args=urlencode(dict(tqx='out:csv',sheet='Kapanan İşlemler',range='B1:R',headers='1'))
    url='https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args
    with urlopen(url,timeout=18) as result:
        raw=result.read(4_000_001)
    if len(raw)>4_000_000: raise ValueError('Oversize')
    rows=csv.reader(io.StringIO(raw.decode('utf-8-sig')))
    header=next(rows)
    if [header[i].strip() for i in (0,1,7,16)]!=['Coin','Strateji','Kapanış (Paris)','İşlem durumu']:
        raise ValueError('Header')
    def stamp(v):
        dt=datetime.fromisoformat(v)
        if dt.tzinfo is None: raise ValueError('No timezone')
        return dt.astimezone(timezone(timedelta(hours=3))).strftime('%Y-%m-%d %H:%M:%S')
    clean=[]
    for row in rows:
        if len(row)<17 or not row[16].strip().startswith('KAPANDI') or not row[7]: continue
        if not re.fullmatch(r'[^\W_]{1,30}USDT',row[0]): continue
        try:
            end=stamp(row[7])
            start=stamp(row[6]) if row[6] else '—'
        except ValueError: continue
        def number(i):
            return row[i] if re.fullmatch(r'\d{1,12}([,.]\d{1,16})?',row[i]) else '—'
        clean.append([row[0],end,row[1][:42] or '—',row[2][:8] or '—',row[5][:55] or '—',start,number(8),number(10),number(13)])
    if not clean: raise ValueError('No confirmed closes')
    return json.dumps(dict(rows=sorted(clean,key=lambda r:r[1],reverse=True)[:100],ts=int(time.time())),ensure_ascii=False).encode()

# Public metrics only; the research archive, raw prompts and API key remain private.
AI_HEADER=["pair","tf","model","slots","available","signals","direction_hit","direction_n",
          "fib_hit","fib_n","invalid","ambiguous","tp8","n8","tp24","n24","tp48","n48",
          "tp72","n72","worst_mae","paired_hit","paired_n","latest_wave","latest_side",
          "latest_target","latest_stop","latest_utc","study_start","study_end","updated",
          "requests_today","tokens_today","api_model","prompt_version","gap_n"]
def read_elliott_ai_sheet():
    args=urlencode(dict(tqx='out:json',sheet='Elliott AI Compare',range='A1:AJ49',headers='1'))
    url='https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args
    with urlopen(url,timeout=15) as r:
        raw=r.read(200001).decode('utf-8')
    if len(raw)>200000: raise ValueError("oversize")
    prefix='google.visualization.Query.setResponse('
    if prefix not in raw: raise ValueError('missing gviz response')
    start=raw.index(prefix)+len(prefix)
    obj=json.loads(raw[start:raw.rindex(')')])
    if obj.get('status')!='ok': raise ValueError("sheet unavailable")
    tab=obj['table']
    if [c.get('label') for c in tab['cols']]!=AI_HEADER: raise ValueError("header")
    records=[]
    for row in tab['rows']:
        cells=[c.get('v') if c else None for c in row['c']]
        if not any(c is not None for c in cells):continue
        d=dict(zip(AI_HEADER,cells))
        if d.get('pair') not in ('BTCUSDT','ETHUSDT') or d.get('tf') not in ('15m','1h','4h','1d') or d.get('model') not in ('V2','Gemini','Hybrid','V2 New','Gemini Lite','Hybrid V2'):
            raise ValueError("invalid category")
        records.append(d)
    keys={(d['pair'],d['tf'],d['model']) for d in records}
    legacy={(p,f,m) for p in ('BTCUSDT','ETHUSDT') for f in ('15m','1h','4h','1d') for m in ('V2','Gemini','Hybrid')}
    revised={(p,f,m) for p in ('BTCUSDT','ETHUSDT') for f in ('15m','1h','4h','1d') for m in ('V2 New','Gemini Lite','Hybrid V2')}
    if len(records)!=len(keys) or keys not in (legacy,legacy|revised):
        raise ValueError("incomplete report")
    return {"rows":records,"updated":max(d["updated"] for d in records),"status":"ok"}

# The research producer is independent of this HTTP service. Never invent
# historical counts when its public spreadsheet has not been published.
def elliott_ai_unavailable(reason):
    now=int(time.time())
    try:
        snapshot=json.loads(waves.data())
    except (ValueError, TypeError):
        snapshot={}
    rows=[]
    for pair in ('BTCUSDT','ETHUSDT'):
        for tf,step in (('15m',900),('1h',3600),('4h',14400),('1d',86400)):
            series=snapshot.get(pair,{}).get(tf,{})
            study=series.get('comparison_v2',{})
            asof=study.get('asof')
            f=study.get('active') or {}
            # Display only a genuinely current, open V2 comparison forecast.
            valid=(asof==series.get('end') and isinstance(asof,int)
                   and 0<=now-asof<step+180
                   and f.get('result')=='open' and f.get('side') in (-1,1)
                   and all(isinstance(x,(int,float)) and not isinstance(x,bool)
                           and 0<x<float('inf') for x in (series.get('price'),f.get('target'),f.get('stop'))))
            if valid:
                valid=f['side']*(f['target']-series['price'])>0 and f['side']*(series['price']-f['stop'])>0
            for model in ('V2','Gemini','Hybrid'):
                d=dict.fromkeys(AI_HEADER)
                d.update(pair=pair,tf=tf,model=model,study_start=waves.AI_START,
                         study_end=waves.AI_END,updated=now,requests_today='—',
                         tokens_today=0,api_model='karşılaştırma kaynağı yok; geçmiş metrikler mevcut değil',
                         prompt_version='elliott-ai-v1')
                if model=='V2' and valid:
                    d.update(latest_wave=f.get('wave'),latest_side=f['side'],
                             latest_target=f['target'],latest_stop=f['stop'],latest_utc=asof)
                rows.append(d)
    return {'rows':rows,'updated':now,'status':'unavailable','reason':reason,
            'metrics_available':False,'v2_source':'current comparison snapshot only'}

def read_elliott_ai():
    try:
        return read_elliott_ai_sheet()
    except Exception as exc:
        # Only log a controlled validation reason; no raw sheet content or URL.
        reasons={'oversize','missing gviz response','sheet unavailable','header',
                 'invalid category','incomplete report'}
        reason=str(exc) if isinstance(exc,ValueError) and str(exc) in reasons else type(exc).__name__
        print('ELLIOTT_AI_SOURCE',reason,flush=True)
        return elliott_ai_unavailable(reason)

predict_lock=threading.Lock()
predict_cache=None
predict_until=0
performance_lock=threading.Lock()
performance_cache={}
bull_query_lock=threading.Lock()


# Only public aggregate market data, not raw research or credentials.
LIQ_HEADER=["pair","minutes","asof","covered","long_usdt_est","short_usdt_est",
            "long_count","short_count","mark","price_change_pct","oi","oi_change_pct","funding_pct"]
liq_lock=threading.Lock()
liq_cache=None
liq_until=0
def read_liquidation():
    import math
    args=urlencode(dict(tqx='out:json',sheet='Liquidation V1',range='A1:M11',headers='1'))
    url='https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args
    with urlopen(url,timeout=12) as response:
        raw=response.read(30001).decode('utf-8')
    if len(raw)>30000: raise ValueError("oversize")
    prefix='google.visualization.Query.setResponse('
    if prefix not in raw: raise ValueError("missing response")
    obj=json.loads(raw[raw.index(prefix)+len(prefix):raw.rindex(')')])
    if obj.get('status')!='ok': raise ValueError("sheet unavailable")
    tab=obj['table']
    if [c.get('label') for c in tab['cols']]!=LIQ_HEADER: raise ValueError("header")
    out=[]
    for row in tab['rows']:
        values=[c.get('v') if c else None for c in row['c']]
        if len(values)!=len(LIQ_HEADER): raise ValueError("row")
        d={"pair":values[0]}
        for k,value in zip(LIQ_HEADER[1:],values[1:]):
            v=float(value) if value is not None and value!="" else None
            if v is not None and not math.isfinite(v): raise ValueError("nonfinite")
            d[k]=v
        if d["pair"] not in ("BTCUSDT","ETHUSDT") or d["minutes"] not in (5,15,60,240,1440):
            raise ValueError("category")
        if d["asof"] is None or not 0<=d["covered"]<=d["minutes"]:
            raise ValueError("coverage")
        out.append(d)
    if len(out)!=10 or len({(r["pair"],r["minutes"]) for r in out})!=10:
        raise ValueError("incomplete")
    return dict(rows=out,updated=max(r["asof"] for r in out),source="Bybit USDT perpetual",status="ok")


liq_map_lock=threading.Lock()
liq_map_cache=None
liq_map_until=0
def read_liquidation_map():
    args=urlencode(dict(tqx='out:json',sheet='Liquidation Map V1',range='A1:C3',headers='1'))
    url='https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args
    with urlopen(url,timeout=12) as response:
        raw=response.read(120001).decode('utf-8')
    if len(raw)>120000: raise ValueError("oversize")
    prefix='google.visualization.Query.setResponse('
    if prefix not in raw: raise ValueError("missing response")
    obj=json.loads(raw[raw.index(prefix)+len(prefix):raw.rindex(')')])
    if obj.get('status')!='ok': raise ValueError("sheet unavailable")
    tab=obj['table']
    if [c.get('label') for c in tab['cols']]!=['pair','asof','payload']: raise ValueError("header")
    pairs={}
    for row in tab['rows']:
        pair,asof,payload=[c.get('v') if c else None for c in row['c']]
        if pair not in ('BTCUSDT','ETHUSDT') or pair in pairs or not isinstance(asof,(int,float)):
            raise ValueError("pair")
        item=json.loads(payload)
        if {m['minutes'] for m in item['maps']}!={15,60,240,1440} or len(item['maps'])!=4:
            raise ValueError("windows")
        if any(len(m['levels'])>12 or not 0<=m['covered']<=m['recorded']<=m['minutes'] for m in item['maps']):
            raise ValueError("coverage")
        if len(item['reversals'])>5: raise ValueError("reversals")
        pairs[pair]=dict(item,asof=asof)
    if set(pairs)!={'BTCUSDT','ETHUSDT'}: raise ValueError("incomplete")
    return dict(status='ok',pairs=pairs,updated=min(p['asof'] for p in pairs.values()))

class API(BaseHTTPRequestHandler):
    def do_GET(self):
        global closed_cache,closed_until,predict_cache,predict_until
        global expires,cache,daily_cache,daily_until,direction_cache,direction_until
        global liq_cache,liq_until,liq_map_cache,liq_map_until
        if self.path=='/health': data=b'{}'
        elif self.path=='/liquidation':
            with liq_lock:
                if time.time()>=liq_until:
                    try:
                        liq_cache=read_liquidation()
                        liq_until=time.time()+150
                    except Exception as err:
                        print('LIQ_V1_API',type(err).__name__,flush=True)
                        liq_until=time.time()+30
                        if liq_cache: liq_cache=dict(liq_cache,status='stale')
                data=json.dumps(liq_cache or {'status':'waiting','rows':[]},allow_nan=False).encode()
        elif self.path=='/liquidation-map':
            with liq_map_lock:
                if time.time()>=liq_map_until:
                    try:
                        liq_map_cache=read_liquidation_map()
                        liq_map_until=time.time()+150
                    except Exception as err:
                        print('LIQ_V1_MAP_API',type(err).__name__,flush=True)
                        liq_map_until=time.time()+30
                        if liq_map_cache: liq_map_cache=dict(liq_map_cache,status='stale')
                data=json.dumps(liq_map_cache or {'status':'waiting','pairs':{}},allow_nan=False).encode()
        elif self.path=='/waves': data=waves.data()
        elif self.path=='/elliott-stocks': data=elliott_stocks.data()
        elif self.path=='/ai-predict':
            data=b'{"status":"disabled"}'
        elif urlsplit(self.path).path=='/bull-query':
            params=parse_qs(urlsplit(self.path).query)
            try:
                days=int(params.get('days',['7'])[0])
                if not 1<=days<=30:raise ValueError()
            except (ValueError,TypeError):
                return self.send_error(400,'days must be 1..30')
            # Bound query concurrency independently of the regular report; no IDs returned.
            with bull_query_lock:
                try:
                    data=json.dumps(performance.bull_query(days),ensure_ascii=False,allow_nan=False).encode()
                except Exception as exc:
                    print('BULL_QUERY',type(exc).__name__,flush=True)
                    data=None
        elif self.path in ('/formation-v2','/st-paper','/paper-72h','/bull-bounce','/elliott-ai'):
            with performance_lock:
                now=time.time()
                cached=performance_cache.get(self.path)
                if cached and now<cached[0]:
                    data=cached[1]
                else:
                    try:
                        payload={'/formation-v2':performance.formation,'/st-paper':performance.st,'/paper-72h':performance.extended_paper,'/bull-bounce':performance.bull_bounce,'/elliott-ai':read_elliott_ai}[self.path]()
                        data=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
                        performance_cache[self.path]=(now+60,data)
                    except Exception as exc:
                        print('PERFORMANCE',self.path,type(exc).__name__,flush=True)
                        data=None
        elif self.path in scanners:
            data=scanners[self.path].data()
        elif self.path=='/direction':
            with direction_lock:
                if time.time()>direction_until:
                    try:
                        direction_cache=read_direction()
                        direction_until=time.time()+45
                    except Exception as err:
                        print('direction:',type(err).__name__,flush=True)
                        direction_until=time.time()+15
                data=direction_cache
        elif self.path=='/closed':
            with closed_lock:
                if time.time()>closed_until:
                    try:
                        closed_cache=read_closed()
                    except Exception as err:
                        print('ST_CLOSED',type(err).__name__,flush=True)
                    closed_until=time.time()+60
                data=closed_cache
        elif self.path=='/daily':
            with lock:
                if time.time()>daily_until:
                    try:
                        daily_cache=read_daily()
                        daily_until=time.time()+45
                    except Exception as err:
                        print(type(err).__name__,flush=True)
                        daily_until=time.time()+15
                data=daily_cache
        elif self.path=='/patterns':
            with lock:
                if time.time()>expires:
                    try:
                        cache=read_rows()
                        expires=time.time()+45
                    except Exception as err:
                        print(type(err).__name__,flush=True)
                        expires=time.time()+15
                data=cache
        else: return self.send_error(404)
        self.send_response(200 if data else 503)
        self.send_header('Access-Control-Allow-Origin','https://mrp-btc-trend.onrender.com')
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data or b'{}')

if __name__=='__main__':
    threading.Thread(target=waves.run,daemon=True).start()
    threading.Thread(target=elliott_stocks.run,daemon=True,name='elliott-stocks-paper').start()
    for scan in scanners.values():
        threading.Thread(target=scan.run,daemon=True,name='supertrend-'+scan.FRAME).start()
    ThreadingHTTPServer(('0.0.0.0',int(os.getenv('PORT','10000'))),API).serve_forever()



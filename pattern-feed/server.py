import csv, io, json, os, time, threading, re
from urllib.request import urlopen
from urllib.parse import urlencode
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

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
    args=urlencode(dict(tqx='out:csv',sheet='Günlük Performans',range='A1:S31',headers='1'))
    url='https://docs.google.com/spreadsheets/d/'+os.environ['SOURCE_ID']+'/gviz/tq?'+args
    with urlopen(url,timeout=15) as result:
        rows=csv.reader(io.StringIO(result.read(250000).decode('utf-8-sig')))
    header=next(rows)
    if header[0]!='Tarih (Paris)' or header[3]!='Son gözlenen sermaye USDT' or header[14]!='Gerçek dolan giriş': raise ValueError()
    clean=[]
    for row in rows:
        if not row or not re.fullmatch(r'\d{4}-\d\d-\d\d',row[0]): continue
        row=(row+['']*19)[:19]
        clean.append([v.strip()[:48] or '—' for v in row])
    if not clean: raise ValueError()
    return json.dumps(dict(rows=sorted(clean,reverse=True),ts=int(time.time())),ensure_ascii=False).encode()

class API(BaseHTTPRequestHandler):
    def do_GET(self):
        global expires,cache,daily_cache,daily_until
        if self.path=='/health': data=b'{}'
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
    ThreadingHTTPServer(('0.0.0.0',int(os.getenv('PORT','10000'))),API).serve_forever()

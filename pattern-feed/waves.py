"""Spot Elliott candidates. Each forecast sees closed bars through its issue only."""
import json, time, threading, math
from datetime import datetime, timezone
import indicators
import elliott_v2
from urllib.request import urlopen

FRAMES = {'15m':900,'1h':3600,'4h':14400,'1d':86400}
AI_START = int(datetime(2026,12,25,16,15,tzinfo=timezone.utc).timestamp())
AI_END = AI_START + 20*86400
cache = {}
lock = threading.Lock()

def forecast(bars):
    # Two bars on each side confirm each swing. Collapse consecutive peers.
    piv = []
    for i in range(2,len(bars)-2):
        w = bars[i-2:i+3]
        hi,lo = bars[i][1:3]
        top = hi == max(b[1] for b in w)
        low = lo == min(b[2] for b in w)
        if top == low: continue
        side = 1 if top else -1
        pt = (side,hi if top else lo,bars[i][0])
        if piv and piv[-1][0]==side:
            if side*(pt[1]-piv[-1][1])>0: piv[-1]=pt
        else: piv.append(pt)
    price = bars[-1][3]
    for n in (6,5,4,3):
        if len(piv)<n: continue
        p = piv[-n:]
        sign = -p[0][0]
        a = [x[1]*sign for x in p]
        one = a[1]-a[0]
        if not a[0]<a[2]<a[1]: continue
        if n>=4 and a[3]<=a[1]: continue
        if n>=5 and not a[1]<a[4]<a[3]: continue
        if n==6 and (a[5]<=a[3] or a[3]-a[2]<min(one,a[5]-a[4])): continue
        if n==3: target,stop = a[2]+1.618*one,a[0]
        if n==4: target,stop = a[3]-.382*(a[3]-a[2]),a[3]
        if n==5: target,stop = a[4]+one,a[1]
        if n==6: target,stop = a[5]-.382*(a[5]-a[0]),a[5]
        if n==4 and target<=a[1] or n==5 and target<=a[3]: continue
        if min(target,stop)<price*sign<max(target,stop) and target*sign>0:
            return dict(wave=['3','4','5','A'][n-3],points=[x[1] for x in p],
                        pivot=p[-1][2],target=sign*target,stop=sign*stop,
                        start=bars[-1][0],price=price)
    return None

def judge(f, future):
    up = f['target']>f['price']
    for t,h,l,c in future[:12]:
        hit = h>=f['target'] if up else l<=f['target']
        fail = l<=f['stop'] if up else h>=f['stop']
        if hit or fail: return ('both' if hit and fail else 'hit' if hit else 'fail'),t
    return ('expired',future[11][0]) if len(future)>=12 else ('open',None)

def report(rows,end,step):
    bars=[(int(r[0])//1000+step,float(r[2]),float(r[3]),float(r[4])) for r in rows]
    if len(bars)<160 or any(t!=end-(len(bars)-1-i)*step or not 0<l<=c<=h or not math.isfinite(h)
                            for i,(t,h,l,c) in enumerate(bars)): raise ValueError('bars')
    history=[]
    # Evaluate one snapshot per close, including overlapping horizons.
    for i in range(len(bars)-96,len(bars)):
        f=forecast(bars[i-63:i+1])
        if f:
            f['result'],f['resolved']=judge(f,bars[i+1:])
            history.append(f)
    return dict(end=end,price=bars[-1][3],history=history,indicators=indicators.report(rows,step))

def fetch_v2(pair,step,start,end,limit):
    tf=next(k for k,v in FRAMES.items() if v==step)
    url=('https://data-api.binance.vision/api/v3/klines?symbol=%s&interval=%s&limit=%d&startTime=%d&endTime=%d'
         %(pair,tf,limit,start*1000,end*1000-1))
    with urlopen(url,timeout=12) as r:
        return json.load(r)

def refresh(pair,tf,step,end):
    url='https://data-api.binance.vision/api/v3/klines?symbol=%s&interval=%s&limit=160&endTime=%d'%(pair,tf,end*1000-1)
    with urlopen(url,timeout=10) as r: rows=json.load(r)
    data=report(rows,end,step)
    data['market_bars']=[[int(r[0])//1000+step,*map(float,r[1:6])] for r in rows]
    try:
        old_cutoff=min(end,elliott_v2.END//step*step+elliott_v2.HORIZON*step)
        compare_cutoff=min(end,AI_END//step*step+elliott_v2.HORIZON*step)
        bars=elliott_v2.update_rows(pair,step,end,fetch_v2,capture_end=compare_cutoff)
        # Original V2 study is unchanged, including its original cutoff.
        data['v2']=elliott_v2.replay([b for b in bars if b[0]<=old_cutoff],step)
        if end>=AI_START:
            result=elliott_v2.replay(bars,step,study_start=AI_START,study_end=AI_END)
            data['comparison_v2']={k:result[k] for k in ('asof','active','reason','study_start','study_end')}
    except Exception as e:
        print('WAVE_V2',pair,tf,type(e).__name__,getattr(e,'code',''),flush=True)
        with lock:
            previous=cache.get(pair,{}).get(tf,{}).get('v2')
        if previous: data['v2']=previous
    with lock: cache[pair][tf]=data

def run():
    while True:
        for tf,step in FRAMES.items():
            for pair in ('BTCUSDT','ETHUSDT'):
                end=int(time.time()-8)//step*step
                current=cache.setdefault(pair,{}).get(tf,{})
                expected=min(end,elliott_v2.END//step*step+elliott_v2.HORIZON*step)
                compare_expected=min(end,AI_END//step*step+elliott_v2.HORIZON*step)
                compare_ready=end<AI_START or current.get('comparison_v2',{}).get('asof')==compare_expected
                if current.get('end')==end and current.get('v2',{}).get('asof')==expected and compare_ready: continue
                try: refresh(pair,tf,step,end)
                except Exception as e: print('WAVE',pair,tf,type(e).__name__,getattr(e,'code',''),flush=True)
                time.sleep(.35)
        time.sleep(45)

def data():
    with lock: return json.dumps(cache,separators=(',',':')).encode()


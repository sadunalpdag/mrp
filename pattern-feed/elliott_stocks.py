"""Read-only US equities research. No trading API, no secrets, no order state."""
import json, math, time, threading
from datetime import datetime, timezone, time as clock
from zoneinfo import ZoneInfo
from urllib.request import Request, urlopen
from urllib.parse import urlencode
import elliott_v2

SYMBOLS=('TSLA','NVDA','GOOGL','AMZN','MSFT')
FRAMES=('15m','1h','4h','1d')
NY=ZoneInfo('America/New_York')
CACHE={}
LOCK=threading.Lock()

def fetch(symbol, interval, span):
    args=urlencode(dict(range=span,interval=interval,includePrePost='false'))
    url='https://query2.finance.yahoo.com/v8/finance/chart/'+symbol+'?'+args
    with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=12) as response:
        raw=response.read(2_000_001)
    if len(raw)>2_000_000: raise ValueError('size')
    obj=json.loads(raw)['chart']['result'][0]
    if obj['meta']['symbol']!=symbol or obj['meta']['exchangeTimezoneName']!='America/New_York':
        raise ValueError('unexpected symbol or timezone')
    return obj

def periods(obj):
    value=obj['meta'].get('tradingPeriods',[])
    if isinstance(value,dict): value=value.get('regular',[])
    pairs={}
    for group in value:
        for p in (group if isinstance(group,list) else [group]):
            a,b=int(p['start']),int(p['end'])
            day=datetime.fromtimestamp(a,NY).date()
            if a<b<=a+7*3600 and datetime.fromtimestamp(a,NY).time()==clock(9,30):
                pairs[day]=(a,b)
    return pairs

def quotes(obj):
    q=obj['indicators']['quote'][0]; out={}
    for i,t in enumerate(obj['timestamp']):
        vals=tuple(q[k][i] for k in ('open','high','low','close'))
        if all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in vals):
            o,h,l,c=vals
            if 0<l<=min(o,c)<=max(o,c)<=h: out[int(t)]=vals
    return out

def slots(obj,step,now):
    ps=periods(obj); qs=quotes(obj); rows=[]
    if not ps or not qs: raise ValueError('missing sessions')
    first=min(qs)
    for day,(a,b) in sorted(ps.items()):
        for t in range(a,b,step):
            end=min(t+step,b)
            if t<first or end>now-60:continue
            rows.append((t,end,qs.get(t),day))
    return rows

def combine(rows, step, session_periods, now):
    """Aggregate without crossing a session boundary or inventing missing candles."""
    by={}
    for r in rows: by.setdefault(r[3],[]).append(r)
    out=[]
    for day, rs in sorted(by.items()):
        a,b=session_periods[day]
        for t in range(a,b,step):
            end=min(t+step,b)
            if end>now-60 or t<rs[0][0]:continue
            sub=[r for r in rs if t<=r[0]<end]
            valid=(sub and sub[0][0]==t and sub[-1][1]==end and all(r[2] is not None for r in sub)
                   and all(x[1]==y[0] for x,y in zip(sub,sub[1:])))
            if valid:
                vals=(sub[0][2][0],max(r[2][1] for r in sub),min(r[2][2] for r in sub),sub[-1][2][3])
            else: vals=None
            out.append((t,end,vals,day))
    return out

def daily(obj, sessions, now):
    q=quotes(obj); out=[]
    for t in sorted(set(obj['timestamp'])):
        day=datetime.fromtimestamp(t,NY).date()
        if day.weekday()>4:continue
        a,b=sessions.get(day,(int(datetime.combine(day,clock(9,30),NY).timestamp()),
                               int(datetime.combine(day,clock(16),NY).timestamp())))
        if b<=now-60:out.append((a,b,q.get(t),day))
    return out

def summarize(rows,step):
    """Use ordinal trading bars for V2's 12-bar horizon; map forecasts back to UTC."""
    if not rows:return {'status':'no_data','direction':'BEKLE'}
    segments=[[]]
    for r in rows:
        if r[2] is None:
            if segments[-1]:segments.append([])
        else:segments[-1].append(r)
    total={k:0 for k in elliott_v2.RESULTS}
    result=None; tail=segments[-1]; direction_n=direction_hit=0
    for seg in segments:
        if len(seg)<=elliott_v2.WARMUP:continue
        bars=[(i*step,v[1],v[2],v[3],v[0]) for i,(_,_,v,_) in enumerate(seg)]
        res=elliott_v2.replay(bars,step,study_start=elliott_v2.WARMUP*step,study_end=len(bars)*step)
        for key,n in res['stats'].items():total[key]+=n
        # The shared V2 function retains the last 30 forecasts per contiguous segment.
        for f in res['history']:
            i=f['start']//step+elliott_v2.HORIZON
            if i<len(bars):
                direction_n+=1; direction_hit+=f['side']*(bars[i][3]-f['price'])>0
        if seg is tail:result=res
    state='ready' if result else ('data_gap' if rows[-1][2] is None else 'warming_up')
    last=next((r for r in reversed(rows) if r[2] is not None),None)
    out={'status':state,'direction':'BEKLE','asof':last[1] if last else None,
         'price':last[2][3] if last else None,'bars':sum(len(s) for s in segments),
         'gaps':sum(r[2] is None for r in rows),'stats':total,
         'direction_hit':direction_hit,'direction_n':direction_n,'wave':None,
         'target':None,'stop':None,'issued':None,'points':[],
         'duration_minutes':(last[1]-last[0])//60 if last else None}
    if not result:return out
    primary=result.get('primary') or {}; active=result.get('active') or {}
    out['wave']=primary.get('wave');out['reason']=result.get('reason')
    if active.get('result')=='open' and active.get('side') in (-1,1):
        side=active['side']; price=out['price']
        if side*(active['target']-price)>0 and side*(price-active['stop'])>0:
            out.update(direction='YUKARI' if side==1 else 'ASAGI',wave=active['wave'],
                       target=active['target'],stop=active['stop'],issued=tail[active['start']//step][1])
    for p in (active if out['issued'] is not None else primary).get('points',[]):
        out['points'].append({'time':tail[p['t']//step][1],'price':p['price'],'label':p['label']})
    return out

def build(symbol,fast,slow,day,now):
    recent=slots(fast,900,now)
    hourly=slots(slow,3600,now)
    recent_sessions=periods(fast); old_sessions=periods(slow)
    # Prefer completed 15m-derived bars for overlapping sessions, including early closes.
    recent_hours=combine(recent,3600,recent_sessions,now)
    if recent_hours:
        cut=recent_hours[0][0]
        hourly=[r for r in hourly if r[0]<cut]+recent_hours
    sessions={**old_sessions,**recent_sessions}
    blocks=combine(hourly,14400,sessions,now)
    days=daily(day,sessions,now)
    return {'symbol':symbol,'status':'ok','updated':now,'frames':{
        '15m':summarize(recent,900),'1h':summarize(hourly,3600),
        '4h':summarize(blocks,14400),'1d':summarize(days,86400)}}

def run():
    while True:
        for symbol in SYMBOLS:
            try:
                fast=fetch(symbol,'15m','60d')
                slow=fetch(symbol,'1h','730d')
                day=fetch(symbol,'1d','5y')
                now=int(time.time()); item=build(symbol,fast,slow,day,now)
                with LOCK:CACHE[symbol]=item
                print('ELLIOTT_STOCKS',symbol,'ok',flush=True)
            except Exception as exc:
                with LOCK:
                    prev=CACHE.get(symbol,{'symbol':symbol,'frames':{},'updated':None})
                    CACHE[symbol]={**prev,'status':'source_unavailable'}
                print('ELLIOTT_STOCKS',symbol,type(exc).__name__,flush=True)
            time.sleep(1)
        now=time.time(); local=datetime.fromtimestamp(now,NY)
        # At most a batch per 15 minutes; during off-hours retry every thirty minutes.
        delay=max(30,900-(now-90)%900) if local.weekday()<5 and 9<=local.hour<=16 else 1800
        time.sleep(delay)

def data():
    with LOCK:
        rows=[CACHE.get(s,{'symbol':s,'status':'loading','frames':{},'updated':None}) for s in SYMBOLS]
        return json.dumps({'source':'Yahoo Finance','model':elliott_v2.VERSION,
                           'paper':True,'rows':rows},allow_nan=False,separators=(',',':')).encode()

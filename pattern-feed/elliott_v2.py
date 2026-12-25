"""Deterministic, read-only Elliott paper study, classic impulse + simple ABC.

All prices are Binance spot OHLC. ATR reversal confirms immutable pivots.
The fixed study/initialization window makes restart/replay reproducible.
Targets are frozen at issue, not revised when later candles arrive.
"""
from datetime import datetime, timezone
import math
import hashlib
import indicators

VERSION = 'elliott-v2-classic-1'
START = int(datetime(2026,12,24,23,15,tzinfo=timezone.utc).timestamp())
END = START + 20*86400
WARMUP = 320
HORIZON = 12
STATE = {}
RESULTS = ('hit','fail','expired','both','open')

def first_open(step):
    return START//step*step-WARMUP*step

def parse(rows, step):
    bars=[(int(r[0])//1000+step,float(r[2]),float(r[3]),float(r[4]),float(r[1])) for r in rows]
    if any(not all(map(math.isfinite,b[1:])) or not 0<b[2]<=min(b[3],b[4])<=max(b[3],b[4])<=b[1] for b in bars):
        raise ValueError('invalid V2 bars')
    if any(b[0]-a[0]!=step for a,b in zip(bars,bars[1:])):
        raise ValueError('gapped V2 bars')
    return bars

def update_rows(pair, step, end, fetch, capture_end=None):
    """Fetch history only at cold start, incremental afterward. No moving anchor."""
    key=(pair,step)
    existing=STATE.get(key,[])
    # Finish the fixed study after the last possible target horizon.
    cutoff=min(end, max(END//step*step+HORIZON*step, capture_end or 0))
    start=existing[-1][0] if existing else first_open(step)
    new=[]
    while start<cutoff:
        chunk=fetch(pair,step,start,cutoff,min(1000,(cutoff-start)//step))
        if not chunk: raise ValueError('empty V2 candles')
        bs=parse(chunk,step)
        if bs[0][0]!=start+step or bs[-1][0]>cutoff:
            raise ValueError('V2 bad range')
        new.extend(bs)
        start=bs[-1][0]
    bars=existing+new
    if not bars or bars[-1][0]!=cutoff: raise ValueError('V2 incomplete')
    STATE[key]=bars
    return bars

def atr_series(bars):
    out=[]; a=None
    for i,b in enumerate(bars):
        tr=b[1]-b[2] if i==0 else max(b[1]-b[2],abs(b[1]-bars[i-1][3]),abs(b[2]-bars[i-1][3]))
        a=tr if a is None else (a*13+tr)/14
        out.append(a)
    return out

def pivot_events(bars, atrs):
    """Price extreme + close reversal >= 1.8 ATR, minimum 3 later bars.
    Never change an already confirmed pivot. Never infer intrabar order.
    """
    side=0; extreme=None; initial=bars[0][3]; events={}
    for i,(t,h,l,c,o) in enumerate(bars):
        if i<14: continue
        threshold=1.8*atrs[i]
        if threshold<=0: continue
        if side==0:
            if abs(c-initial)<threshold: continue
            side=1 if c>initial else -1
            # Initial drift seeds the search, not a forecast.
            extreme=(i,h if side==1 else l)
            continue
        x=h if side==1 else l
        if side*(x-extreme[1])>0:
            extreme=(i,x)
            continue
        if i-extreme[0]>=3 and side*(extreme[1]-c)>=threshold:
            j,v=extreme
            events[i]=(j,side,v,i)
            side=-side
            extreme=(i,l if side==-1 else h)
    return events

def fib_score(r, low, high):
    return 1.0 if low<=r<=high else max(0.0,1.0-min(abs(r-low),abs(r-high))*2)

def candidate(p, bars):
    n=len(p)
    if not 2<=n<=9: return None
    sign=-p[0][1]; a=[v*sign for _,_,v,_ in p]
    one=a[1]-a[0]
    if one<=0: return None
    ratios={}; scores=[]
    if n>=3:
        if not a[0]<a[2]<a[1]: return None
        ratios['w2']=(a[1]-a[2])/one
        # Fixed experimental classical profile, NOT a universal Elliott law.
        if not .382-1e-9<=ratios['w2']<=.618+1e-9: return None
        scores.append(fib_score(ratios['w2'],.382,.618))
    if n>=4:
        if a[3]<=a[1]: return None
        three=a[3]-a[2]
        ratios['w3']=three/one
        scores.append(fib_score(ratios['w3'],1.272,2.618))
    if n>=5:
        if not a[1]<a[4]<a[3]: return None
        ratios['w4']=(a[3]-a[4])/three
        if not .236-1e-9<=ratios['w4']<=.382+1e-9: return None
        scores.append(fib_score(ratios['w4'],.236,.382))
    if n>=6:
        five=a[5]-a[4]
        if a[5]<=a[3] or three<min(one,five): return None
        ratios['w5']=five/one
        scores.append(fib_score(ratios['w5'],.618,1.618))
    if n>=7:
        if not a[5]>a[6]>a[0]: return None
        length=a[5]-a[6]
        ratios['A']=length/(a[5]-a[0])
        scores.append(fib_score(ratios['A'],.236,.618))
    if n>=8:
        if not a[6]<a[7]<a[5]: return None
        ratios['B']=(a[7]-a[6])/length
        scores.append(fib_score(ratios['B'],.382,.786))
    if n==9:
        if not a[8]<a[6]: return None
        ratios['C']=(a[7]-a[8])/length
        scores.append(fib_score(ratios['C'],.618,1.618))
    # Target ranges: standard Fibonacci guidelines, not strict wave laws.
    if n==2: near,far,stop,struct=a[1]-.382*one,a[1]-.618*one,a[1],a[0]
    if n==3: near,far,stop,struct=a[2]+1.618*one,a[2]+2.618*one,a[2],a[0]
    if n==4: near,far,stop,struct=a[3]-.236*three,a[3]-.382*three,a[3],a[1]
    if n==5:
        near,far,stop,struct=a[4]+one,a[4]+1.618*one,a[4],a[1]
        if three<one: far=min(far,a[4]+three)
    if n==6: near,far,stop,struct=a[5]-.236*(a[5]-a[0]),a[5]-.382*(a[5]-a[0]),a[5],None
    if n==7: near,far,stop,struct=a[6]+.382*length,a[6]+.618*length,a[6],a[5]
    if n==8: near,far,stop,struct=a[7]-length,a[7]-1.618*length,a[7],a[5]
    if n==9: near,far,stop,struct=a[8],a[8],a[7],None
    direction=0 if n==9 else 1 if n in (3,5,7) else -1
    if (n==3 and near<=a[1]) or (n==4 and far<=a[1]) or (n==5 and (near<=a[3] or far<near)) or (n==8 and near>=a[6]):
        return None
    if min(sign*near,sign*far,sign*stop)<=0: return None
    # Verify the entire selected legs against their endpoint ranges (wicks).
    # Prevent hidden structural violations in an apparent pivot-only count.
    for k in range(1,n):
        j0,j1=p[k-1][0],p[k][0]
        lo,hi=sorted((a[k-1],a[k]))
        for b in bars[j0+1:j1]:
            bh,bl=(b[1],b[2]) if sign==1 else (-b[2],-b[1])
            eps=max(abs(lo),abs(hi))*1e-10
            if bl<lo-eps or bh>hi+eps: return None
    points=[dict(t=bars[j][0],price=v,label=str(k) if k<=5 else 'ABC'[k-6],confirmed=bars[q][0]) for k,(j,s,v,q) in enumerate(p)]
    key=':'.join(str(x['t']) for x in points)
    return dict(id=hashlib.sha256(key.encode()).hexdigest()[:20],wave=('2','3','4','5','A','B','C','ABC tamam')[n-2],
                points=points,trend=sign,side=sign*direction,target=sign*near,
                band=sorted((sign*near,sign*far)),stop=sign*stop,
                structure=None if struct is None else sign*struct,
                ratios=ratios,score=round(sum(scores)/len(scores),3) if scores else None)

def ema(values,n):
    out=[]; v=values[0]; alpha=2/(n+1)
    for x in values:
        v+=alpha*(x-v); out.append(v)
    return out

def confirmations(bars, i, pivots, f, rsi, histogram):
    s=f['side']; c=bars[i][3]
    momentum=s*(histogram[i]-histogram[i-1])>0 and rsi[i] is not None and s*(rsi[i]-50)>0
    candle=s*(c-bars[i][4])>0
    recent=bars[max(0,i-3):i]
    structure=bool(recent) and (c>max(b[1] for b in recent) if s>0 else c<min(b[2] for b in recent))
    same=[p for p in pivots if p[1]==-s]
    divergence=False
    if len(same)>=2:
        j,k=same[-2][0],same[-1][0]
        divergence=rsi[j] is not None and rsi[k] is not None and (-s)*(same[-1][2]-same[-2][2])>0 and (-s)*(rsi[k]-rsi[j]) < -2
    return dict(momentum=momentum,candle=candle,structure=structure,divergence=divergence,
                rsi=round(rsi[i],2) if rsi[i] is not None else None,
                macd_hist=round(histogram[i],6),confirmed=bool((momentum or divergence) and (candle or structure)))

def crosses(f,b):
    hit=b[1]>=f['target'] if f['side']==1 else b[2]<=f['target']
    fail=b[2]<=f['stop'] if f['side']==1 else b[1]>=f['stop']
    return 'both' if hit and fail else 'hit' if hit else 'fail' if fail else None

def replay(bars,step,study_start=START,study_end=END):
    if not bars: return {}
    atrs=atr_series(bars); events=pivot_events(bars,atrs)
    closes=[b[3] for b in bars]
    rsi=indicators.wilder_rsi(bars)
    macd=[a-b for a,b in zip(ema(closes,12),ema(closes,26))]
    histogram=[a-b for a,b in zip(macd,ema(macd,9))]
    pivots=[]; history=[]; active=None; primary=None; alternate=None; reason='no_count'
    def issue(f,i):
        nonlocal active,reason
        t=bars[i][0]; last=pivots[-1][0]
        # No backdated targets or pivots whose forecast was crossed before issue.
        if any(crosses(f,b) for b in bars[last+1:i+1]):
            reason='already_touched'; return
        if not min(f['stop'],f['target'])<bars[i][3]<max(f['stop'],f['target']):
            reason='outside_range'; return
        if not study_start<=t<study_end:
            reason='outside_study'; return
        entry=dict(f,start=t,price=bars[i][3],result='open',resolved=None,
                   confirmation=confirmations(bars,i,pivots,f,rsi,histogram))
        active=entry; history.append(entry); reason='locked'
    for i,b in enumerate(bars):
        if active is not None and active['result']=='open':
            result=crosses(active,b)
            if not result and b[0]>=active['start']+HORIZON*step: result='expired'
            if result:
                active['result']=result; active['resolved']=b[0]
                reason=result
        if i not in events: continue
        pivots.append(events[i])
        if active is not None and active['result']=='open': continue
        # Only a new confirmed pivot can revise the count. Prefer continuity,
        # then the best established classical structure; deterministic tie-break.
        candidates=[f for n in range(2,min(9,len(pivots))+1) if (f:=candidate(pivots[-n:],bars))]
        old=primary
        def rank(f):
            continuity=bool(old and len(f['points'])==len(old['points'])+1 and
                            [p['t'] for p in f['points'][:-1]]==[p['t'] for p in old['points']])
            return (continuity,len(f['points']),f['score'] or 0)
        candidates.sort(key=rank,reverse=True)
        primary=candidates[0] if candidates else None
        alternate=candidates[1] if len(candidates)>1 and len(candidates[1]['points'])>=3 else None
        active=None
        reason='no_count'
        if primary:
            if primary['side']==0:
                reason='abc_complete'
            elif len(primary['points'])<3:
                reason='early_count'
            else:
                issue(primary,i)
    def counts(seq):
        return {r:sum(h['result']==r for h in seq) for r in RESULTS}
    # OHLC at actual timestamps, with the complete visible locked impulse.
    first=max(0,len(bars)-100)
    if primary:
        first=min(first,next((i for i,b in enumerate(bars) if b[0]==primary['points'][0]['t']),first))
    # Bound payload, keep pivot times even if earlier than visible candles.
    first=max(first,len(bars)-320)
    return dict(version=VERSION,study_start=study_start,study_end=study_end,horizon=HORIZON,
                asof=bars[-1][0],primary=primary,alternative=alternate,active=active,reason=reason,
                candles=[[t,o,h,l,c] for t,h,l,c,o in bars[first:]],
                stats=counts(history),confirmed_stats=counts([h for h in history if h['confirmation']['confirmed']]),
                history=history[-30:],pivot_count=len(pivots))


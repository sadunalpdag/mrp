"""Closed Binance Spot candle research. No order or exchange network calls.

All functions consume only candles available at the signal close. Price targets
for comparisons are deliberately identical (1 ATR reward/risk, 12 bars).
"""
import math

METHODS = ('fib', 'rsi', 'smc', 'volume')
LOOKBACK = 64
HORIZON = 12
RATIOS = (.382, .5, .618, .786)
BINS = 24


def wilder_rsi(bars, period=14):
    closes = [b[3] for b in bars]
    changes = [b-a for a,b in zip(closes, closes[1:])]
    out = [None]*min(period,len(closes))
    if len(changes) < period:
        return out
    gain = sum(max(0,v) for v in changes[:period])/period
    loss = sum(max(0,-v) for v in changes[:period])/period
    def value():
        if loss == 0:
            return 100. if gain > 0 else 50.
        return 100.-100./(1.+gain/loss)
    out.append(value())
    for v in changes[period:]:
        gain = (gain*(period-1)+max(0,v))/period
        loss = (loss*(period-1)+max(0,-v))/period
        out.append(value())
    return out


def atr(bars, period=14):
    ranges = [max(b[1]-b[2],abs(b[1]-a[3]),abs(b[2]-a[3]))
              for a,b in zip(bars,bars[1:])]
    v = sum(ranges[:period])/period
    for x in ranges[period:]:
        v = (v*(period-1)+x)/period
    return v


def swings(bars):
    pts = []
    for i in range(2,len(bars)-2):
        high,low = bars[i][1:3]
        top = high == max(b[1] for b in bars[i-2:i+3])
        bottom = low == min(b[2] for b in bars[i-2:i+3])
        if top != bottom:
            pts.append((i,1 if top else -1,high if top else low))
    return pts


def fib_info(bars, pts, a):
    p = []
    for item in pts:
        if p and p[-1][1] == item[1]:
            if item[1]*(item[2]-p[-1][2]) >= 0:
                p[-1] = item
        else:
            p.append(item)
    if len(p)<2:
        return dict(side=0, note='no_swing')
    start, end = p[-2:]
    direction = end[1]
    leg = abs(end[2]-start[2])
    if leg <= 0:
        return dict(side=0,note='no_swing')
    levels = [end[2]-direction*r*leg for r in RATIOS]
    extensions = [start[2]+direction*r*leg for r in (1.272,1.618)]
    _,h,l,c,o,_ = bars[-1]
    prev = bars[-2][3]
    # Rejection of a prior confirmed retracement from the trend side.
    tested = [v for v in levels if (
              direction*(prev-v)>0 and l<=v<=h and direction*(c-v)>0
              and direction*(c-o)>0 and abs(c-v)<=a)]
    side = direction if tested and direction*(c-start[2])>0 else 0
    return dict(side=side,note='rejection' if side else 'levels',
                direction=direction, start=start[2],end=end[2],
                levels=levels, extensions=extensions,
                tested=min(tested,key=lambda v:abs(c-v)) if side else None)


def rsi_info(bars, pts):
    values = wilder_rsi(bars)
    info = dict(side=0,note='none',value=values[-1])
    # New divergence is only observable two bars AFTER the second swing.
    for side in (-1,1):
        points = [p for p in pts if p[1]==side and values[p[0]] is not None]
        if len(points)<2:
            continue
        first,second=points[-2:]
        i,j=first[0],second[0]
        if j != len(bars)-3 or j-i<3:
            continue
        if side*(second[2]-first[2])>0 and side*(values[j]-values[i]) < -2:
            return dict(side=-side,note='divergence',value=values[-1],
                        points=[[bars[i][0],first[2],values[i]],
                                [bars[j][0],second[2],values[j]]])
    return info


def structure_info(bars, pts):
    _,h,l,c,o,_ = bars[-1]
    prev = bars[-2][3]
    # At each close, only pivots confirmed at a preceding close are eligible.
    known = [p for p in pts if p[0]<=len(bars)-4]
    highs = [p for p in known if p[1]==1]
    lows = [p for p in known if p[1]==-1]
    res = highs[-1][2] if highs else None
    sup = lows[-1][2] if lows else None
    info = dict(side=0,note='none',support=sup,resistance=res,zone=None,block=None)
    for i in range(len(bars)-1,max(1,len(bars)-25),-1):
        t,hi,lo,close,op,_ = bars[i]
        recent=[p for p in pts if p[0]<=i-3]
        ph=[p[2] for p in recent if p[1]==1]
        pl=[p[2] for p in recent if p[1]==-1]
        trend=(1 if ph[-1]>ph[-2] and pl[-1]>pl[-2] else
              -1 if ph[-1]<ph[-2] and pl[-1]<pl[-2] else 0) if min(len(ph),len(pl))>=2 else 0
        prior=bars[i-1][3]
        d=1 if ph and prior<=ph[-1]<close else -1 if pl and prior>=pl[-1]>close else 0
        if d:
            label='choch' if trend==-d else 'bos' if trend==d else 'break'
            info['last_break']=[t,d,label,ph[-1] if d==1 else pl[-1]]
            if i==len(bars)-1:
                info.update(side=d,note=label)
            for j in range(i-1,max(-1,i-9),-1):
                _,bh,bl,bc,bo,_=bars[j]
                if d*(bc-bo)<0:
                    if all((b[3]>=bl if d==1 else b[3]<=bh) for b in bars[i:]):
                        info['block']=[d,bl,bh]
                    break
            break
    if info['side']==0:
        bull=sup is not None and prev>=sup and l<sup<c
        bear=res is not None and prev<=res and h>res>c
        if bull!=bear:
            info.update(side=1 if bull else -1,note='sweep')
    # Active three-candle imbalance candidate, invalidated by full fill.
    for i in range(len(bars)-1,max(1,len(bars)-25),-1):
        if bars[i][2]>bars[i-2][1]:
            low,high=bars[i-2][1],bars[i][2]
            if all(b[2]>low for b in bars[i+1:]):
                info['zone']=[1,low,high]
                break
        if bars[i][1]<bars[i-2][2]:
            low,high=bars[i][1],bars[i-2][2]
            if all(b[1]<high for b in bars[i+1:]):
                info['zone']=[-1,low,high]
                break
    return info


def volume_info(bars):
    window=bars[:-1]
    lo=min(b[2] for b in window)
    hi=max(b[1] for b in window)
    width=(hi-lo)/BINS
    if width<=0:
        return dict(side=0,note='empty')
    bins=[0.]*BINS
    for _,h,l,c,o,v in window:
        if v<=0:
            continue
        if h==l:
            bins[min(BINS-1,max(0,int((l-lo)/width)))]+=v
        else:
            for i in range(BINS):
                overlap=max(0.,min(h,lo+(i+1)*width)-max(l,lo+i*width))
                bins[i]+=v*overlap/(h-l)
    total=sum(bins)
    if total<=0:
        return dict(side=0,note='empty')
    poc=max(range(BINS),key=bins.__getitem__)
    left=right=poc
    volume=bins[poc]
    while volume<.70*total and (left>0 or right<BINS-1):
        if right==BINS-1 or (left>0 and bins[left-1]>=bins[right+1]):
            left-=1; volume+=bins[left]
        else:
            right+=1; volume+=bins[right]
    val,vah=lo+left*width,lo+(right+1)*width
    _,h,l,c,o,_=bars[-1]
    prev=bars[-2][3]
    bull=prev>=val and l<=val<c and c>o
    bear=prev<=vah and h>=vah>c and c<o
    side=1 if bull and not bear else -1 if bear and not bull else 0
    return dict(side=side,note='rejection' if side else 'levels',
                poc=lo+(poc+.5)*width,val=val,vah=vah,low=lo,high=hi,
                bins=[round(v/total,6) for v in bins],poc_bin=poc,
                value_bins=[left,right])


def indicators(bars):
    pts=swings(bars)
    a=atr(bars)
    return dict(atr=a,fib=fib_info(bars,pts,a),rsi=rsi_info(bars,pts),
                smc=structure_info(bars,pts),volume=volume_info(bars))


def score_signal(f,future):
    up=f['side']==1
    for t,h,l,c,o,v in future[:HORIZON]:
        hit=h>=f['target'] if up else l<=f['target']
        fail=l<=f['stop'] if up else h>=f['stop']
        if hit or fail:
            return 'both' if hit and fail else 'hit' if hit else 'fail',t
    return ('expired',future[HORIZON-1][0]) if len(future)>=HORIZON else ('open',None)


def report(rows,step):
    bars=[(int(r[0])//1000+step,float(r[2]),float(r[3]),float(r[4]),float(r[1]),float(r[5])) for r in rows]
    if len(bars)<LOOKBACK+95 or any(not all(map(math.isfinite,b[1:])) or not b[2]<=b[4]<=b[1] or b[5]<0 for b in bars):
        raise ValueError('indicator candles')
    by_method={m:[] for m in METHODS}
    current=None
    for i in range(len(bars)-96,len(bars)):
        now=indicators(bars[i-LOOKBACK+1:i+1])
        price=bars[i][3]
        for m in METHODS:
            s=now[m]['side']; a=now['atr']
            if not s or a<=0 or price<=a:
                continue
            f=dict(start=bars[i][0],side=s,price=price,target=price+s*a,stop=price-s*a,note=now[m]['note'])
            f['result'],f['resolved']=score_signal(f,bars[i+1:])
            by_method[m].append(f)
        current=now
    assert current is not None
    for m,history in by_method.items():
        current[m]['stats']={r:sum(f['result']==r for f in history) for r in ('hit','fail','expired','open','both')}
        current[m]['history']=history[-12:]
        current[m]['signal']=history[-1] if history and history[-1]['start']==bars[-1][0] else None
    return current

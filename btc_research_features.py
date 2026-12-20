"""Experimental BTC spot features for R2 only. No signals, network, or broker calls.

Per closed 15m candle. Fixed research parameters are not fitted trading rules.
The taker flow and Kyle estimate use signed trades, not order book updates.
"""
from math import exp, log, sqrt, log1p, isfinite
from statistics import pstdev, fmean
from random import Random

STEP = 900000
VERSION = "spot15-research-1"


def kalman(prices):
    # Local linear trend in USDT, R=1, white acceleration variance / R = .03.
    x, v = prices[0], 0.0
    a, b, d = 1., 0., 1.
    for z in prices[1:]:
        x += v
        a, b, d = a + 2*b + d + .0075, b + d + .015, d + .03
        k, j = a/(a+1), b/(a+1)
        x, v = x + k*(z-x), v + j*(z-x)
        a, b, d = k, j, d - j*b
    return dict(kalman_price=x, kalman_step=v, kalman_15m=x+v, kalman_60m=x+4*v)


def compute(t, bars, direction):
    # Only the last 97 fully closed, consecutive candles (24h of changes).
    rows = [b for b in bars if int(b[6]) < t][-97:]
    if len(rows) < 97 or any(int(b[6])+1 != t-i*STEP or int(b[0]) != t-(i+1)*STEP
                           for i,b in enumerate(reversed(rows))):
        raise ValueError("incomplete BTC window")
    px = [float(b[4]) for b in rows]
    if not all(isfinite(p) and p > 0 for p in px):
        raise ValueError("invalid close")
    r = [log(q/p) for p,q in zip(px,px[1:])]
    out = dict(version=VERSION, timestamp_ms=t, n_returns=len(r), **kalman(px))
    if direction:
        out.update(virtual_direction=direction["direction"], bull_score=direction["bull"],
                   bear_score=direction["bear"], pattern=direction["pattern"])
    # Sequential two-state Gaussian HMM filter, 0.93 self-transition.
    # Hawkes excitation uses large absolute return events at candle closes.
    p, intensity, events = .5, .05, 0
    decay = exp(-.5)
    for i in range(24,len(r)):
        scale = max(pstdev(r[i-24:i]), 1e-9)
        z = max(-12., min(12., r[i]/scale))
        prior = .07 + .86*p
        p = 1/(1+(1-prior)/prior*exp(-.6*z))
        jump = abs(z) >= 2
        events += int(jump)
        intensity = .05 + (intensity-.05)*decay + .25*jump
    out.update(hmm_up_state=p, hawkes_jump_intensity_per_bar=intensity,
               jumps_72=events, volatility_15m=pstdev(r))
    # Beta(1,1) posterior on observed direction, plus seeded historical bootstrap.
    nonzero = [v for v in r if v]
    rng = Random(t)
    out["bayes_up_15m"] = (1+sum(v>0 for v in nonzero))/(2+len(nonzero))
    trials = 2048
    paths = [rng.choices(r, k=4) for _ in range(trials)]
    for horizon in (1,4):
        out[f"mc_up_{horizon*15}m"] = sum(sum(path[:horizon])>0 for path in paths)/trials
    # Avellaneda-Stoikov illustrative zero-inventory half spread in USDT,
    # horizon one bar, fixed gamma=.001/USDT and k=.10/USDT (not calibrated).
    gamma, k = .001, .10
    out["as_half_spread_scenario_usdt"] = .5*gamma*(px[-1]*pstdev(r))**2 + log1p(gamma/k)/gamma
    # BTC base volume and taker buy base volume from the same Binance spot bars.
    vol = [float(b[5]) for b in rows[1:]]
    buys = [float(b[9]) for b in rows[1:]]
    if all(isfinite(q) and 0 <= b <= q for b,q in zip(buys,vol)):
        flow = [2*b-q for q,b in zip(vol,buys)]
        out.update(signed_taker_btc=flow[-1], volume_btc=vol[-1])
        if vol[-1]:
            out["taker_imbalance"] = flow[-1]/vol[-1]
        mean_flow = fmean(flow)
        centered = [x-mean_flow for x in flow]
        ss = sum(x*x for x in centered)
        if ss > 1e-12:
            out["kyle_lambda_usdt_per_btc"] = sum(x*(b-a) for x,a,b in zip(centered,px,px[1:]))/ss
    return out

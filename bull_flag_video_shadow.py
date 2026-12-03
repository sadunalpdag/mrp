"""Paper-only Bull Flag comparison inspired by the Ross Cameron video.

All setup metrics use bars closed before discovery. Confirmation uses a later
closed 15m candle, with a hypothetical fill at the following 15m open.
No live entry, exit, quote, order, or notification interfaces.
"""
STEP = 900_000
VERSION = "VIDEO_BULL_FLAG_SHADOW_V1"


def aggregate(bars, tf, cutoff):
    """Only complete and contiguous native-timeframe candles."""
    width = STEP if tf == "15m" else 4 * STEP
    groups = {}
    for bar in bars:
        start = bar[0] // width * width
        if start + width <= cutoff:
            groups.setdefault(start, []).append(bar)
    result = []
    for start, group in sorted(groups.items()):
        group.sort(key=lambda b: b[0])
        if [b[0] for b in group] != list(range(start, start + width, STEP)):
            continue
        result.append([start, group[0][1], max(b[2] for b in group),
                       min(b[3] for b in group), group[-1][4],
                       sum(b[5] for b in group)])
    return result


def setup(bars, tf, discovery_ms):
    result = {"version": VERSION, "mode": "PAPER_ONLY", "tf": tf,
              "setup_status": "DATA_UNAVAILABLE", "setup_source": "LOCAL_CANDLE_SEQUENCE"}
    if tf not in ("15m", "1h"):
        return result
    candles = aggregate(bars, tf, discovery_ms)
    width = STEP if tf == "15m" else 4 * STEP
    cutoff = discovery_ms // width * width
    if (len(candles) < 25 or candles[-1][0] != cutoff - width or
        any(b[0] - a[0] != width for a, b in zip(candles, candles[1:]))):
        return result
    red = 0
    for b in reversed(candles):
        if b[4] >= b[1]:
            break
        red += 1
    result.update(setup_status="NO_SETUP", pullback_count=red)
    if not 2 <= red <= 4:
        return result
    pullback = candles[-red:]
    green = 0
    for b in reversed(candles[:-red]):
        if b[4] <= b[1]:
            break
        green += 1
    result["pole_green_count"] = green
    if green < 3:
        return result
    pole = candles[-red-green:-red]
    high = max(b[2] for b in pole)
    low = min(b[3] for b in pole)
    pb_low = min(b[3] for b in pullback)
    if high <= low:
        return result
    retrace = (high - pb_low) / (high - low)
    pole_vol = sum(b[5] for b in pole) / len(pole)
    pb_vol = sum(b[5] for b in pullback) / len(pullback)
    vol_ratio = pb_vol / pole_vol if pole_vol > 0 else None
    ema = candles[0][4]
    ema_at = {}
    for b in candles:
        ema += (b[4] - ema) * .2
        ema_at[b[0]] = ema
    low_bar = min(pullback, key=lambda b: b[3])
    ema9 = ema_at[low_bar[0]]
    ema_distance = abs(pb_low / ema9 - 1) if ema9 > 0 else None
    top = max(pole, key=lambda b: b[2])
    body = abs(top[4]-top[1])
    spread = top[2]-top[3]
    upper_wick = top[2]-max(top[1],top[4])
    top_risk = spread > 0 and (body <= spread * .1 or upper_wick >= max(body * 2, spread * .5))
    false_break = any(b[2] > a[2] and b[4] <= a[2]
                      for a,b in zip(pullback, pullback[1:]))
    checks = {"retrace_le_50": 0 <= retrace <= .5,
              "ema9_support": ema_distance is not None and ema_distance <= .005,
              "lower_pullback_volume": vol_ratio is not None and vol_ratio < 1,
              "pole_volume_rising": pole[-1][5] > pole[0][5],
              "no_top_rejection": not top_risk,
              "no_false_break": not false_break}
    result.update(setup_status="PASS" if all(checks.values()) else "FILTERED",
                  retracement=retrace, ema9=ema9, ema9_distance=ema_distance,
                  pullback_volume_ratio=vol_ratio, top_rejection=top_risk,
                  false_break=false_break, checks=checks,
                  pullback_low=pb_low, pole_high=high,
                  trigger=pullback[-1][2], pullback_mean_volume=pb_vol,
                  # A 1h setup still uses 15m confirmation (not a native 1h breakout).
                  confirmation_tf="15m", pullback_order=None)
    return result


def outcome(metrics, future, discovery_ms, horizon_ms):
    """A fixed setup, confirmed by a closed 15m bar; no same-bar optimistic TP."""
    if metrics.get("setup_status") != "PASS":
        return {"result": metrics.get("setup_status", "DATA_UNAVAILABLE")}
    bars = [b for b in future if b[0] >= discovery_ms and
            b[0] + STEP <= discovery_ms + horizon_ms]
    if not bars:
        return {"result": "DATA_UNAVAILABLE"}
    if (bars[0][0] != ((discovery_ms + STEP - 1)//STEP)*STEP or
        any(b[0]-a[0] != STEP for a,b in zip(bars,bars[1:]))):
        return {"result": "DATA_UNAVAILABLE"}
    trigger = metrics["trigger"]
    stop = metrics["pullback_low"]
    # Compare breakout volume with previous closed 15m bars, or normalized
    # native pullback mean for a 1h setup. Thresholds are observational.
    vol = metrics["pullback_mean_volume"] / (4 if metrics["tf"] == "1h" else 1)
    entry = None
    confirmed = False
    previous_high = trigger
    for b in bars:
        if entry is None and confirmed:
            if b[1] <= stop:
                return {"result": "INVALIDATED_BEFORE_ENTRY"}
            entry = b[1]
            target = entry * 1.01
            entry_ms = b[0]
        if entry is not None:
            common = {"entry": entry, "entry_ms": entry_ms, "target": target, "stop": stop}
            if b[3] <= stop and b[2] >= target:
                return dict(common, result="AMBIGUOUS")
            if b[3] <= stop:
                return dict(common, result="STOP")
            if b[2] >= target:
                return dict(common, result="TP_1_PERCENT")
        else:
            if b[3] <= stop:
                return {"result": "INVALIDATED_BEFORE_ENTRY"}
            if b[4] > max(trigger, previous_high) and b[5] > vol:
                confirmed = True
            previous_high = b[2]
    if entry is not None:
        return {"result": "NO_TP", "entry": entry, "entry_ms": entry_ms,
                "target": target, "stop": stop, "mark_return_pct": (bars[-1][4]/entry-1)*100}
    return {"result": "CONFIRMED_NO_FILL" if confirmed else "NO_CONFIRMATION"}

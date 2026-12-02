"""Observational 15m Supertrend for archived Crash Bounce history only."""
import math

STEP_MS = 900_000
COUNT = 480
ATR_LENGTH = 10
MULTIPLIER = 3.0


def snapshot(rows, as_of):
    """Use exactly the existing 480 contiguous closed candles; no API or fills."""
    result = {
        "version": "supertrend_wilder_15m_v1",
        "interval": "15m", "atr_length": ATR_LENGTH,
        "multiplier": MULTIPLIER, "candles": len(rows),
        "status": "INCOMPLETE_HISTORY",
    }
    if len(rows) != COUNT:
        return result
    end = int(as_of * 1000) // STEP_MS * STEP_MS
    start = end - COUNT * STEP_MS
    atr = None
    seed = []
    upper = lower = prev_close = None
    direction = None
    previous_direction = None
    last_flip = None
    for i, row in enumerate(rows):
        opened = int(row[0])
        if opened != start + i * STEP_MS or int(row[6]) != opened + STEP_MS - 1:
            return result
        high, low, close = (float(row[j]) for j in (2, 3, 4))
        if not (all(math.isfinite(x) for x in (high, low, close)) and
                0 < low <= close <= high):
            return {**result, "status": "INVALID_HISTORY"}
        tr = high - low if prev_close is None else max(
            high - low, abs(high - prev_close), abs(low - prev_close))
        if atr is None:
            seed.append(tr)
            if len(seed) < ATR_LENGTH:
                prev_close = close
                continue
            atr = sum(seed) / ATR_LENGTH
        else:
            atr += (tr - atr) / ATR_LENGTH
        midpoint = low + (high - low) / 2
        basic_upper = midpoint + MULTIPLIER * atr
        basic_lower = midpoint - MULTIPLIER * atr
        previous_direction = direction
        if direction is None:
            upper, lower = basic_upper, basic_lower
            direction = "DOWN"
        else:
            upper = basic_upper if basic_upper < upper or prev_close > upper else upper
            lower = basic_lower if basic_lower > lower or prev_close < lower else lower
            if direction == "DOWN" and close > upper:
                direction = "UP"
            elif direction == "UP" and close < lower:
                direction = "DOWN"
            if direction != previous_direction:
                last_flip = opened
        prev_close = close
    line = lower if direction == "UP" else upper
    distance_pct = 100 * (close - line) / close
    atr_pct = 100 * atr / close
    if not all(math.isfinite(x) for x in (line, atr, distance_pct, atr_pct)):
        return {**result, "status": "INVALID_HISTORY"}
    return {
        **result, "status": "OK", "direction": direction,
        "previous_direction": previous_direction,
        "flipped_on_last_candle": direction != previous_direction,
        "last_flip_open_ms": last_flip,
        "bars_since_flip": None if last_flip is None else (end - STEP_MS - last_flip) // STEP_MS,
        "last_closed_open_ms": end - STEP_MS,
        "close": close, "line": line, "atr": atr,
        "atr_pct": atr_pct, "distance_from_line_pct": distance_pct,
    }

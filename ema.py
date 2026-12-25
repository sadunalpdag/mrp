





import os, re, time, requests, hmac, hashlib, threading, math, json, traceback, csv, io
from collections import deque
from uuid import uuid4
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP, getcontext
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Tuple
from dateutil import parser as _dtparser
import numpy as np
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials
try:
    import gspread_formatting  # type: ignore
    FORMATTING_AVAILABLE = True
except Exception:
    gspread_formatting = None  # type: ignore
    FORMATTING_AVAILABLE = False

# ==============================================================================
# 📘 EMA ULTRA — CRASH BOUNCE V2 ONLY (signal / research mode)
#  - Crash Bounce V2 only; Fibonacci and Re-entry workers are not started.
#  - Scan every 180 seconds, top 20 USDT-M losers with 24h drop >= 12%.
#  - As-of candidate: strict 480 closed 15m candles, RSI14 >= 20, 4h recovery >= 1%.
#  - Telegram is sent on qualified candidate, before the simulated entry.
#  - Binance Futures aggTrade WS events track ordered hypothetical entry and TP.
#  - Real Crash orders/TP use explicit Python flags.
# ==============================================================================

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.getenv("DATA_DIR", os.path.join(BASE_DIR, "data"))
os.makedirs(DATA_DIR, exist_ok=True)

STATE_FILE       = os.path.join(DATA_DIR,"state.json")
PARAM_FILE       = os.path.join(DATA_DIR,"params.json")
AI_SIGNALS_FILE  = os.path.join(DATA_DIR,"ai_signals.json")
AI_ANALYSIS_FILE = os.path.join(DATA_DIR,"ai_analysis.json")
AI_RL_FILE       = os.path.join(DATA_DIR,"ai_rl_log.json")
REAL_CLOSED_FILE = os.path.join(DATA_DIR,"real_closed.json")
LOG_FILE         = os.path.join(DATA_DIR,"log.txt")
BALANCE_HISTORY_FILE = os.path.join(DATA_DIR,"balance_history.json")
HOURLY_STATS_FILE = os.path.join(DATA_DIR,"hourly_stats.json")
POSITIONS_TRACKER_FILE = os.path.join(DATA_DIR,"positions_tracker.json")
SHEET_SIGNALS_FILE   = os.path.join(DATA_DIR,"sheet_signals_opened.json")
VIRTUAL_FILE         = os.path.join(DATA_DIR,"virtual_entry_trades.json")
BREAKOUT_STATS_FILE  = os.path.join(DATA_DIR,"breakout_stats.json")
PRE_SIGNAL_CONTEXT_FILE = os.path.join(DATA_DIR, "pre_signal_context.json")
PRE_SIGNALS_FILE = os.path.join(DATA_DIR, "pre_signals.json")
PRE_SIGNAL_SCAN_LOG_FILE = os.path.join(DATA_DIR, "pre_signal_scan_log.json")
OPEN_POSITIONS_JSON_FILE = os.path.join(DATA_DIR, "open_positions.json")
OPEN_PRE_SIGNALS_FILE = os.path.join(DATA_DIR, "open_pre_signals.json")
CLOSED_PRE_SIGNALS_FILE = os.path.join(DATA_DIR, "closed_pre_signals.json")
DAILY_PRE_SIGNAL_REPORT_FILE = os.path.join(DATA_DIR, "daily_pre_signal_report.json")
PRE_SIGNAL_PARAMETER_STATS_FILE = os.path.join(DATA_DIR, "pre_signal_parameter_stats.json")
PRE_SIGNAL_LIVE_STATE_FILE = os.path.join(DATA_DIR, "pre_signal_live_state.json")
PUMP_WATCH_FILE = os.path.join(DATA_DIR, "pump_watch_20plus.json")
PUMP_WATCH_DAILY_SUMMARY_FILE = os.path.join(DATA_DIR, "pump_watch_daily_summary.json")
OPEN_PRE_SIGNAL_PERFORMANCE_FILE = os.path.join(DATA_DIR, "open_pre_signal_performance.json")
CLOSED_PRE_SIGNAL_PERFORMANCE_FILE = os.path.join(DATA_DIR, "closed_pre_signal_performance.json")
PRE_SIGNAL_PERFORMANCE_SUMMARY_FILE = os.path.join(DATA_DIR, "pre_signal_performance_summary.json")
SIGNALS_WITH_CONTEXT_FILE = os.path.join(DATA_DIR, "signals_with_context.json")
TP_TRACKING_FILE = os.path.join(DATA_DIR, "tp_tracking.json")
AI_ANALYSIS_READY_FILE = os.path.join(DATA_DIR, "ai_analysis_ready.json")

# Virtual entry tracker settings
RETENTION_DAYS = 15
TP_PCT         = 0.006
VIRTUAL_FAST_TP_MINUTES = 60
VIRTUAL_STUCK_HOURS = 6
RUNNER_MIN_MOVE_PCT = 0.01
RUNNER_MAX_PULLBACK_PCT = 0.003
RUNNER_MIN_VOLUME_RATIO = 1.8
RUNNER_MIN_BODY_RATIO = 0.6
RUNNER_HIGH_RATE_THRESHOLD = 0.64
WAIT_ENTRY_INVALIDATION_BUFFER_PCT = 0.001
OVEREXTENDED_DRAWDOWN_PCT = -0.01
PRE_SIGNAL_CONTEXT_HOURS = 4
PRE_SIGNAL_INTERVAL = "15m"
PRE_SIGNAL_CANDLE_COUNT = 16
PRE_SIGNAL_CONTEXT_LOG_ONLY = True
BREAKOUT_FILTER_NOTE = "0.30/2.00/0.15/0.75 eşikleri şu an log-only; optimum henüz doğrulanmadı."
BTC_REFERENCE_SYMBOL = "BTCUSDT"
BTC_DIRECTION_UP_THRESHOLD_PCT = 0.2
BTC_DIRECTION_DOWN_THRESHOLD_PCT = -0.2
EMA_SLOPE_LOOKBACK_CANDLES = 5
WHALE_CANDLE_BODY_RATIO_THRESHOLD = 0.70

# PRE-SIGNAL system (parallel to existing EMA/FIB flow)
PRE_SIGNAL_TYPE = "PRE_SIGNAL"
PRE_SIGNAL_SOURCE_MODE = "ALL_FUTURES"
PRE_SIGNAL_MAX_SYMBOLS = 0
PRE_SIGNAL_MIN_24H_QUOTE_VOLUME = 5_000_000
PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME = 5_000_000
PRE_SIGNAL_DAILY_CHANGE_MIN_PCT = -5.0
PRE_SIGNAL_DAILY_CHANGE_MAX_PCT = 5.0
PRE_SIGNAL_MIN_1H_QUOTE_VOLUME = 200_000
PRE_SIGNAL_MAX_WORKERS = 4
PRE_SIGNAL_SHEET_MIN_24H_QUOTE_VOLUME = 20_000_000
PRE_SIGNAL_SHEET_MIN_PROJECTED_24H_VOLUME = 20_000_000
PRE_SIGNAL_PROJECTED_24H_MULTIPLIER = 24.0
PRE_SIGNAL_PROJECTED_COLOR_YELLOW_MIN = PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME / 2.0
KLINE_IDX_CLOSE = 4
KLINE_IDX_VOLUME = 5
KLINE_IDX_QUOTE_VOLUME = 7
PRE_SIGNAL_WARNING_FAIL_WEIGHT = 2
PRE_SIGNAL_WARNING_HEALTHY_MAX_FAILS = 1
PRE_SIGNAL_WARNING_CAUTION_MAX_FAILS = 3
PRE_SIGNAL_EXPIRED_FINAL_STATUSES = {"EXPIRED_24H", "PARTIAL_TP_HIT"}
PRE_SIGNAL_TIMEFRAME = "15m"
PRE_SIGNAL_LOOKBACK_CANDLES = 16
PRE_SIGNAL_COOLDOWN_HOURS = 4
PRE_SIGNAL_SCAN_INTERVAL_SECONDS = 5 * 60
PRE_SIGNAL_TP_PCT = 0.006
PRE_SIGNAL_BAR_INTERVAL_MINUTES = 15.0
MINUTES_PER_HOUR = 60.0
PRE_BTC_4H_FILTER_ENABLED = False
PRE_BTC_4H_MIN_CHANGE = -1.0

# Experimental PRE-SIGNAL quality thresholds; forward-test required.
PRE_SIGNAL_MIN_QUALITY_SCORE = 70
PRE_SIGNAL_LOW_SCORE_MIN = 50
PRE_SIGNAL_LOW_SCORE_MAX = 69
PRE_SIGNAL_MAX_QUALITY_SCORE = 100
PRE_SIGNAL_MAX_PARAMETER_SCORE = 90
PRE_SIGNAL_MAX_DAY_BONUS = 3
PRE_SIGNAL_MAX_HOUR_BONUS = 7
PRE_SIGNAL_MAX_SCORE_PENALTY = 20
PRE_SIGNAL_ISTANBUL_UTC_OFFSET_HOURS = 3

# CORE_V1 — data-driven PRE-SIGNAL execution gate
CORE_V1_ENABLED = True
CORE_V1_ISTANBUL_HOURS = {1, 4, 6, 10, 11, 14, 15}
CORE_V1_MIN_AVG_BODY_RATIO = 0.40
CORE_V1_MIN_MAX_BODY_RATIO = 0.78
CORE_V1_MIN_BREAKOUT_DISTANCE_PCT = -1.50
CORE_V1_MIN_WHALE_TO_SIGNAL_MINUTES = 115.0

PRE_SCORE_BTC_STRONG_4H = 0.439
PRE_SCORE_BTC_POSITIVE_4H = 0.20
PRE_SCORE_BTC_NEUTRAL_4H = 0.0

PRE_SCORE_RSI_IDEAL_MIN = 70.0
PRE_SCORE_RSI_IDEAL_MAX = 80.9
PRE_SCORE_RSI_SOFT_MIN = 65.0
PRE_SCORE_RSI_SOFT_MAX = 84.0

PRE_SCORE_PRICE_4H_IDEAL_MIN = 2.32
PRE_SCORE_PRICE_4H_IDEAL_MAX = 3.95
PRE_SCORE_PRICE_4H_SOFT_MIN = 1.50
PRE_SCORE_PRICE_4H_SOFT_MAX = 5.00

PRE_SCORE_EMA_FAST_IDEAL_MIN = 0.873
PRE_SCORE_EMA_FAST_IDEAL_MAX = 1.405
PRE_SCORE_EMA_FAST_SOFT_MIN = 0.70
PRE_SCORE_EMA_FAST_SOFT_MAX = 1.60

PRE_SCORE_EMA_SLOW_IDEAL_MIN = 0.526
PRE_SCORE_EMA_SLOW_IDEAL_MAX = 0.840
PRE_SCORE_EMA_SLOW_SOFT_MIN = 0.40
PRE_SCORE_EMA_SLOW_SOFT_MAX = 1.00

PRE_SCORE_AVG_VOLUME_IDEAL_MIN = 1.182
PRE_SCORE_AVG_VOLUME_IDEAL_MAX = 1.371
PRE_SCORE_AVG_VOLUME_SOFT_MIN = 1.00
PRE_SCORE_AVG_VOLUME_SOFT_MAX = 1.60

PRE_SCORE_VOLUME_ACCEL_POSITIVE = 0.0
PRE_SCORE_VOLUME_ACCEL_GOOD = -0.0044
PRE_SCORE_VOLUME_ACCEL_SOFT = -0.0200

PRE_SCORE_MAX_VOLUME_IDEAL_MIN = 1.80
PRE_SCORE_MAX_VOLUME_IDEAL_MAX = 3.271
PRE_SCORE_MAX_VOLUME_SOFT_MAX = 4.339

PRE_MIN_PRICE_CHANGE_4H = 1.5
PRE_MAX_PRICE_CHANGE_4H = 8.0
PRE_MIN_VOLUME_CHANGE_4H = 100
PRE_MIN_AVG_VOLUME_RATIO = 1.0
PRE_MIN_MAX_VOLUME_RATIO = 1.8
PRE_MIN_AVG_BODY_RATIO = 0.30
PRE_MIN_MAX_BODY_RATIO = 0.70
PRE_MIN_EMA_FAST_SLOPE = 0.7
PRE_MIN_EMA_SLOW_SLOPE = 0.4
PRE_MIN_RSI_CHANGE = 10
PRE_MIN_COMPRESSION_SCORE = 88
PRE_MIN_WHALE_CANDLE_COUNT = 1
PRE_MIN_BREAKOUT_DISTANCE = -1.5
PRE_MAX_BREAKOUT_DISTANCE = 3.0
PRE_MIN_TREND_AGE = 1
PRE_MAX_TREND_AGE = 10
PRE_MIN_RANGE_PCT = 2.0
PRE_MAX_RANGE_PCT = 10.0
PRE_MAX_DAILY_CHANGE_PCT = 7.0

PUMP_WATCH_ENABLED = True
PUMP_WATCH_DAILY_GAIN_THRESHOLD = 20.0
PUMP_WATCH_TIMEFRAME = "15m"
PUMP_WATCH_LOOKBACK_CANDLES = 16
PUMP_WATCH_REPORT_INTERVAL_HOURS = 12

PRE_SIGNAL_MAX_TRACK_HOURS = 24
PRE_TP_LEVELS = {
    "tp_0_6": 0.006,
    "tp_0_8": 0.008,
    "tp_1_0": 0.010,
    "tp_1_2": 0.012,
    "tp_1_4": 0.014,
    "tp_1_6": 0.016,
}
PRE_TP_LEVEL_KEYS = [k for k, _ in sorted(PRE_TP_LEVELS.items(), key=lambda item: item[1])]

# Real-trade active UTC windows (converted from TR/UTC+3):
# 00:00–01:59, 03:00–03:45, 06:00–08:59, 14:00–17:59, 20:00–20:45
REAL_TRADE_ACTIVE_WINDOWS_UTC = [
    (0, 119),      # 00:00–01:59
    (180, 225),    # 03:00–03:45
    (360, 539),    # 06:00–08:59
    (840, 1079),   # 14:00–17:59
    (1200, 1245),  # 20:00–20:45
]

BOT_TOKEN      = os.getenv("BOT_TOKEN")
CHAT_ID        = os.getenv("CHAT_ID")
BINANCE_KEY    = os.getenv("BINANCE_API_KEY")
BINANCE_SECRET = os.getenv("BINANCE_SECRET_KEY")

# GERÇEK İŞLEM AYARLARI: 0=kapalı, 1=açık. Telegram /otomatik_ac ve /otomatik_kapat da çalışır.
# İlk çalıştırmada otomatik giriş AÇIK; kullanıcı Telegram'dan kapatırsa kapalı durumu korunur.
AUTO_TRADING_ENABLED = 1  # Shared executor enabled; Crash Bounce real entries blocked separately in crash_night.py
MANUAL_TP_REPAIR_ENABLED = 1
AUTO_MAX_DAILY_ENTRIES = 50

BINANCE_FAPI   = "https://fapi.binance.com"

# Spot scanner (top gainers / support-bounce pattern)
SPOT_BASE_URL   = "https://api.binance.com"
SPOT_TOP_N      = 30
MAX_CHANGE_PCT  = 15.0   # Coins with |24h change| > this are skipped
SPOT_INTERVAL   = "15m"
SPOT_KLINE_LIMIT = 220

GOOGLE_SERVICE_ACCOUNT_JSON = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
GOOGLE_SHEETS_ID = os.getenv("GOOGLE_SHEETS_ID", os.getenv("GOOGLE_SHEET_ID", "1mu_LA7xJpWlBG2PFYscfFeUToUYPtSPsByUZHNkDzhI")).strip()
GOOGLE_SHEET_GID = os.getenv("GOOGLE_SHEET_GID", "418193721")
PRE_SIGNAL_TEST_EXPORT_ENABLED = os.getenv("PRE_SIGNAL_TEST_EXPORT_ENABLED", "FALSE").strip().lower() in ("1", "true", "yes", "on")
# Keep formatting fully disabled for PRE_SIGNAL_TEST exports; values-only updates preserve manual sheet formatting.
PRE_SIGNAL_TEST_FORMAT_ENABLED = False
SHEET_SIGNAL_MAX_AGE_HOURS = 24  # Signals older than this are skipped even after restart
SHEETS_HEARTBEAT_ENABLED = True
SHEETS_HEARTBEAT_INTERVAL_SECONDS = 60
SHEETS_STATUS_TAB = "BOT_STATUS"
PRE_SIGNAL_TEST_TAB = "PRE_SIGNAL_TEST"
PRE_SIGNAL_TEST_UPDATE_MAX_ROWS = 600
PRE_SIGNAL_TEST_TRACK_MAX_ROWS = 1000
PRE_SIGNAL_TEST_UPDATE_RANGE = f"A1:AF{PRE_SIGNAL_TEST_UPDATE_MAX_ROWS}"
PRE_SIGNAL_SHEET_CACHE_FILE = os.path.join(DATA_DIR, "pre_signal_sheet_cache.json")
SHEETS_EXPORT_COOLDOWN_SECONDS = 5 * 60
GOOGLE_SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

SAVE_LOCK = threading.Lock()
PRECISION_CACHE = {}
TREND_LOCK = {}
TREND_LOCK_TIME = {}
TRENDLOCK_EXPIRY_SEC = 6 * 3600
REAL_POSITIONS_TRACKER = {}  # Track open positions with strategy info
LAST_REAL_CLOSE_CHECK = 0  # Timestamp of last real close check
LAST_MAX_PROFIT_UPDATE = 0  # Timestamp of last max profit update
HOURLY_STATS = {}  # Hourly performance statistics
TOP_VOLUME_SYMBOLS = []  # Top 25 coins by 24h volume (on-chain strategy filter)
TOP_VOLUME_LAST_UPDATE = 0  # Timestamp of last volume ranking update
VALID_FUTURES_SYMBOLS: set = set()  # Validated PERPETUAL USDT futures symbols
LAST_SHEETS_HEARTBEAT_TS = 0
PRE_SIGNAL_SHEETS_EXPORT_PAUSED_UNTIL = 0
getcontext().prec = 28

# Algo order types that should be cancelled before closing positions
ALGO_ORDER_TYPES = [
    "TAKE_PROFIT_MARKET", "STOP_MARKET", "TAKE_PROFIT", 
    "STOP_LOSS", "STOP", "TAKE_PROFIT_LIMIT", "STOP_LOSS_LIMIT"
]

# Trading Signal Quality Filter
DEFAULT_MIN_POWER_THRESHOLD = 68.0  # Minimum power score to execute trades (scale: ~50-100)

# Per-strategy position limits
DEFAULT_STRATEGY_POSITION_LIMIT = 3  # Maximum positions per strategy per direction

# Cash out settlement delays
ORDER_CLOSE_SETTLEMENT_SEC = 3  # Time to wait after closing positions
ORDER_REOPEN_SETTLEMENT_SEC = 2  # Time to wait after reopening positions

# LIMIT order protection parameters for position closing
LIMIT_ORDER_BUFFER_PCT = 0.0015  # 0.15% price buffer to limit slippage while ensuring execution
MIN_FILL_THRESHOLD = 0.95  # Minimum 95% fill before using MARKET order fallback

# ==============================================================================
# ENTRY ENGINE
# Professional-grade breakout entry engine (formerly entry_engine.py).
#
# Called AFTER a breakout has been confirmed. Responsible only for determining
# the safest, highest-probability entry point. Does NOT open trades directly.
#
# Public API:  evaluate_breakout_entry(klines, direction, breakout_level, ...)
# ==============================================================================

# ---------------------------------------------------------------------------
# Inline helpers – self-contained, no external dependencies.
# ---------------------------------------------------------------------------

def _atr(highs: list, lows: list, closes: list, period: int = 14) -> list:
    """Wilder's ATR."""
    tr = []
    for i in range(len(highs)):
        if i == 0:
            tr.append(highs[i] - lows[i])
        else:
            tr.append(max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            ))
    if len(tr) < period:
        return [tr[-1]] * len(tr) if tr else [0.0]
    seed = sum(tr[:period]) / period
    result = [0.0] * (period - 1) + [seed]
    for i in range(period, len(tr)):
        result.append((result[-1] * (period - 1) + tr[i]) / period)
    return result


def _fibonacci_retracement(swing_low: float, swing_high: float) -> dict:
    """
    Return key Fibonacci retracement levels for a bullish impulse leg.

    For LONG: impulse went from swing_low → swing_high.
    For SHORT callers: pass (swing_high, swing_low) to get the UP-leg levels,
    then interpret them in reverse (they will be below the swing_high).
    """
    diff = swing_high - swing_low
    return {
        "0.0":   swing_high,
        "0.236": swing_high - 0.236 * diff,
        "0.382": swing_high - 0.382 * diff,
        "0.500": swing_high - 0.500 * diff,
        "0.618": swing_high - 0.618 * diff,
        "0.786": swing_high - 0.786 * diff,
        "1.0":   swing_low,
    }


# ---------------------------------------------------------------------------
# Configuration defaults (callers can override via kwargs)
# ---------------------------------------------------------------------------

DEFAULT_OVEREXTENDED_ATR_MULT    = 2.6   # max ATR distance from breakout level
DEFAULT_OVEREXTENDED_PCT         = 0.05  # max % distance from breakout level (5 %)
DEFAULT_RETEST_TOLERANCE_PCT     = 0.017 # 1.7 % — how close to level counts as retest
DEFAULT_RETEST_LOOKBACK          = 8     # candles to look back for retest
DEFAULT_MIN_BODY_RATIO           = 0.40  # candle body / total range
DEFAULT_MAX_WICK_BODY_RATIO      = 2.0   # (upper+lower wick) / body
DEFAULT_FAKE_BREAKOUT_LOOKBACK   = 3     # candles after break to detect quick close-back
DEFAULT_RR_TP1                   = 2.0   # risk : reward for TP1
DEFAULT_RR_TP2                   = 3.0   # risk : reward for TP2
DEFAULT_DISTRIBUTION_IMPULSE_PCT = 12.0  # minimum pump % to qualify for distribution detection
DEFAULT_ACCUMULATION_DROP_PCT    = 8.0   # minimum dump % to qualify for accumulation detection

# ---------------------------------------------------------------------------
# Post-impulse retest-hold validation config
# ---------------------------------------------------------------------------
RETEST_TOLERANCE_PCT        = 0.3   # % band around breakout_level to count as retest touch
RETEST_MAX_INVALIDATION_PCT = 0.8   # % below breakout_level that invalidates the retest
RETEST_CONFIRM_CANDLES      = 2     # follow-through candles needed above level after retest
RETEST_MIN_BOUNCE_PCT       = 0.2   # minimum bounce from retest low to award bounce score


# ---------------------------------------------------------------------------
# Public helper functions
# ---------------------------------------------------------------------------

def detect_retest(
    highs: list,
    lows: list,
    closes: list,
    level: float,
    direction: str,
    tolerance_pct: float = DEFAULT_RETEST_TOLERANCE_PCT,
    lookback: int = DEFAULT_RETEST_LOOKBACK,
) -> Tuple[bool, Optional[int], Optional[float]]:
    """
    Detect whether price has returned (retested) the broken level.

    For LONG: price broke above `level`; a retest means price pulled back and
    touched/approached the level from above.
    For SHORT: price broke below `level`; a retest means price bounced back up
    to the level from below.

    Parameters
    ----------
    highs, lows, closes : price arrays (most recent = last element)
    level               : the broken structural level (swing high for LONG,
                          swing low for SHORT)
    direction           : "LONG" or "SHORT"
    tolerance_pct       : how close to level counts as retest (default 0.3 %)
    lookback            : how many recent candles to examine

    Returns
    -------
    (retested: bool, candle_index: int|None, retest_price: float|None)
        candle_index is negative (e.g. -2 means two bars before last)
    """
    n = len(closes)
    if n < 3:
        return False, None, None

    window = min(lookback, n)

    if direction == "LONG":
        # Retest: low must reach AT or BELOW the broken level (within tolerance),
        # and close must hold AT or ABOVE the level (support held, within tolerance).
        upper_touch = level * (1 + tolerance_pct)
        lower_close = level * (1 - tolerance_pct)
        for i in range(n - 1, n - window - 1, -1):
            if lows[i] <= upper_touch and closes[i] >= lower_close:
                return True, i - n, lows[i]
    else:  # SHORT
        # Retest: high must reach AT or ABOVE the broken level (within tolerance),
        # and close must hold AT or BELOW the level (resistance held, within tolerance).
        lower_touch = level * (1 - tolerance_pct)
        upper_close = level * (1 + tolerance_pct)
        for i in range(n - 1, n - window - 1, -1):
            if highs[i] >= lower_touch and closes[i] <= upper_close:
                return True, i - n, highs[i]

    return False, None, None


def detect_reaction(
    opens: list,
    highs: list,
    lows: list,
    closes: list,
    retest_idx: int,
    direction: str,
    min_body_ratio: float = DEFAULT_MIN_BODY_RATIO,
    max_wick_body_ratio: float = DEFAULT_MAX_WICK_BODY_RATIO,
) -> Tuple[bool, str]:
    """
    Detect a strong directional reaction candle after a retest.

    For LONG: look for a bullish close (close > open) with a strong body
    in the candle immediately following the retest candle.
    For SHORT: look for a bearish close (close < open) with a strong body.

    Parameters
    ----------
    opens, highs, lows, closes : price arrays
    retest_idx  : negative index of the retest candle (e.g. -3)
    direction   : "LONG" or "SHORT"
    min_body_ratio       : minimum body / total range
    max_wick_body_ratio  : maximum wick-to-body ratio

    Returns
    -------
    (reacted: bool, reason: str)
    """
    # The reaction candle is the one after the retest
    reaction_idx = retest_idx + 1
    if reaction_idx >= 0:
        # retest_idx was the last bar or newer — use the last bar as reaction
        reaction_idx = -1

    try:
        o = float(opens[reaction_idx])
        h = float(highs[reaction_idx])
        l = float(lows[reaction_idx])
        c = float(closes[reaction_idx])
    except (IndexError, TypeError, ValueError):
        return False, "Candle data unavailable"

    total_range = h - l
    if total_range <= 0:
        return False, "Zero-range candle"

    body = abs(c - o)
    body_ratio = body / total_range
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    wick_body_ratio = (upper_wick + lower_wick) / body if body > 0 else float("inf")

    candle_quality_ok = (
        body_ratio >= min_body_ratio and wick_body_ratio <= max_wick_body_ratio
    )

    if direction == "LONG":
        bullish = c > o
        if bullish and candle_quality_ok:
            return True, f"Bullish reaction (body={body_ratio:.0%}, wick/body={wick_body_ratio:.1f})"
        if not bullish:
            return False, "Bearish candle after retest — no bullish reaction"
        return False, f"Weak candle quality (body={body_ratio:.0%}, wick/body={wick_body_ratio:.1f})"
    else:  # SHORT
        bearish = c < o
        if bearish and candle_quality_ok:
            return True, f"Bearish reaction (body={body_ratio:.0%}, wick/body={wick_body_ratio:.1f})"
        if not bearish:
            return False, "Bullish candle after retest — no bearish reaction"
        return False, f"Weak candle quality (body={body_ratio:.0%}, wick/body={wick_body_ratio:.1f})"


def is_overextended(
    current_price: float,
    breakout_level: float,
    direction: str,
    atr_value: float,
    atr_multiplier: float = DEFAULT_OVEREXTENDED_ATR_MULT,
    max_pct: float = DEFAULT_OVEREXTENDED_PCT,
) -> Tuple[bool, float]:
    """
    Determine whether price has moved too far from the breakout level.

    Two checks (either triggers overextension):
    1. ATR-based: distance > atr_value * atr_multiplier
    2. Percentage-based: distance > max_pct * breakout_level

    Parameters
    ----------
    current_price   : latest close
    breakout_level  : structural level that was broken
    direction       : "LONG" or "SHORT"
    atr_value       : current ATR value
    atr_multiplier  : how many ATRs before declaring overextension
    max_pct         : percentage distance threshold

    Returns
    -------
    (overextended: bool, distance_pct: float)
    """
    if breakout_level <= 0:
        return False, 0.0

    if direction == "LONG":
        distance = current_price - breakout_level
    else:
        distance = breakout_level - current_price

    distance_pct = distance / breakout_level

    atr_threshold = atr_value * atr_multiplier if atr_value > 0 else float("inf")

    overextended = distance > atr_threshold or distance_pct > max_pct
    return overextended, round(distance_pct, 4)


def calculate_entry_zone(
    breakout_level: float,
    swing_low: float,
    swing_high: float,
    direction: str,
) -> Tuple[float, float, dict]:
    """
    Calculate the primary and secondary (Fibonacci) entry zones.

    Primary zone  = around the broken level itself (±0.1 %).
    Secondary zone = Fibonacci 38.2 %–50 % retracement of the prior impulse.

    The returned entry_zone_low / entry_zone_high encompasses BOTH zones so
    callers can use it as a single unified acceptance range.

    Parameters
    ----------
    breakout_level : structural level that was broken (swing high for LONG,
                     swing low for SHORT)
    swing_low      : start of the impulse leg
    swing_high     : end of the impulse leg
    direction      : "LONG" or "SHORT"

    Returns
    -------
    (entry_zone_low, entry_zone_high, detail_dict)
        detail_dict contains fib_levels and the individual zones
    """
    fib = _fibonacci_retracement(swing_low, swing_high)

    if direction == "LONG":
        # Primary: just below/at the broken swing high (support-turned-resistance retested)
        primary_low  = breakout_level * 0.999
        primary_high = breakout_level * 1.001
        # Secondary: 38.2 %–50 % Fibonacci retracement pullback
        secondary_low  = fib["0.500"]
        secondary_high = fib["0.382"]
        # Unified zone
        entry_zone_low  = min(primary_low, secondary_low)
        entry_zone_high = max(primary_high, secondary_high)
    else:  # SHORT
        # Primary: just above/at the broken swing low (support retested as resistance)
        primary_low  = breakout_level * 0.999
        primary_high = breakout_level * 1.001
        # Secondary: 38.2 %–50 % bounce from the swing_low toward swing_high.
        # For a bearish impulse (swing_high → swing_low), a retracement goes UP:
        #   38.2% bounce = swing_low + 0.382 * (swing_high - swing_low)
        #   50.0% bounce = swing_low + 0.500 * (swing_high - swing_low)
        diff = swing_high - swing_low
        secondary_low  = swing_low + 0.382 * diff
        secondary_high = swing_low + 0.500 * diff
        entry_zone_low  = min(primary_low, secondary_low)
        entry_zone_high = max(primary_high, secondary_high)

    detail = {
        "fib_levels": {k: round(v, 6) for k, v in fib.items()},
        "primary_zone":   [round(primary_low, 6), round(primary_high, 6)],
        "secondary_zone": [round(secondary_low, 6), round(secondary_high, 6)],
    }

    return round(entry_zone_low, 6), round(entry_zone_high, 6), detail


def calculate_stop_loss(
    breakout_level: float,
    retest_low: Optional[float],
    retest_high: Optional[float],
    direction: str,
    atr_value: float,
    atr_buffer_mult: float = 0.3,
) -> float:
    """
    Calculate stop loss level.

    For LONG:
        Use retest_low if available; otherwise fall back to breakout_level − ATR buffer.
    For SHORT:
        Use retest_high if available; otherwise fall back to breakout_level + ATR buffer.

    Parameters
    ----------
    breakout_level  : structural level that was broken
    retest_low      : low of the retest candle (LONG) or None
    retest_high     : high of the retest candle (SHORT) or None
    direction       : "LONG" or "SHORT"
    atr_value       : current ATR value
    atr_buffer_mult : fraction of ATR to add as buffer beyond the structural level

    Returns
    -------
    stop_loss price (float)
    """
    buffer = atr_value * atr_buffer_mult

    if direction == "LONG":
        if retest_low is not None:
            sl = retest_low - buffer
        else:
            sl = breakout_level - buffer
    else:
        if retest_high is not None:
            sl = retest_high + buffer
        else:
            sl = breakout_level + buffer

    return round(sl, 6)


def calculate_take_profit(
    entry_price: float,
    stop_loss: float,
    direction: str,
    next_structure_level: Optional[float] = None,
    rr_tp1: float = DEFAULT_RR_TP1,
    rr_tp2: float = DEFAULT_RR_TP2,
) -> Tuple[float, float, float]:
    """
    Calculate TP1, TP2, and risk-reward ratio.

    Preference order:
    1. If next_structure_level is provided and yields RR ≥ rr_tp1, use it as TP1
       and project TP2 via rr_tp2.
    2. Otherwise fall back to pure RR-based targets.

    Parameters
    ----------
    entry_price           : intended entry price
    stop_loss             : calculated stop-loss price
    direction             : "LONG" or "SHORT"
    next_structure_level  : nearest swing high (LONG) or swing low (SHORT), optional
    rr_tp1, rr_tp2        : minimum risk:reward multiples for TP1 / TP2

    Returns
    -------
    (tp1, tp2, risk_reward_tp1)
    """
    risk = abs(entry_price - stop_loss)
    if risk <= 0:
        risk = entry_price * 0.005  # fallback: 0.5 % of price

    if direction == "LONG":
        tp1_rr = entry_price + risk * rr_tp1
        tp2_rr = entry_price + risk * rr_tp2
        if next_structure_level and next_structure_level > entry_price:
            structure_rr = (next_structure_level - entry_price) / risk
            if structure_rr >= rr_tp1:
                tp1 = next_structure_level
                tp2 = entry_price + risk * rr_tp2
            else:
                tp1, tp2 = tp1_rr, tp2_rr
        else:
            tp1, tp2 = tp1_rr, tp2_rr
    else:  # SHORT
        tp1_rr = entry_price - risk * rr_tp1
        tp2_rr = entry_price - risk * rr_tp2
        if next_structure_level and next_structure_level < entry_price:
            structure_rr = (entry_price - next_structure_level) / risk
            if structure_rr >= rr_tp1:
                tp1 = next_structure_level
                tp2 = entry_price - risk * rr_tp2
            else:
                tp1, tp2 = tp1_rr, tp2_rr
        else:
            tp1, tp2 = tp1_rr, tp2_rr

    rr_achieved = abs(tp1 - entry_price) / risk if risk > 0 else 0
    return round(tp1, 6), round(tp2, 6), round(rr_achieved, 2)


def evaluate_entry_quality(
    opens: list,
    highs: list,
    lows: list,
    closes: list,
    idx: int = -1,
    min_body_ratio: float = DEFAULT_MIN_BODY_RATIO,
    max_wick_body_ratio: float = DEFAULT_MAX_WICK_BODY_RATIO,
) -> Tuple[bool, float, float, str]:
    """
    Evaluate whether a specific candle meets the minimum quality bar for entry.

    Filters:
    - body_ratio   = |close − open| / (high − low)  ≥ min_body_ratio
    - wick_body_ratio = (upper_wick + lower_wick) / body  ≤ max_wick_body_ratio
    - Doji / spinning-top candles are rejected.

    Parameters
    ----------
    opens, highs, lows, closes : price arrays
    idx                : candle index to evaluate (default -1 = last)
    min_body_ratio     : minimum acceptable body ratio
    max_wick_body_ratio: maximum acceptable wick-to-body ratio

    Returns
    -------
    (passes, body_ratio, wick_body_ratio, reason_str)
    """
    try:
        o = float(opens[idx])
        h = float(highs[idx])
        l = float(lows[idx])
        c = float(closes[idx])
    except (IndexError, TypeError, ValueError):
        return False, 0.0, float("inf"), "Candle data unavailable"

    total_range = h - l
    if total_range <= 0:
        return False, 0.0, float("inf"), "Zero-range candle"

    body = abs(c - o)
    body_ratio = body / total_range
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    wick_body_ratio = (upper_wick + lower_wick) / body if body > 0 else float("inf")

    if body_ratio < min_body_ratio:
        reason = f"Body too small (body={body_ratio:.0%} < {min_body_ratio:.0%})"
        return False, round(body_ratio, 3), round(wick_body_ratio, 3), reason
    if wick_body_ratio > max_wick_body_ratio:
        reason = f"Wicks dominant (wick/body={wick_body_ratio:.1f} > {max_wick_body_ratio:.1f})"
        return False, round(body_ratio, 3), round(wick_body_ratio, 3), reason

    return (
        True,
        round(body_ratio, 3),
        round(wick_body_ratio, 3),
        f"Strong candle (body={body_ratio:.0%}, wick/body={wick_body_ratio:.1f})",
    )


def _detect_fake_breakout(
    closes: list,
    highs: list,
    lows: list,
    breakout_level: float,
    direction: str,
    lookback: int = DEFAULT_FAKE_BREAKOUT_LOOKBACK,
) -> bool:
    """
    Return True if a fake breakout is detected.

    A fake breakout occurs when price closes beyond the breakout level but
    then closes BACK inside (below for LONG, above for SHORT) within `lookback`
    candles, indicating the breakout had no follow-through.
    """
    n = len(closes)
    if n < lookback + 1:
        return False

    window = closes[-lookback:]

    # Find first candle that closed beyond the level
    broke_idx = None
    for i, c in enumerate(window):
        if direction == "LONG" and c > breakout_level:
            broke_idx = i
            break
        if direction == "SHORT" and c < breakout_level:
            broke_idx = i
            break

    if broke_idx is None or broke_idx >= len(window) - 1:
        return False

    # After the breakout candle, did price close back inside?
    for c in window[broke_idx + 1:]:
        if direction == "LONG" and c < breakout_level:
            return True
        if direction == "SHORT" and c > breakout_level:
            return True

    return False


def _score_confidence(
    retest_confirmed: bool,
    reaction_confirmed: bool,
    candle_quality_ok: bool,
    in_entry_zone: bool,
    volume_spike: bool,
    overextended: bool,
    fake_breakout: bool,
    entry_type: str,
) -> int:
    """Compute a 0-100 confidence score based on entry conditions."""
    score = 40  # base score: breakout already confirmed externally

    if fake_breakout or overextended:
        return 0

    if retest_confirmed:
        score += 20
    if reaction_confirmed:
        score += 15
    if candle_quality_ok:
        score += 10
    if in_entry_zone:
        score += 10
    if volume_spike:
        score += 10
    if entry_type == "RETEST_ENTRY":
        score += 5
    elif entry_type == "BREAKOUT_CHASE":
        score -= 15

    return max(0, min(100, score))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def evaluate_breakout_entry(
    klines: list,
    direction: str,
    breakout_level: float,
    *,
    swing_low: Optional[float] = None,
    swing_high: Optional[float] = None,
    next_structure_level: Optional[float] = None,
    overextended_atr_mult: float = DEFAULT_OVEREXTENDED_ATR_MULT,
    overextended_pct: float = DEFAULT_OVEREXTENDED_PCT,
    retest_tolerance_pct: float = DEFAULT_RETEST_TOLERANCE_PCT,
    retest_lookback: int = DEFAULT_RETEST_LOOKBACK,
    min_body_ratio: float = DEFAULT_MIN_BODY_RATIO,
    max_wick_body_ratio: float = DEFAULT_MAX_WICK_BODY_RATIO,
    fake_breakout_lookback: int = DEFAULT_FAKE_BREAKOUT_LOOKBACK,
    rr_tp1: float = DEFAULT_RR_TP1,
    rr_tp2: float = DEFAULT_RR_TP2,
    volume_spike: bool = False,
) -> dict:
    """
    Determine the best entry point after a confirmed breakout.

    This function assumes the breakout has ALREADY been confirmed externally
    (e.g., 2 closed 15m candles above swing high for LONG).
    It only decides WHETHER and HOW to enter.

    Parameters
    ----------
    klines          : list of klines [[time, open, high, low, close, volume, ...], ...]
                      ordered oldest-first; must include at least 20 bars
    direction       : "LONG" or "SHORT"
    breakout_level  : the structural level that was broken
                      (swing high for LONG, swing low for SHORT)
    swing_low       : start of the prior impulse leg (used for Fibonacci zones)
                      auto-detected from klines if not provided
    swing_high      : end of the prior impulse leg
                      auto-detected from klines if not provided
    next_structure_level : nearest opposing structure level for TP1 targeting
    overextended_atr_mult : ATR multiplier threshold for overextension check
    overextended_pct      : percentage threshold for overextension check
    retest_tolerance_pct  : how close to level counts as a retest
    retest_lookback       : candles to look back for retest
    min_body_ratio        : minimum body/range ratio for candle quality
    max_wick_body_ratio   : max wick/body ratio for candle quality
    fake_breakout_lookback: candles to look back for fake-breakout detection
    rr_tp1, rr_tp2        : risk:reward multiples for take-profit levels
    volume_spike          : whether a volume spike was detected at breakout

    Returns
    -------
    dict with keys:
        signal          : "ENTRY_READY" | "WAIT_FOR_RETEST" | "FAKE_BREAKOUT" |
                          "OVEREXTENDED_NO_ENTRY" | "NO_ENTRY" | "INVALID_DATA"
        entry_type      : "RETEST_ENTRY" | "PULLBACK_ENTRY" | "BREAKOUT_CHASE" | None
        entry_zone      : [entry_zone_low, entry_zone_high]
        best_entry      : float  (mid-point of tightest entry zone)
        stop_loss       : float
        take_profit     : [tp1, tp2]
        risk_reward     : float
        reason          : str
        confidence      : int 0-100
    """
    _empty = {
        "signal": "INVALID_DATA",
        "entry_type": None,
        "entry_zone": None,
        "best_entry": None,
        "stop_loss": None,
        "take_profit": None,
        "risk_reward": None,
        "reason": "",
        "confidence": 0,
    }

    # ── Validate inputs ────────────────────────────────────────────────
    if not klines or len(klines) < 20:
        _empty["reason"] = "Insufficient kline data (need ≥ 20 bars)"
        return _empty

    direction = direction.upper()
    if direction not in ("LONG", "SHORT"):
        _empty["reason"] = f"Invalid direction: {direction}"
        return _empty

    try:
        opens  = [float(k[1]) for k in klines]
        highs  = [float(k[2]) for k in klines]
        lows   = [float(k[3]) for k in klines]
        closes = [float(k[4]) for k in klines]
    except (IndexError, TypeError, ValueError) as exc:
        _empty["reason"] = f"Kline parse error: {exc}"
        return _empty

    current_close = closes[-1]

    # ── ATR ────────────────────────────────────────────────────────────
    atr_vals = _atr(highs, lows, closes)
    atr_value = atr_vals[-1] if atr_vals else current_close * 0.005

    # ── Auto-detect swing high / low if not supplied ──────────────────
    if swing_low is None or swing_high is None:
        lookback_auto = min(50, len(closes))
        _highs = highs[-lookback_auto:]
        _lows  = lows[-lookback_auto:]
        swing_high = swing_high if swing_high is not None else max(_highs)
        swing_low  = swing_low  if swing_low  is not None else min(_lows)

    # ── Fake-breakout check ────────────────────────────────────────────
    fake = _detect_fake_breakout(
        closes, highs, lows, breakout_level, direction, fake_breakout_lookback
    )
    if fake:
        return {
            "signal":      "FAKE_BREAKOUT",
            "entry_type":  None,
            "entry_zone":  None,
            "best_entry":  None,
            "stop_loss":   None,
            "take_profit": None,
            "risk_reward": None,
            "reason":      "Price closed back below/above breakout level — fake breakout",
            "confidence":  0,
        }

    # ── Overextension check ────────────────────────────────────────────
    overext, dist_pct = is_overextended(
        current_close, breakout_level, direction, atr_value,
        overextended_atr_mult, overextended_pct
    )
    if overext:
        return {
            "signal":      "OVEREXTENDED_NO_ENTRY",
            "entry_type":  None,
            "entry_zone":  None,
            "best_entry":  None,
            "stop_loss":   None,
            "take_profit": None,
            "risk_reward": None,
            "reason": (
                f"Price is {dist_pct:.1%} away from breakout level — "
                "wait for pullback before entering"
            ),
            "confidence":  0,
        }

    # ── Entry zone ────────────────────────────────────────────────────
    entry_zone_low, entry_zone_high, zone_detail = calculate_entry_zone(
        breakout_level, swing_low, swing_high, direction
    )

    # ── Retest detection ───────────────────────────────────────────────
    retest_found, retest_idx, retest_price = detect_retest(
        highs, lows, closes, breakout_level, direction,
        retest_tolerance_pct, retest_lookback
    )

    # ── Reaction detection (requires retest) ──────────────────────────
    reaction_ok = False
    reaction_reason = "No retest detected"
    if retest_found and retest_idx is not None:
        reaction_ok, reaction_reason = detect_reaction(
            opens, highs, lows, closes,
            retest_idx, direction,
            min_body_ratio, max_wick_body_ratio
        )

    # ── Candle quality of latest bar ──────────────────────────────────
    cq_ok, body_ratio, wick_ratio, cq_reason = evaluate_entry_quality(
        opens, highs, lows, closes,
        idx=-1, min_body_ratio=min_body_ratio, max_wick_body_ratio=max_wick_body_ratio
    )

    # ── Price position relative to entry zone ─────────────────────────
    in_entry_zone = entry_zone_low <= current_close <= entry_zone_high

    # ── Determine entry type and signal ───────────────────────────────
    reasons = []

    if retest_found and reaction_ok and cq_ok:
        # Best case: retest + reaction + quality all confirmed
        signal     = "ENTRY_READY"
        entry_type = "RETEST_ENTRY"
        reasons.append("Retest held, breakout confirmed, strong reaction")
        reasons.append(reaction_reason)
        reasons.append(cq_reason)
    elif retest_found and cq_ok:
        # Retest present, current candle is strong — acceptable as pullback entry
        signal     = "ENTRY_READY"
        entry_type = "PULLBACK_ENTRY"
        reasons.append("Price pulled back to breakout level")
        reasons.append(reaction_reason)
        reasons.append(cq_reason)
    elif in_entry_zone and volume_spike and cq_ok:
        # Price is in the zone with momentum — breakout chase (lower quality)
        signal     = "ENTRY_READY"
        entry_type = "BREAKOUT_CHASE"
        reasons.append("Strong momentum breakout with volume — chase acceptable")
        reasons.append(cq_reason)
    elif retest_found and (reaction_ok or in_entry_zone):
        # Retest/reaction seen but current candle is weak — wait for clean bar
        signal     = "WAIT_FOR_RETEST"
        entry_type = None
        reasons.append("Retest/reaction detected but current candle quality insufficient")
        reasons.append(cq_reason)
    elif retest_found:
        # Retest detected but no reaction yet and price outside entry zone
        signal     = "WAIT_FOR_RETEST"
        entry_type = None
        reasons.append("Retest detected — waiting for reaction confirmation")
        reasons.append(reaction_reason)
    elif in_entry_zone:
        signal     = "WAIT_FOR_RETEST"
        entry_type = None
        reasons.append("Price in entry zone but no confirmed retest / reaction yet")
    else:
        signal     = "NO_ENTRY"
        entry_type = None
        reasons.append("Price not in entry zone, no retest, conditions not met")

    # ── Retest anchor for stop loss ────────────────────────────────────
    retest_low_anchor  = retest_price if (retest_found and direction == "LONG") else None
    retest_high_anchor = retest_price if (retest_found and direction == "SHORT") else None

    # ── Stop loss ─────────────────────────────────────────────────────
    stop_loss = calculate_stop_loss(
        breakout_level,
        retest_low_anchor,
        retest_high_anchor,
        direction,
        atr_value,
    )

    # ── Best entry price ──────────────────────────────────────────────
    # For LONG: enter as close to the breakout level as possible (cheapest price).
    # For SHORT: enter as close to the breakout level as possible (highest price).
    best_entry = round(breakout_level, 6)

    # ── Take profit ───────────────────────────────────────────────────
    tp1, tp2, rr = calculate_take_profit(
        best_entry, stop_loss, direction,
        next_structure_level=next_structure_level,
        rr_tp1=rr_tp1, rr_tp2=rr_tp2
    )

    # ── Confidence score ──────────────────────────────────────────────
    confidence = _score_confidence(
        retest_confirmed  = retest_found,
        reaction_confirmed= reaction_ok,
        candle_quality_ok = cq_ok,
        in_entry_zone     = in_entry_zone,
        volume_spike      = volume_spike,
        overextended      = overext,
        fake_breakout     = fake,
        entry_type        = entry_type or "",
    )

    return {
        "signal":      signal,
        "entry_type":  entry_type,
        "entry_zone":  [entry_zone_low, entry_zone_high],
        "best_entry":  best_entry,
        "stop_loss":   stop_loss,
        "take_profit": [tp1, tp2],
        "risk_reward": rr,
        "reason":      " | ".join(reasons),
        "confidence":  confidence,
        # ── diagnostic extras ──────────────────────────────────────────
        "_debug": {
            "current_close":   round(current_close, 6),
            "breakout_level":  round(breakout_level, 6),
            "atr":             round(atr_value, 6),
            "retest_found":    retest_found,
            "retest_price":    round(retest_price, 6) if retest_price else None,
            "reaction_ok":     reaction_ok,
            "candle_quality":  cq_ok,
            "in_entry_zone":   in_entry_zone,
            "overextended":    overext,
            "fake_breakout":   fake,
            "swing_high":      round(swing_high, 6),
            "swing_low":       round(swing_low, 6),
            "zone_detail":     zone_detail,
        },
    }

# ===================== END ENTRY ENGINE =====================

# ===================== UTILITIES =====================

def safe_float(value, default=0.0):
    """
    Safely convert any value to float, preventing type errors in arithmetic operations.
    This is the DEFINITIVE fix for 'unsupported operand type(s) for /: 'str' and 'float'' error.
    """
    try:
        return float(value)
    except (ValueError, TypeError, AttributeError):
        return default

def log(msg):
    print(msg, flush=True)
    try:
        with open(LOG_FILE,"a",encoding="utf-8") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()} {msg}\n")
    except: pass

def safe_load(p,d):
    try:
        if os.path.exists(p):
            with open(p,"r",encoding="utf-8") as f:
                return json.load(f)
    except: pass
    return d

def safe_save(p,d):
    try:
        with SAVE_LOCK:
            tmp=p+".tmp"
            with open(tmp,"w",encoding="utf-8") as f:
                json.dump(d,f,ensure_ascii=False,indent=2)
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp,p)
    except Exception as e:
        log(f"[SAVE ERR]{e}")

def save_positions_tracker():
    """Save REAL_POSITIONS_TRACKER to file for persistence across restarts"""
    safe_save(POSITIONS_TRACKER_FILE, REAL_POSITIONS_TRACKER)

def now_local_iso():
    return (datetime.now(timezone.utc)+timedelta(hours=3)).replace(microsecond=0).isoformat()


def is_tr_quiet_hours() -> bool:
    """
    Legacy quiet-hours hook.

    The former TR 15:00–05:00 suppression is intentionally disabled, so the
    bot now keeps signals and trades active for all hours while callers can
    continue using the same helper. Always returns False.
    """
    return False

# ===================== VIRTUAL ENTRY TRACKER =====================

def _vt_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _vt_safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _extract_setup_quality_metrics(setup_data: Optional[dict]) -> Tuple[float, float]:
    """
    Extract volume_ratio and body_ratio robustly from setup payloads.

    Supports both flat setup keys and nested pattern/metrics structures.
    Returns (volume_ratio, body_ratio), both clamped to >= 0.0.
    """
    sd = setup_data if isinstance(setup_data, dict) else {}
    pattern = sd.get("pattern") if isinstance(sd.get("pattern"), dict) else {}
    metrics = sd.get("metrics") if isinstance(sd.get("metrics"), dict) else {}

    def _pick(*vals, default=0.0):
        for v in vals:
            try:
                fv = float(v)
                if np.isfinite(fv):
                    return fv
            except (TypeError, ValueError):
                continue
        return float(default)

    volume_ratio = _pick(
        sd.get("volume_ratio"),
        sd.get("vol_ratio"),
        pattern.get("volume_ratio"),
        pattern.get("vol_ratio"),
        metrics.get("volume_ratio"),
        default=0.0,
    )
    body_ratio = _pick(
        sd.get("body_ratio"),
        sd.get("candle_body_ratio"),
        pattern.get("body_ratio"),
        pattern.get("candle_body_ratio"),
        metrics.get("body_ratio"),
        default=0.0,
    )
    return max(0.0, volume_ratio), max(0.0, body_ratio)


def _momentum_tp_pct(momentum_score: int) -> float:
    """
    Dynamic virtual TP sizing by momentum.

    Returns TP percentage in [TP_PCT, 0.012] by tier:
    >=90 -> 1.2%, >=80 -> 1.0%, >=70 -> 0.8%, else default TP_PCT (0.6%).
    """
    s = int(_vt_safe_float(momentum_score, 0))
    if s >= 90:
        return 0.012
    if s >= 80:
        return 0.010
    if s >= 70:
        return 0.008
    return TP_PCT


def _build_virtual_setup_context(setup: dict, momentum_score: int = 0) -> dict:
    """
    Build a flat setup payload for virtual-entry persistence/tracking.

    Expected setup structure is ACTIVE_SETUPS[symbol]-like (may include nested
    "pattern" and pattern-level "metrics"). This helper extracts scalar fields,
    flattens key quality metrics (volume_ratio/body_ratio), and adds
    momentum_score only when momentum_score > 0.
    """
    sd = {k: v for k, v in (setup or {}).items()
          if isinstance(v, (str, int, float, bool, type(None)))}
    pattern = setup.get("pattern") if isinstance(setup, dict) and isinstance(setup.get("pattern"), dict) else {}

    volume_ratio, body_ratio = _extract_setup_quality_metrics(setup)
    sd["volume_ratio"] = round(volume_ratio, 4)
    sd["body_ratio"] = round(body_ratio, 4)
    if "retracement_ratio" in pattern:
        sd["retracement_ratio"] = _vt_safe_float(pattern.get("retracement_ratio"), sd.get("retracement_ratio", 0.0))
    if momentum_score:
        sd["momentum_score"] = int(momentum_score)
    return sd


def _vt_minutes_between(start_iso, end_dt=None):
    if not start_iso:
        return None
    try:
        start = datetime.fromisoformat(start_iso)
        end = end_dt or datetime.now(timezone.utc)
        return round((end - start).total_seconds() / 60, 2)
    except (TypeError, ValueError):
        return None


def _safe_pct_change(start_val: float, end_val: float) -> float:
    start = _vt_safe_float(start_val, 0.0)
    end = _vt_safe_float(end_val, 0.0)
    if abs(start) < 1e-12:
        return 0.0
    return ((end - start) / start) * 100.0


def _generate_trade_id(symbol: str) -> str:
    base = re.sub(r"[^A-Z0-9_]+", "", str(symbol or "").upper()) or "TRADE"
    return f"{base}_{uuid4().hex}"


def load_pre_signal_context():
    if not os.path.exists(PRE_SIGNAL_CONTEXT_FILE):
        return []
    try:
        with open(PRE_SIGNAL_CONTEXT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_pre_signal_context(data):
    os.makedirs(os.path.dirname(PRE_SIGNAL_CONTEXT_FILE), exist_ok=True)
    with open(PRE_SIGNAL_CONTEXT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def append_pre_signal_context(record: dict):
    data = load_pre_signal_context()
    data.append(record)
    # keep recent history only
    cutoff = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)
    cleaned = []
    for item in data:
        ts = item.get("signal_time")
        try:
            if datetime.fromisoformat(ts) >= cutoff:
                cleaned.append(item)
        except Exception:
            log(f"[PRE SIGNAL CONTEXT CLEANUP] invalid signal_time '{ts}', dropped record: {item.get('symbol')}")
    save_pre_signal_context(cleaned)


def load_pre_signals():
    data = safe_load(PRE_SIGNALS_FILE, [])
    return data if isinstance(data, list) else []


def save_pre_signals(data):
    safe_save(PRE_SIGNALS_FILE, data if isinstance(data, list) else [])


def append_pre_signal_record(record: dict):
    data = load_pre_signals()
    data.append(record)
    save_pre_signals(data)


def load_open_pre_signals():
    data = safe_load(OPEN_PRE_SIGNALS_FILE, [])
    return data if isinstance(data, list) else []


def save_open_pre_signals(data):
    safe_save(OPEN_PRE_SIGNALS_FILE, data if isinstance(data, list) else [])


def append_open_pre_signal(record: dict):
    data = load_open_pre_signals()
    data.append(record)
    save_open_pre_signals(data)


def load_closed_pre_signals():
    data = safe_load(CLOSED_PRE_SIGNALS_FILE, [])
    return data if isinstance(data, list) else []


def save_closed_pre_signals(data):
    safe_save(CLOSED_PRE_SIGNALS_FILE, data if isinstance(data, list) else [])


def append_closed_pre_signal(record: dict):
    data = load_closed_pre_signals()
    data.append(record)
    save_closed_pre_signals(data)


def load_pre_signal_scan_log():
    data = safe_load(PRE_SIGNAL_SCAN_LOG_FILE, [])
    return data if isinstance(data, list) else []


def save_pre_signal_scan_log(data):
    safe_save(PRE_SIGNAL_SCAN_LOG_FILE, data if isinstance(data, list) else [])


def append_pre_signal_scan_log(records: List[dict]):
    if not records:
        return
    data = load_pre_signal_scan_log()
    data.extend(records)
    save_pre_signal_scan_log(data)


def load_open_positions_json():
    data = safe_load(OPEN_POSITIONS_JSON_FILE, [])
    return data if isinstance(data, list) else []


def save_open_positions_json(data):
    safe_save(OPEN_POSITIONS_JSON_FILE, data if isinstance(data, list) else [])


def append_pre_signal_open_position(symbol: str, entry_price: float, signal_time: str):
    data = load_open_positions_json()
    data.append({
        "type": PRE_SIGNAL_TYPE,
        "symbol": symbol,
        "entry_price": float(entry_price),
        "tp_pct": TP_PCT,
        "signal_time": signal_time,
    })
    save_open_positions_json(data)


def _has_recent_pre_signal(symbol: str, cooldown_hours: int = PRE_SIGNAL_COOLDOWN_HOURS) -> bool:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=cooldown_hours)
    for item in reversed(load_pre_signals()):
        if item.get("symbol") != symbol:
            continue
        ts = item.get("signal_time")
        try:
            if ts and datetime.fromisoformat(ts) >= cutoff:
                return True
        except Exception:
            log(f"[PRE SIGNAL TS PARSE WARN] {symbol} invalid signal_time={ts}")
            continue
    return False


def _parse_iso_utc(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _ms_to_iso_utc(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    try:
        return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).isoformat()
    except Exception:
        return None


PRE_SIGNAL_THRESHOLD_RULES = [
    {"metric": "price_change_4h_pct", "min": PRE_MIN_PRICE_CHANGE_4H, "max": PRE_MAX_PRICE_CHANGE_4H},
    {"metric": "volume_change_4h_pct", "min": PRE_MIN_VOLUME_CHANGE_4H},
    {"metric": "avg_volume_ratio", "min": PRE_MIN_AVG_VOLUME_RATIO},
    {"metric": "max_volume_ratio", "min": PRE_MIN_MAX_VOLUME_RATIO},
    {"metric": "avg_body_ratio", "min": PRE_MIN_AVG_BODY_RATIO},
    {"metric": "max_body_ratio", "min": PRE_MIN_MAX_BODY_RATIO},
    {"metric": "ema_fast_slope", "min": PRE_MIN_EMA_FAST_SLOPE},
    {"metric": "ema_slow_slope", "min": PRE_MIN_EMA_SLOW_SLOPE},
    {"metric": "rsi_change", "min": PRE_MIN_RSI_CHANGE},
    {"metric": "compression_score", "min": PRE_MIN_COMPRESSION_SCORE},
    {"metric": "whale_candle_count", "min": PRE_MIN_WHALE_CANDLE_COUNT},
    {"metric": "breakout_distance_pct", "min": PRE_MIN_BREAKOUT_DISTANCE, "max": PRE_MAX_BREAKOUT_DISTANCE},
    {"metric": "trend_age", "min": PRE_MIN_TREND_AGE, "max": PRE_MAX_TREND_AGE},
    {"metric": "range_pct", "min": PRE_MIN_RANGE_PCT, "max": PRE_MAX_RANGE_PCT},
]
def calculate_pre_signal_quality_score(metrics: dict) -> dict:
    metrics = metrics if isinstance(metrics, dict) else {}
    breakdown = {}
    values = {}

    def _add_parameter(metric: str, max_points: int, scorer) -> int:
        raw_value = metrics.get(metric)
        status = "missing" if metric not in metrics or raw_value is None else "valid"
        value = None
        if status == "valid":
            try:
                value = float(raw_value)
                if not math.isfinite(value):
                    status = "invalid"
                    value = None
            except (TypeError, ValueError):
                status = "invalid"
        points = int(scorer(value)) if value is not None else 0
        values[metric] = value
        breakdown[metric] = {
            "value": round(value, 6) if value is not None else None,
            "points": points,
            "max_points": max_points,
            "status": status,
        }
        return points

    parameter_score = 0
    parameter_score += _add_parameter(
        "btc_4h_change_pct",
        15,
        lambda value: (
            15 if value >= PRE_SCORE_BTC_STRONG_4H
            else 10 if value >= PRE_SCORE_BTC_POSITIVE_4H
            else 5 if value >= PRE_SCORE_BTC_NEUTRAL_4H
            else 0
        ),
    )
    parameter_score += _add_parameter(
        "rsi_end",
        15,
        lambda value: (
            15 if PRE_SCORE_RSI_IDEAL_MIN <= value <= PRE_SCORE_RSI_IDEAL_MAX
            else 7 if PRE_SCORE_RSI_SOFT_MIN <= value <= PRE_SCORE_RSI_SOFT_MAX
            else 0
        ),
    )
    parameter_score += _add_parameter(
        "price_change_4h_pct",
        15,
        lambda value: (
            15 if PRE_SCORE_PRICE_4H_IDEAL_MIN <= value <= PRE_SCORE_PRICE_4H_IDEAL_MAX
            else 7 if PRE_SCORE_PRICE_4H_SOFT_MIN <= value <= PRE_SCORE_PRICE_4H_SOFT_MAX
            else 0
        ),
    )
    parameter_score += _add_parameter(
        "ema_fast_slope",
        15,
        lambda value: (
            15 if PRE_SCORE_EMA_FAST_IDEAL_MIN <= value <= PRE_SCORE_EMA_FAST_IDEAL_MAX
            else 7 if PRE_SCORE_EMA_FAST_SOFT_MIN <= value <= PRE_SCORE_EMA_FAST_SOFT_MAX
            else 0
        ),
    )
    parameter_score += _add_parameter(
        "ema_slow_slope",
        10,
        lambda value: (
            10 if PRE_SCORE_EMA_SLOW_IDEAL_MIN <= value <= PRE_SCORE_EMA_SLOW_IDEAL_MAX
            else 5 if PRE_SCORE_EMA_SLOW_SOFT_MIN <= value <= PRE_SCORE_EMA_SLOW_SOFT_MAX
            else 0
        ),
    )
    parameter_score += _add_parameter(
        "avg_volume_ratio",
        8,
        lambda value: (
            8 if PRE_SCORE_AVG_VOLUME_IDEAL_MIN <= value <= PRE_SCORE_AVG_VOLUME_IDEAL_MAX
            else 4 if PRE_SCORE_AVG_VOLUME_SOFT_MIN <= value <= PRE_SCORE_AVG_VOLUME_SOFT_MAX
            else 0
        ),
    )
    parameter_score += _add_parameter(
        "volume_acceleration",
        7,
        lambda value: (
            7 if value >= PRE_SCORE_VOLUME_ACCEL_POSITIVE
            else 5 if value >= PRE_SCORE_VOLUME_ACCEL_GOOD
            else 2 if value >= PRE_SCORE_VOLUME_ACCEL_SOFT
            else 0
        ),
    )
    parameter_score += _add_parameter(
        "max_volume_ratio",
        5,
        lambda value: (
            5 if PRE_SCORE_MAX_VOLUME_IDEAL_MIN <= value <= PRE_SCORE_MAX_VOLUME_IDEAL_MAX
            else 2 if PRE_SCORE_MAX_VOLUME_IDEAL_MAX < value <= PRE_SCORE_MAX_VOLUME_SOFT_MAX
            else 0
        ),
    )
    parameter_score = min(PRE_SIGNAL_MAX_PARAMETER_SCORE, parameter_score)

    score_time = metrics.get("signal_time") or metrics.get("scan_time")
    score_time_utc = _parse_iso_utc(score_time) if score_time else None
    if score_time_utc is None:
        score_time_utc = datetime.now(timezone.utc)
    istanbul_time = score_time_utc.astimezone(
        timezone(timedelta(hours=PRE_SIGNAL_ISTANBUL_UTC_OFFSET_HOURS))
    )
    istanbul_weekday = int(istanbul_time.weekday())
    istanbul_hour = int(istanbul_time.hour)

    day_bonus = {0: 3, 1: 2, 2: 1}.get(istanbul_weekday, 0)
    if 18 <= istanbul_hour < 21:
        hour_bonus = 7
    elif 12 <= istanbul_hour < 15:
        hour_bonus = 5
    elif 21 <= istanbul_hour < 24:
        hour_bonus = 4
    elif 3 <= istanbul_hour < 6:
        hour_bonus = 3
    elif 0 <= istanbul_hour < 3:
        hour_bonus = 2
    elif 6 <= istanbul_hour < 9:
        hour_bonus = 1
    else:
        hour_bonus = 0

    penalties = []
    if values.get("rsi_end") is not None and values["rsi_end"] > PRE_SCORE_RSI_SOFT_MAX:
        penalties.append({"reason": "rsi_end_above_soft_max", "points": 8})
    if (
        values.get("price_change_4h_pct") is not None
        and values["price_change_4h_pct"] > PRE_SCORE_PRICE_4H_SOFT_MAX
    ):
        penalties.append({"reason": "price_change_4h_pct_above_soft_max", "points": 8})
    if (
        values.get("ema_fast_slope") is not None
        and values["ema_fast_slope"] > PRE_SCORE_EMA_FAST_SOFT_MAX
    ):
        penalties.append({"reason": "ema_fast_slope_above_soft_max", "points": 8})
    if (
        values.get("max_volume_ratio") is not None
        and values.get("volume_acceleration") is not None
        and values["max_volume_ratio"] > PRE_SCORE_MAX_VOLUME_SOFT_MAX
        and values["volume_acceleration"] < PRE_SCORE_VOLUME_ACCEL_POSITIVE
    ):
        penalties.append({"reason": "max_volume_high_with_negative_acceleration", "points": 6})
    penalty = min(PRE_SIGNAL_MAX_SCORE_PENALTY, sum(item["points"] for item in penalties))

    breakdown["day_bonus"] = {
        "weekday": istanbul_weekday,
        "points": day_bonus,
        "max_points": PRE_SIGNAL_MAX_DAY_BONUS,
    }
    breakdown["hour_bonus"] = {
        "hour": istanbul_hour,
        "points": hour_bonus,
        "max_points": PRE_SIGNAL_MAX_HOUR_BONUS,
    }
    breakdown["penalties"] = {
        "items": penalties,
        "points": penalty,
        "max_points": PRE_SIGNAL_MAX_SCORE_PENALTY,
    }

    final_score = parameter_score + day_bonus + hour_bonus - penalty
    score = max(0, min(PRE_SIGNAL_MAX_QUALITY_SCORE, round(final_score)))
    return {
        "score": int(score),
        "qualified": bool(score >= PRE_SIGNAL_MIN_QUALITY_SCORE),
        "parameter_score": int(parameter_score),
        "day_bonus": int(day_bonus),
        "hour_bonus": int(hour_bonus),
        "penalty": int(penalty),
        "istanbul_weekday": istanbul_weekday,
        "istanbul_hour": istanbul_hour,
        "breakdown": breakdown,
    }


def evaluate_pre_signal_thresholds(metrics: dict) -> dict:
    checks = []
    for rule in PRE_SIGNAL_THRESHOLD_RULES:
        metric = rule["metric"]
        value = _vt_safe_float(metrics.get(metric), 0.0)
        passed = True
        if "min" in rule and value < rule["min"]:
            passed = False
        if "max" in rule and value > rule["max"]:
            passed = False
        checks.append({
            "metric": metric,
            "value": round(value, 6),
            "min": rule.get("min"),
            "max": rule.get("max"),
            "passed": passed,
        })
    if PRE_BTC_4H_FILTER_ENABLED:
        btc_4h = _vt_safe_float(metrics.get("btc_4h_change_pct"), -999.0)
        btc_passed = btc_4h >= PRE_BTC_4H_MIN_CHANGE
        checks.append({
            "metric": "btc_4h_change_pct",
            "value": round(btc_4h, 6),
            "min": PRE_BTC_4H_MIN_CHANGE,
            "max": None,
            "passed": btc_passed,
        })
    quality = calculate_pre_signal_quality_score(metrics)
    return {
        "is_pre_signal": quality["qualified"],
        "checks": checks,
        "pre_signal_score": quality["score"],
        "score_breakdown": quality["breakdown"],
        "parameter_score": quality["parameter_score"],
        "day_bonus": quality["day_bonus"],
        "hour_bonus": quality["hour_bonus"],
        "score_penalty": quality["penalty"],
        "istanbul_weekday": quality["istanbul_weekday"],
        "istanbul_hour": quality["istanbul_hour"],
    }


PRE_SIGNAL_EXPORT_RULES = {
    "daily_change_pct": {"type": "max", "max": PRE_MAX_DAILY_CHANGE_PCT},
    "price_change_4h_pct": {"type": "range", "min": PRE_MIN_PRICE_CHANGE_4H, "max": 10.0},
    "volume_change_4h_pct": {"type": "min", "min": PRE_MIN_VOLUME_CHANGE_4H},
    "avg_volume_ratio": {"type": "min", "min": PRE_MIN_AVG_VOLUME_RATIO},
    "max_volume_ratio": {"type": "min", "min": PRE_MIN_MAX_VOLUME_RATIO},
    "avg_body_ratio": {"type": "min", "min": PRE_MIN_AVG_BODY_RATIO},
    "max_body_ratio": {"type": "min", "min": PRE_MIN_MAX_BODY_RATIO},
    "ema_fast_slope": {"type": "min", "min": PRE_MIN_EMA_FAST_SLOPE},
    "ema_slow_slope": {"type": "min", "min": PRE_MIN_EMA_SLOW_SLOPE},
    "rsi_change": {"type": "min", "min": PRE_MIN_RSI_CHANGE},
    "compression_score": {"type": "min", "min": PRE_MIN_COMPRESSION_SCORE},
    "whale_candle_count": {"type": "min", "min": PRE_MIN_WHALE_CANDLE_COUNT},
    "breakout_distance_pct": {"type": "range", "min": PRE_MIN_BREAKOUT_DISTANCE, "max": PRE_MAX_BREAKOUT_DISTANCE},
    "trend_age": {"type": "range", "min": PRE_MIN_TREND_AGE, "max": PRE_MAX_TREND_AGE},
    "range_pct": {"type": "range", "min": PRE_MIN_RANGE_PCT, "max": PRE_MAX_RANGE_PCT},
    "btc_4h_change_pct": {"type": "min", "min": PRE_BTC_4H_MIN_CHANGE},
}

SHEET_COLOR_RED = "#f4cccc"
SHEET_COLOR_YELLOW = "#fff2cc"
SHEET_COLOR_GREEN = "#d9ead3"
SHEET_COLOR_HEADER = "#cfe2f3"
SHEET_COLOR_PRE_SIGNAL_ROW = "#e2f0d9"
PRE_SIGNAL_WARN_LOW_RATIO = 0.7
PRE_SIGNAL_WARN_HIGH_RATIO = 1.3
PRE_SIGNAL_MIN_THRESHOLD_FLOOR = 1e-9
MISSING_SENTINEL_NEG = -999.0
PRE_SIGNAL_WARNING_EMA_FAST_HIGH_RISK_MAX = 0.0
PRE_SIGNAL_WARNING_EMA_FAST_CAUTION_MAX = 0.2
PRE_SIGNAL_WARNING_EMA_SLOW_HIGH_RISK_MAX = 0.0
PRE_SIGNAL_WARNING_EMA_SLOW_CAUTION_MAX = 0.1


def _hex_to_rgb01(hex_color: str) -> Tuple[float, float, float]:
    hx = str(hex_color or "").strip()
    if len(hx) == 7 and hx.startswith("#"):
        return (
            int(hx[1:3], 16) / 255.0,
            int(hx[3:5], 16) / 255.0,
            int(hx[5:7], 16) / 255.0,
        )
    return (1.0, 1.0, 1.0)


def _col_to_a1(col_idx: int) -> str:
    col_idx = int(max(1, col_idx))
    letters = []
    while col_idx > 0:
        col_idx, rem = divmod(col_idx - 1, 26)
        letters.append(chr(65 + rem))
    return "".join(reversed(letters))


def _pre_signal_metric_color(metric: str, value: float) -> str:
    if metric == "projected_24h_volume":
        v = _vt_safe_float(value, 0.0)
        if v >= PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME:
            return SHEET_COLOR_GREEN
        if v >= PRE_SIGNAL_PROJECTED_COLOR_YELLOW_MIN:
            return SHEET_COLOR_YELLOW
        return SHEET_COLOR_RED
    if metric == "volume_growth_factor":
        v = _vt_safe_float(value, 0.0)
        if v >= 3.0:
            return SHEET_COLOR_GREEN
        if v >= 1.5:
            return SHEET_COLOR_YELLOW
        return SHEET_COLOR_RED
    if metric == "ema_fast_slope":
        v = _vt_safe_float(value, 0.0)
        if v < PRE_SIGNAL_WARNING_EMA_FAST_HIGH_RISK_MAX:
            return SHEET_COLOR_RED
        if v < PRE_SIGNAL_WARNING_EMA_FAST_CAUTION_MAX:
            return SHEET_COLOR_YELLOW
        return SHEET_COLOR_GREEN
    if metric == "ema_slow_slope":
        v = _vt_safe_float(value, 0.0)
        if v < PRE_SIGNAL_WARNING_EMA_SLOW_HIGH_RISK_MAX:
            return SHEET_COLOR_RED
        if v < PRE_SIGNAL_WARNING_EMA_SLOW_CAUTION_MAX:
            return SHEET_COLOR_YELLOW
        return SHEET_COLOR_GREEN
    rule = PRE_SIGNAL_EXPORT_RULES.get(metric)
    if not rule:
        return SHEET_COLOR_RED
    v = _vt_safe_float(value, 0.0)
    if rule["type"] == "min":
        thr = max(PRE_SIGNAL_MIN_THRESHOLD_FLOOR, _vt_safe_float(rule.get("min"), 0.0))
        if v >= thr:
            return SHEET_COLOR_GREEN
        if v >= thr * PRE_SIGNAL_WARN_LOW_RATIO:
            return SHEET_COLOR_YELLOW
        return SHEET_COLOR_RED
    if rule["type"] == "max":
        thr = _vt_safe_float(rule.get("max"), 0.0)
        if v <= thr:
            return SHEET_COLOR_GREEN
        if v <= thr * PRE_SIGNAL_WARN_HIGH_RATIO:
            return SHEET_COLOR_YELLOW
        return SHEET_COLOR_RED
    mn = _vt_safe_float(rule.get("min"), 0.0)
    mx = _vt_safe_float(rule.get("max"), 0.0)
    low_soft = mn * PRE_SIGNAL_WARN_LOW_RATIO
    high_soft = mx * PRE_SIGNAL_WARN_HIGH_RATIO
    if mn <= v <= mx:
        return SHEET_COLOR_GREEN
    if low_soft <= v <= high_soft:
        return SHEET_COLOR_YELLOW
    return SHEET_COLOR_RED


def _build_pre_signal_proximity(record: dict) -> dict:
    colors = {}
    pass_count = near_count = fail_count = 0
    reject = []
    for metric in PRE_SIGNAL_EXPORT_RULES.keys():
        color = _pre_signal_metric_color(metric, record.get(metric))
        colors[metric] = color
        if color == SHEET_COLOR_GREEN:
            pass_count += 1
        elif color == SHEET_COLOR_YELLOW:
            near_count += 1
        else:
            fail_count += 1
            reject.append(metric)
    quality = calculate_pre_signal_quality_score(record)
    return {
        "metric_colors": colors,
        "pass_count": pass_count,
        "near_count": near_count,
        "fail_count": fail_count,
        "pre_signal_score": quality["score"],
        "score_breakdown": quality["breakdown"],
        "parameter_score": quality["parameter_score"],
        "day_bonus": quality["day_bonus"],
        "hour_bonus": quality["hour_bonus"],
        "score_penalty": quality["penalty"],
        "istanbul_weekday": quality["istanbul_weekday"],
        "istanbul_hour": quality["istanbul_hour"],
        "reject_reasons": reject,
    }


def _build_pre_signal_volume_insight_colors(record: dict) -> dict:
    return {
        "projected_24h_volume": _pre_signal_metric_color("projected_24h_volume", record.get("projected_24h_volume")),
        "volume_growth_factor": _pre_signal_metric_color("volume_growth_factor", record.get("volume_growth_factor")),
    }


def load_pre_signal_live_state():
    data = safe_load(PRE_SIGNAL_LIVE_STATE_FILE, [])
    return data if isinstance(data, list) else []


def save_pre_signal_live_state(data):
    safe_save(PRE_SIGNAL_LIVE_STATE_FILE, data if isinstance(data, list) else [])


def append_pre_signal_live_state(record: dict):
    data = load_pre_signal_live_state()
    data.append(record)
    cutoff = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)
    kept = []
    for item in data:
        ts = _parse_iso_utc(item.get("scan_time") or item.get("signal_time"))
        if ts and ts >= cutoff:
            kept.append(item)
    save_pre_signal_live_state(kept)


def load_pump_watch_records():
    data = safe_load(PUMP_WATCH_FILE, [])
    return data if isinstance(data, list) else []


def save_pump_watch_records(data):
    safe_save(PUMP_WATCH_FILE, data if isinstance(data, list) else [])


def _fetch_all_usdt_perpetual_tickers() -> List[dict]:
    try:
        info = requests.get(BINANCE_FAPI + "/fapi/v1/exchangeInfo", timeout=10).json()
        valid_symbols = {
            s.get("symbol") for s in info.get("symbols", [])
            if s.get("quoteAsset") == "USDT"
            and s.get("contractType") == "PERPETUAL"
            and s.get("status") == "TRADING"
        }
        tickers = requests.get(BINANCE_FAPI + "/fapi/v1/ticker/24hr", timeout=15).json()
        return [t for t in tickers if isinstance(t, dict) and t.get("symbol") in valid_symbols]
    except Exception as e:
        log(f"[PUMP WATCH TICKER ERR] {e}")
        return []


def _find_pre_signal_before_pump(symbol: str, pump_time_iso: str) -> dict:
    pump_dt = _parse_iso_utc(pump_time_iso)
    if not symbol or not pump_dt:
        return {"pre_signal_before_pump": False}
    earliest = None
    state_records = load_pre_signal_live_state()
    if not state_records:
        state_records = (load_pre_signal_scan_log() or [])[-5000:]
    for rec in state_records:
        if not isinstance(rec, dict) or rec.get("symbol") != symbol:
            continue
        if not bool(rec.get("would_pre_signal", rec.get("pre_signal", False))):
            continue
        ts = _parse_iso_utc(rec.get("scan_time") or rec.get("signal_time"))
        if ts and ts < pump_dt and (earliest is None or ts < earliest):
            earliest = ts
    if earliest is None:
        for rec in load_pre_signals():
            if not isinstance(rec, dict) or rec.get("symbol") != symbol:
                continue
            ts = _parse_iso_utc(rec.get("signal_time"))
            if ts and ts < pump_dt and (earliest is None or ts < earliest):
                earliest = ts
    if earliest is None:
        return {"pre_signal_before_pump": False}
    hours = round((pump_dt - earliest).total_seconds() / 3600.0, 4)
    return {
        "pre_signal_before_pump": True,
        "pre_signal_before_pump_time": earliest.isoformat(),
        "hours_pre_signal_to_20pct": max(0.0, hours),
    }


def _build_pump_watch_snapshot(ticker: dict, btc_ctx: dict, scan_time_iso: str) -> Optional[dict]:
    symbol = ticker.get("symbol")
    if not symbol:
        return None
    quote_volume = _vt_safe_float(ticker.get("quoteVolume"), 0.0)
    daily_change_pct = _vt_safe_float(ticker.get("priceChangePercent"), 0.0)
    last_price = _vt_safe_float(ticker.get("lastPrice"), 0.0)
    kl = futures_get_klines(symbol, PUMP_WATCH_TIMEFRAME, PUMP_WATCH_LOOKBACK_CANDLES + 5)
    metrics = _compute_pre_signal_metrics(symbol, quote_volume, kl, btc_ctx)
    if not metrics:
        return None
    snap = {
        "scan_time": scan_time_iso,
        "symbol": symbol,
        "daily_change_pct": round(daily_change_pct, 4),
        "quote_volume": round(quote_volume, 2),
        "last_price": round(last_price, 8),
        **metrics,
    }
    decision = evaluate_pre_signal_thresholds(snap)
    proximity = _build_pre_signal_proximity(snap)
    reject_reasons = proximity["reject_reasons"]
    if not reject_reasons:
        reject_reasons = [c["metric"] for c in decision.get("checks", []) if not c.get("passed")]
    snap["pre_signal_score"] = proximity["pre_signal_score"]
    snap["would_pre_signal"] = bool(decision.get("is_pre_signal"))
    snap["reject_reasons"] = reject_reasons
    snap["pass_count"] = proximity["pass_count"]
    snap["near_count"] = proximity["near_count"]
    snap["fail_count"] = proximity["fail_count"]
    return snap


def _upsert_pump_watch_record(snapshot: dict):
    date_key = datetime.now(timezone.utc).date().isoformat()
    symbol = snapshot.get("symbol")
    if not symbol:
        return
    records = load_pump_watch_records()
    target_idx = None
    for i, rec in enumerate(records):
        if isinstance(rec, dict) and rec.get("date") == date_key and rec.get("symbol") == symbol:
            target_idx = i
            break
    if target_idx is None:
        base = {
            "date": date_key,
            "symbol": symbol,
            "first_detected_time": snapshot.get("scan_time"),
            "last_update_time": snapshot.get("scan_time"),
            "daily_change_pct_first": snapshot.get("daily_change_pct"),
            "max_daily_change_pct": snapshot.get("daily_change_pct"),
            "snapshot_count": 1,
            "latest_snapshot": {
                "daily_change_pct": snapshot.get("daily_change_pct"),
                "quote_volume": snapshot.get("quote_volume"),
                "last_price": snapshot.get("last_price"),
                "price_change_4h_pct": snapshot.get("price_change_4h_pct"),
                "volume_change_4h_pct": snapshot.get("volume_change_4h_pct"),
                "avg_volume_ratio": snapshot.get("avg_volume_ratio"),
                "max_volume_ratio": snapshot.get("max_volume_ratio"),
                "ema_fast_slope": snapshot.get("ema_fast_slope"),
                "ema_slow_slope": snapshot.get("ema_slow_slope"),
                "rsi_change": snapshot.get("rsi_change"),
                "compression_score": snapshot.get("compression_score"),
                "whale_candle_count": snapshot.get("whale_candle_count"),
                "btc_4h_change_pct": snapshot.get("btc_4h_change_pct"),
                "pre_signal_score": snapshot.get("pre_signal_score"),
                "would_pre_signal": snapshot.get("would_pre_signal"),
                "reject_reasons": snapshot.get("reject_reasons", []),
            },
            "max_values": {
                "max_price_change_4h_pct": snapshot.get("price_change_4h_pct"),
                "max_volume_ratio": snapshot.get("max_volume_ratio"),
                "max_rsi_change": snapshot.get("rsi_change"),
                "max_compression_score": snapshot.get("compression_score"),
                "max_whale_candle_count": snapshot.get("whale_candle_count"),
            },
        }
        base.update(_find_pre_signal_before_pump(symbol, snapshot.get("scan_time")))
        records.append(base)
    else:
        rec = records[target_idx]
        rec["last_update_time"] = snapshot.get("scan_time")
        rec["last_price"] = snapshot.get("last_price")
        rec["snapshot_count"] = int(rec.get("snapshot_count", 0)) + 1
        rec["max_daily_change_pct"] = max(_vt_safe_float(rec.get("max_daily_change_pct"), MISSING_SENTINEL_NEG), _vt_safe_float(snapshot.get("daily_change_pct"), MISSING_SENTINEL_NEG))
        rec.setdefault("max_values", {})
        rec["max_values"]["max_price_change_4h_pct"] = max(_vt_safe_float(rec["max_values"].get("max_price_change_4h_pct"), MISSING_SENTINEL_NEG), _vt_safe_float(snapshot.get("price_change_4h_pct"), MISSING_SENTINEL_NEG))
        rec["max_values"]["max_volume_ratio"] = max(_vt_safe_float(rec["max_values"].get("max_volume_ratio"), MISSING_SENTINEL_NEG), _vt_safe_float(snapshot.get("max_volume_ratio"), MISSING_SENTINEL_NEG))
        rec["max_values"]["max_rsi_change"] = max(_vt_safe_float(rec["max_values"].get("max_rsi_change"), MISSING_SENTINEL_NEG), _vt_safe_float(snapshot.get("rsi_change"), MISSING_SENTINEL_NEG))
        rec["max_values"]["max_compression_score"] = max(_vt_safe_float(rec["max_values"].get("max_compression_score"), MISSING_SENTINEL_NEG), _vt_safe_float(snapshot.get("compression_score"), MISSING_SENTINEL_NEG))
        rec["max_values"]["max_whale_candle_count"] = max(_vt_safe_float(rec["max_values"].get("max_whale_candle_count"), MISSING_SENTINEL_NEG), _vt_safe_float(snapshot.get("whale_candle_count"), MISSING_SENTINEL_NEG))
        rec["latest_snapshot"] = {
            "daily_change_pct": snapshot.get("daily_change_pct"),
            "quote_volume": snapshot.get("quote_volume"),
            "last_price": snapshot.get("last_price"),
            "price_change_4h_pct": snapshot.get("price_change_4h_pct"),
            "volume_change_4h_pct": snapshot.get("volume_change_4h_pct"),
            "avg_volume_ratio": snapshot.get("avg_volume_ratio"),
            "max_volume_ratio": snapshot.get("max_volume_ratio"),
            "ema_fast_slope": snapshot.get("ema_fast_slope"),
            "ema_slow_slope": snapshot.get("ema_slow_slope"),
            "rsi_change": snapshot.get("rsi_change"),
            "compression_score": snapshot.get("compression_score"),
            "whale_candle_count": snapshot.get("whale_candle_count"),
            "btc_4h_change_pct": snapshot.get("btc_4h_change_pct"),
            "pre_signal_score": snapshot.get("pre_signal_score"),
            "would_pre_signal": snapshot.get("would_pre_signal"),
            "reject_reasons": snapshot.get("reject_reasons", []),
        }
    save_pump_watch_records(records)


def run_pump_watch_scan():
    if not PUMP_WATCH_ENABLED:
        return
    btc_ctx = _fetch_btc_context()
    scan_time_iso = _vt_now_iso()
    found = 0
    for ticker in _fetch_all_usdt_perpetual_tickers():
        if _vt_safe_float(ticker.get("priceChangePercent"), 0.0) < PUMP_WATCH_DAILY_GAIN_THRESHOLD:
            continue
        snap = _build_pump_watch_snapshot(ticker, btc_ctx, scan_time_iso)
        if not snap:
            continue
        append_pre_signal_live_state(snap)
        _upsert_pump_watch_record(snap)
        found += 1
    log(f"[PUMP WATCH] detected={found} threshold={PUMP_WATCH_DAILY_GAIN_THRESHOLD}")


def send_pump_watch_report_if_due():
    now_ts = now_ts_s()
    if now_ts - int(STATE.get("last_pump_watch_report_ts", 0)) < int(PUMP_WATCH_REPORT_INTERVAL_HOURS * 3600):
        return
    cutoff = datetime.now(timezone.utc) - timedelta(hours=PUMP_WATCH_REPORT_INTERVAL_HOURS)
    rows = []
    for rec in load_pump_watch_records():
        if not isinstance(rec, dict):
            continue
        upd = _parse_iso_utc(rec.get("last_update_time"))
        if upd and upd >= cutoff:
            rows.append(rec)
    rows.sort(key=lambda x: _vt_safe_float(x.get("max_daily_change_pct"), MISSING_SENTINEL_NEG), reverse=True)
    count = len(rows)
    symbols = [r.get("symbol") for r in rows]
    pre_signal_before_count = sum(1 for r in rows if r.get("pre_signal_before_pump"))
    avg_compression = _avg([_vt_safe_float((r.get("latest_snapshot") or {}).get("compression_score"), 0.0) for r in rows]) or 0.0
    avg_rsi_change = _avg([_vt_safe_float((r.get("latest_snapshot") or {}).get("rsi_change"), 0.0) for r in rows]) or 0.0
    avg_max_vol = _avg([_vt_safe_float((r.get("max_values") or {}).get("max_volume_ratio"), 0.0) for r in rows]) or 0.0
    avg_whale = _avg([_vt_safe_float((r.get("max_values") or {}).get("max_whale_candle_count"), 0.0) for r in rows]) or 0.0
    reject_counts = {}
    for r in rows:
        reasons = ((r.get("latest_snapshot") or {}).get("reject_reasons")) or []
        for reason in reasons:
            reject_counts[reason] = reject_counts.get(reason, 0) + 1
    top_reasons = dict(sorted(reject_counts.items(), key=lambda kv: kv[1], reverse=True)[:10])
    summary = {
        "report_time": _vt_now_iso(),
        "period_hours": PUMP_WATCH_REPORT_INTERVAL_HOURS,
        "pump_20plus_count": count,
        "symbols": symbols,
        "pre_signal_before_pump_count": pre_signal_before_count,
        "avg_compression_score": avg_compression,
        "avg_rsi_change": avg_rsi_change,
        "avg_max_volume_ratio": avg_max_vol,
        "avg_whale_candle_count": avg_whale,
        "top_pumps": [{"symbol": r.get("symbol"), "max_daily_change_pct": r.get("max_daily_change_pct")} for r in rows[:5]],
        "common_reject_reasons": top_reasons,
    }
    safe_save(PUMP_WATCH_DAILY_SUMMARY_FILE, summary)
    msg_lines = [
        "🚀 PUMP WATCH REPORT",
        "",
        f"Period: Last {int(PUMP_WATCH_REPORT_INTERVAL_HOURS)}h",
        "",
        f"20%+ coins: {count}",
        "",
        "Top Pump Coins:",
    ]
    for i, r in enumerate(rows[:5], start=1):
        msg_lines.append(f"{i}. {r.get('symbol')} %{round(_vt_safe_float(r.get('max_daily_change_pct'), 0.0), 2)}")
    msg_lines += [
        "",
        "Pre-signal before pump:",
        f"{pre_signal_before_count}/{count}",
        "",
        "Avg Compression:",
        f"{round(_vt_safe_float(avg_compression, 0.0), 3)}",
        "",
        "Avg RSI Change:",
        f"{round(_vt_safe_float(avg_rsi_change, 0.0), 3)}",
        "",
        "Avg Max Volume Ratio:",
        f"{round(_vt_safe_float(avg_max_vol, 0.0), 3)}",
        "",
        "Avg Whale Candle:",
        f"{round(_vt_safe_float(avg_whale, 0.0), 3)}",
        "",
        "Most common reject reasons:",
    ]
    top_three_reasons = sorted(reject_counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
    for i, (reason, rcnt) in enumerate(top_three_reasons, start=1):
        msg_lines.append(f"{i}. {reason} {rcnt}")
    if not top_three_reasons:
        msg_lines.append("1. NONE 0")
    tg_send("\n".join(msg_lines))
    STATE["last_pump_watch_report_ts"] = now_ts
    log("[PUMP WATCH REPORT] sent")


def generate_pump_watch_summary_and_report_if_due():
    send_pump_watch_report_if_due()


def load_open_pre_signal_performance():
    data = safe_load(OPEN_PRE_SIGNAL_PERFORMANCE_FILE, [])
    return data if isinstance(data, list) else []


def save_open_pre_signal_performance(data):
    safe_save(OPEN_PRE_SIGNAL_PERFORMANCE_FILE, data if isinstance(data, list) else [])


def load_closed_pre_signal_performance():
    data = safe_load(CLOSED_PRE_SIGNAL_PERFORMANCE_FILE, [])
    return data if isinstance(data, list) else []


def save_closed_pre_signal_performance(data):
    safe_save(CLOSED_PRE_SIGNAL_PERFORMANCE_FILE, data if isinstance(data, list) else [])


def create_pre_signal_performance_record(signal: dict, context: dict):
    symbol = signal.get("symbol")
    entry_price = _vt_safe_float(signal.get("entry_price"), 0.0)
    signal_time = signal.get("signal_time") or _vt_now_iso()
    direction = str(signal.get("direction") or "LONG").upper()
    if not symbol or entry_price <= 0:
        return
    trade_id = signal.get("trade_id") or _generate_trade_id(symbol)
    rec = {
        "id": trade_id,
        "trade_id": trade_id,
        "type": "PRE_SIGNAL",
        "symbol": symbol,
        "direction": direction,
        "entry_price": round(entry_price, 8),
        "signal_time": signal_time,
        "status": "OPEN",
        "tp_levels": {},
        "max_price_seen": round(entry_price, 8),
        "min_price_seen": round(entry_price, 8),
        "max_profit_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "current_profit_pct": 0.0,
        "max_reached_tp_level": None,
        "minutes_open": 0.0,
        "bars_open": 0,
        "hours_open": 0.0,
        "last_price": round(entry_price, 8),
        "last_update_time": signal_time,
        "first_whale_candle_time": context.get("first_whale_candle_time"),
        "last_whale_candle_time": context.get("last_whale_candle_time"),
        "telegram_message": signal.get("telegram_message"),
        "pre_signal_context": context,
    }
    for tp_name, tp_pct in PRE_TP_LEVELS.items():
        rec[f"hit_{tp_name}"] = False
        rec[f"time_to_{tp_name}_min"] = None
        rec[f"minutes_first_whale_to_{tp_name}"] = None
        rec["tp_levels"][tp_name] = {
            "target_pct": tp_pct,
            "target_price": round(entry_price * (1.0 + tp_pct), 8),
            "hit": False,
            "hit_time": None,
            "time_to_hit_min": None,
            "bars_to_hit": None,
            "hours_to_hit": None,
            "minutes_first_whale_to_hit": None,
            "bars_first_whale_to_hit": None,
        }
    open_data = load_open_pre_signal_performance()
    open_data.append(rec)
    save_open_pre_signal_performance(open_data)


def _calc_profit_pct(entry_price: float, current_price: float, direction: str) -> float:
    entry = _vt_safe_float(entry_price, 0.0)
    current = _vt_safe_float(current_price, 0.0)
    if entry <= 0 or current <= 0:
        return 0.0
    if str(direction).upper() == "SHORT":
        return ((entry - current) / entry) * 100.0
    return ((current - entry) / entry) * 100.0


def _max_reached_tp_level(levels: dict) -> Optional[str]:
    hit_levels = [tp_name for tp_name in PRE_TP_LEVEL_KEYS if bool((levels.get(tp_name) or {}).get("hit"))]
    return hit_levels[-1] if hit_levels else None


def update_open_pre_signal_performance():
    open_data = load_open_pre_signal_performance()
    if not open_data:
        log("[PRE PERF] open=0")
        return
    now_dt = datetime.now(timezone.utc)
    changed = False
    for rec in open_data:
        symbol = rec.get("symbol")
        entry = _vt_safe_float(rec.get("entry_price"), 0.0)
        direction = str(rec.get("direction") or "LONG").upper()
        if not symbol or entry <= 0:
            continue
        signal_dt = _parse_iso_utc(rec.get("signal_time")) or now_dt
        elapsed_hours = max(0.0, (now_dt - signal_dt).total_seconds() / 3600.0)
        rec["status"] = "OPEN"
        rec["hours_open"] = round(elapsed_hours, 4)
        rec["minutes_open"] = round(elapsed_hours * MINUTES_PER_HOUR, 2)
        rec["bars_open"] = int(round((elapsed_hours * MINUTES_PER_HOUR) / PRE_SIGNAL_BAR_INTERVAL_MINUTES))
        changed = True
        current = _vt_safe_float(futures_get_price(symbol), 0.0)
        if current <= 0:
            continue
        rec["last_price"] = round(current, 8)
        rec["last_update_time"] = now_dt.isoformat()
        rec["max_price_seen"] = round(max(_vt_safe_float(rec.get("max_price_seen"), entry), current), 8)
        rec["min_price_seen"] = round(min(_vt_safe_float(rec.get("min_price_seen"), entry), current), 8)
        max_profit_price = rec["min_price_seen"] if direction == "SHORT" else rec["max_price_seen"]
        drawdown_price = rec["max_price_seen"] if direction == "SHORT" else rec["min_price_seen"]
        rec["max_profit_pct"] = round(_calc_profit_pct(entry, max_profit_price, direction), 6)
        rec["max_drawdown_pct"] = round(min(0.0, _calc_profit_pct(entry, drawdown_price, direction)), 6)
        rec["current_profit_pct"] = round(_calc_profit_pct(entry, current, direction), 6)
        first_whale_dt = _parse_iso_utc(rec.get("first_whale_candle_time"))
        for tp_name, tp_data in (rec.get("tp_levels") or {}).items():
            if tp_data.get("hit"):
                continue
            target_price = _vt_safe_float(tp_data.get("target_price"), 0.0)
            hit_tp = current >= target_price if direction != "SHORT" else current <= target_price
            if target_price <= 0 or not hit_tp:
                continue
            tp_data["hit"] = True
            tp_data["hit_time"] = now_dt.isoformat()
            tp_data["hours_to_hit"] = round(elapsed_hours, 4)
            tp_data["time_to_hit_min"] = round(elapsed_hours * MINUTES_PER_HOUR, 2)
            tp_data["bars_to_hit"] = int(round((elapsed_hours * MINUTES_PER_HOUR) / PRE_SIGNAL_BAR_INTERVAL_MINUTES))
            if first_whale_dt:
                mins = max(0.0, (now_dt - first_whale_dt).total_seconds() / 60.0)
                tp_data["minutes_first_whale_to_hit"] = round(mins, 2)
                tp_data["bars_first_whale_to_hit"] = int(round(mins / PRE_SIGNAL_BAR_INTERVAL_MINUTES))
            rec[f"minutes_first_whale_to_{tp_name}"] = tp_data.get("minutes_first_whale_to_hit")
            rec[f"bars_first_whale_to_{tp_name}"] = tp_data.get("bars_first_whale_to_hit")
            rec[f"hit_{tp_name}"] = True
            rec[f"time_to_{tp_name}_min"] = tp_data.get("time_to_hit_min")
        rec["max_reached_tp_level"] = _max_reached_tp_level(rec.get("tp_levels") or {})
        if rec["max_reached_tp_level"]:
            rec["status"] = "HIT_TP"
    if changed:
        save_open_pre_signal_performance(open_data)
    log(f"[PRE PERF] open={len(open_data)}")


def close_finished_pre_signal_performance():
    open_data = load_open_pre_signal_performance()
    if not open_data:
        log(f"[PRE PERF] closed={len(load_closed_pre_signal_performance())}")
        return
    now_dt = datetime.now(timezone.utc)
    still_open, closed_now = [], []
    for rec in open_data:
        signal_dt = _parse_iso_utc(rec.get("signal_time")) or now_dt
        elapsed_hours = max(0.0, (now_dt - signal_dt).total_seconds() / 3600.0)
        rec["hours_open"] = round(elapsed_hours, 4)
        rec["minutes_open"] = round(elapsed_hours * MINUTES_PER_HOUR, 2)
        rec["bars_open"] = int(round((elapsed_hours * MINUTES_PER_HOUR) / PRE_SIGNAL_BAR_INTERVAL_MINUTES))
        levels = rec.get("tp_levels") or {}
        all_hit = bool(levels) and all(bool(v.get("hit")) for v in levels.values())
        expired = elapsed_hours >= PRE_SIGNAL_MAX_TRACK_HOURS
        if not all_hit and not expired:
            still_open.append(rec)
            continue
        hit_count = sum(1 for v in levels.values() if bool(v.get("hit")))
        total_levels = max(1, len(levels))
        rec["status"] = "HIT_TP" if hit_count > 0 else "CLOSED_TIMEOUT"
        rec["close_time"] = now_dt.isoformat()
        rec["close_price"] = rec.get("last_price")
        rec["profit_pct"] = rec.get("max_profit_pct")
        rec["total_hours_tracked"] = round(elapsed_hours, 4)
        rec["max_reached_tp_level"] = _max_reached_tp_level(levels)
        if all_hit:
            rec["final_status"] = "ALL_TP_HIT"
        elif expired and hit_count == 0:
            rec["final_status"] = "EXPIRED_24H"
        elif expired and hit_count < total_levels:
            rec["final_status"] = "PARTIAL_TP_HIT"
        else:
            rec["final_status"] = "NO_TP_HIT"
        closed_now.append(rec)
    if closed_now:
        closed = load_closed_pre_signal_performance()
        closed.extend(closed_now)
        save_closed_pre_signal_performance(closed)
        closed_count = len(closed)
    else:
        closed_count = len(load_closed_pre_signal_performance())
    save_open_pre_signal_performance(still_open)
    log(f"[PRE PERF] closed={closed_count}")


def generate_pre_signal_performance_summary():
    open_records = [r for r in load_open_pre_signal_performance() if isinstance(r, dict)]
    closed = [r for r in load_closed_pre_signal_performance() if isinstance(r, dict)]
    all_records = closed + open_records
    total = len(all_records)
    summary = {
        "generated_at": _vt_now_iso(),
        "total_pre_signals": total,
        "open_count": len(open_records),
        "closed_count": len(closed),
    }
    avg_max_profit_vals = []
    whale_to_tp_minutes = []
    for tp_name in PRE_TP_LEVEL_KEYS:
        hit_items = []
        for rec in all_records:
            lv = (rec.get("tp_levels") or {}).get(tp_name) or {}
            if lv.get("hit"):
                hit_items.append(lv)
                if lv.get("minutes_first_whale_to_hit") is not None:
                    whale_to_tp_minutes.append(_vt_safe_float(lv.get("minutes_first_whale_to_hit"), 0.0))
        hit_count = len(hit_items)
        summary[tp_name] = {
            "hit_count": hit_count,
            "hit_rate": round((hit_count / total) * 100.0, 4) if total > 0 else 0.0,
            "avg_hours_to_hit": _avg([_vt_safe_float(x.get("hours_to_hit"), 0.0) for x in hit_items]) or 0.0,
            "avg_bars_to_hit": _avg([_vt_safe_float(x.get("bars_to_hit"), 0.0) for x in hit_items]) or 0.0,
        }
    for rec in all_records:
        avg_max_profit_vals.append(_vt_safe_float(rec.get("max_profit_pct"), 0.0))
    summary["avg_max_profit_pct"] = _avg(avg_max_profit_vals) or 0.0
    summary["avg_whale_to_tp_minutes"] = _avg(whale_to_tp_minutes) or 0.0
    safe_save(PRE_SIGNAL_PERFORMANCE_SUMMARY_FILE, summary)
    log("[PRE PERF] summary updated")
    return summary


def export_pre_signal_ai_analysis_files():
    open_records = [r for r in load_open_pre_signal_performance() if isinstance(r, dict)]
    closed_records = [r for r in load_closed_pre_signal_performance() if isinstance(r, dict)]
    all_records = open_records + closed_records
    signals_with_context = []
    tp_tracking = []

    for rec in all_records:
        trade_id = rec.get("trade_id") or rec.get("id")
        context = rec.get("pre_signal_context") if isinstance(rec.get("pre_signal_context"), dict) else {}
        signal_row = {
            "trade_id": trade_id,
            "symbol": rec.get("symbol"),
            "direction": rec.get("direction", "LONG"),
            "signal_time": rec.get("signal_time"),
            "entry_price": rec.get("entry_price"),
            "telegram_message": rec.get("telegram_message"),
            "pre_signal_context": context,
        }
        signals_with_context.append(signal_row)

        track_row = {
            "trade_id": trade_id,
            "symbol": rec.get("symbol"),
            "direction": rec.get("direction", "LONG"),
            "signal_time": rec.get("signal_time"),
            "entry_price": rec.get("entry_price"),
            "status": rec.get("status", "OPEN"),
            "max_reached_tp_level": rec.get("max_reached_tp_level"),
            "max_profit_pct": _vt_safe_float(rec.get("max_profit_pct"), 0.0),
            "max_drawdown_pct": _vt_safe_float(rec.get("max_drawdown_pct"), 0.0),
            "current_profit_pct": _vt_safe_float(rec.get("current_profit_pct"), 0.0),
            "minutes_open": _vt_safe_float(rec.get("minutes_open"), 0.0),
            "bars_open": int(_vt_safe_float(rec.get("bars_open"), 0)),
        }
        levels = rec.get("tp_levels") or {}
        for tp_name in PRE_TP_LEVEL_KEYS:
            lv = levels.get(tp_name) or {}
            track_row[f"hit_{tp_name}"] = bool(lv.get("hit", rec.get(f"hit_{tp_name}", False)))
            track_row[f"time_to_{tp_name}_min"] = lv.get("time_to_hit_min", rec.get(f"time_to_{tp_name}_min"))
        tp_tracking.append(track_row)

    safe_save(SIGNALS_WITH_CONTEXT_FILE, signals_with_context)
    safe_save(OPEN_POSITIONS_JSON_FILE, open_records)
    safe_save(TP_TRACKING_FILE, tp_tracking)

    def _maybe_float(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _avg_from_records(records: List[dict], fn) -> float:
        vals = [_maybe_float(fn(r)) for r in records]
        clean = [v for v in vals if v is not None]
        return round(float(np.mean(clean)), 6) if clean else 0.0

    per_tp_stats = {}
    total = len(all_records)
    for tp_name in PRE_TP_LEVEL_KEYS:
        reached = [r for r in all_records if bool((r.get("tp_levels") or {}).get(tp_name, {}).get("hit"))]
        per_tp_stats[tp_name] = {
            "trade_count": total,
            "reach_count": len(reached),
            "reach_rate_pct": round((len(reached) / total) * 100.0, 4) if total > 0 else 0.0,
            "avg_time_to_hit_min": _avg_from_records(reached, lambda r: ((r.get("tp_levels") or {}).get(tp_name) or {}).get("time_to_hit_min")),
            "avg_rsi": _avg_from_records(reached, lambda r: (r.get("pre_signal_context") or {}).get("rsi_end")),
            "avg_volume_ratio": _avg_from_records(reached, lambda r: (r.get("pre_signal_context") or {}).get("avg_volume_ratio")),
            "avg_breakout_distance_pct": _avg_from_records(reached, lambda r: (r.get("pre_signal_context") or {}).get("breakout_distance_pct")),
            "avg_trend_age": _avg_from_records(reached, lambda r: (r.get("pre_signal_context") or {}).get("trend_age")),
            "avg_ema_fast_slope": _avg_from_records(reached, lambda r: (r.get("pre_signal_context") or {}).get("ema_fast_slope")),
            "avg_ema_slow_slope": _avg_from_records(reached, lambda r: (r.get("pre_signal_context") or {}).get("ema_slow_slope")),
            "btc_alignment_success_rate_pct": round(
                (sum(1 for r in reached if str((r.get("pre_signal_context") or {}).get("btc_alignment_with_signal", "")).upper() == "YES") / len(reached)) * 100.0,
                4,
            ) if reached else 0.0,
        }

    ai_analysis_ready = {
        "generated_at": _vt_now_iso(),
        "total_trades": total,
        "open_count": len(open_records),
        "hit_tp_count": sum(1 for r in all_records if str(r.get("status")).upper() == "HIT_TP"),
        "closed_timeout_count": sum(1 for r in all_records if str(r.get("status")).upper() == "CLOSED_TIMEOUT"),
        "tp_level_stats": per_tp_stats,
        "trades": tp_tracking,
    }
    safe_save(AI_ANALYSIS_READY_FILE, ai_analysis_ready)


def send_pre_signal_performance_report():
    today = datetime.now(timezone.utc).date().isoformat()
    if STATE.get("last_pre_signal_performance_report_date") == today:
        return
    summary = generate_pre_signal_performance_summary()
    total = int(summary.get("total_pre_signals", 0))
    msg = [
        "📊 PRE-SIGNAL PERFORMANCE REPORT",
        "",
        f"Total PRE-SIGNAL: {total}",
        "",
    ]
    for tp_name, label in [
        ("tp_0_6", "TP 0.6%"),
        ("tp_0_8", "TP 0.8%"),
        ("tp_1_0", "TP 1.0%"),
        ("tp_1_2", "TP 1.2%"),
        ("tp_1_4", "TP 1.4%"),
        ("tp_1_6", "TP 1.6%"),
    ]:
        tp = summary.get(tp_name, {})
        msg += [
            f"{label}:",
            f"Hit: {int(_vt_safe_float(tp.get('hit_count'), 0))}",
            f"Rate: %{round(_vt_safe_float(tp.get('hit_rate'), 0.0), 2)}",
            f"Avg Time: {round(_vt_safe_float(tp.get('avg_hours_to_hit'), 0.0), 3)}",
            "",
        ]
    msg += [
        "Avg Max Profit:",
        f"{round(_vt_safe_float(summary.get('avg_max_profit_pct'), 0.0), 4)}",
    ]
    tg_send("\n".join(msg))
    STATE["last_pre_signal_performance_report_date"] = today


def _apply_pre_signal_test_formatting(ws, rows_payload: List[dict], columns: List[str]) -> None:
    if not PRE_SIGNAL_TEST_FORMAT_ENABLED or not FORMATTING_AVAILABLE:
        return
    if gspread_formatting is None:
        return
    CellFormat = gspread_formatting.CellFormat
    Color = gspread_formatting.Color
    format_cell_range = gspread_formatting.format_cell_range
    batch_updater = gspread_formatting.batch_updater
    metric_col_idx = {c: i + 1 for i, c in enumerate(columns)}
    last_col = _col_to_a1(len(columns))
    with batch_updater(ws.spreadsheet) as batch:
        hdr_rgb = _hex_to_rgb01(SHEET_COLOR_HEADER)
        pre_row_rgb = _hex_to_rgb01(SHEET_COLOR_PRE_SIGNAL_ROW)
        hdr_fmt = CellFormat(backgroundColor=Color(*hdr_rgb))
        format_cell_range(ws, f"A1:{last_col}1", hdr_fmt)
        for ridx, item in enumerate(rows_payload, start=2):
            if item.get("is_pre_signal"):
                format_cell_range(ws, f"A{ridx}:{last_col}{ridx}", CellFormat(backgroundColor=Color(*pre_row_rgb)))
            for metric, color_hex in (item.get("_metric_colors") or {}).items():
                col = metric_col_idx.get(metric)
                if not col:
                    continue
                rgb = _hex_to_rgb01(color_hex)
                cell_fmt = CellFormat(backgroundColor=Color(*rgb))
                col_letter = _col_to_a1(col)
                format_cell_range(ws, f"{col_letter}{ridx}:{col_letter}{ridx}", cell_fmt)


def _hash_pre_signal_row(row_values: List[object]) -> str:
    payload = json.dumps(row_values, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_pre_signal_test_rows(ws, rows: List[list]) -> None:
    write_rows = rows[:PRE_SIGNAL_TEST_UPDATE_MAX_ROWS]
    existing_rows = ws.get(f"A1:A{PRE_SIGNAL_TEST_TRACK_MAX_ROWS}")
    previous_row_count = 0
    for ridx, row in enumerate(existing_rows or [], start=1):
        if row and str(row[0]).strip():
            previous_row_count = ridx
    ws.update(range_name=PRE_SIGNAL_TEST_UPDATE_RANGE, values=write_rows)
    new_row_count = len(write_rows)
    if new_row_count < previous_row_count:
        ws.batch_clear([f"A{new_row_count + 1}:AF{min(previous_row_count, PRE_SIGNAL_TEST_TRACK_MAX_ROWS)}"])


def _build_pre_signal_sheet_cache(
    columns: List[str],
    rows_payload: List[dict],
    symbol_to_row: Dict[str, int],
    row_hash_by_symbol: Dict[str, str],
    analyzed_rows_payload: List[dict],
) -> dict:
    analyzed_symbols = []
    for item in analyzed_rows_payload:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol") or "").strip()
        if symbol:
            analyzed_symbols.append(symbol)
    return {
        "version": 1,
        "columns": columns,
        "symbol_to_row": symbol_to_row,
        "row_hash_by_symbol": row_hash_by_symbol,
        "updated_at": _vt_now_iso(),
        "rows_total": len(rows_payload),
        "analyzed_rows_total": len(analyzed_rows_payload),
        "analyzed_symbols": analyzed_symbols,
    }


def _normalize_pre_signal_sheet_cache(raw_cache: dict) -> dict:
    cache = raw_cache if isinstance(raw_cache, dict) else {}
    symbol_to_row_raw = cache.get("symbol_to_row")
    hash_raw = cache.get("row_hash_by_symbol")
    symbol_to_row: Dict[str, int] = {}
    row_hash_by_symbol: Dict[str, str] = {}
    if isinstance(symbol_to_row_raw, dict):
        for symbol, row_idx in symbol_to_row_raw.items():
            if not symbol:
                continue
            try:
                row_num = int(row_idx)
            except Exception:
                continue
            if row_num >= 2:
                symbol_to_row[str(symbol)] = row_num
    if isinstance(hash_raw, dict):
        for symbol, row_hash in hash_raw.items():
            if symbol:
                row_hash_by_symbol[str(symbol)] = str(row_hash or "")
    return {
        "columns": cache.get("columns") if isinstance(cache.get("columns"), list) else [],
        "symbol_to_row": symbol_to_row,
        "row_hash_by_symbol": row_hash_by_symbol,
    }


def _is_sheets_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return ("429" in msg) or ("RESOURCE_EXHAUSTED" in msg) or ("RATE LIMIT" in msg)


def _apply_incremental_pre_signal_sheet_export(ws, columns: List[str], rows_payload: List[dict], cache: dict) -> Tuple[int, int, Dict[str, int], Dict[str, str]]:
    old_symbol_to_row = cache.get("symbol_to_row") or {}
    old_row_hash = cache.get("row_hash_by_symbol") or {}
    max_existing_row = max(old_symbol_to_row.values(), default=1)
    next_row = max_existing_row + 1

    updates = []
    new_symbol_to_row: Dict[str, int] = {}
    new_row_hash: Dict[str, str] = {}
    rows_changed = 0

    for item in rows_payload:
        symbol = str(item.get("symbol") or "").strip()
        if not symbol:
            continue
        row_values = [item.get(c, "") for c in columns]
        row_hash = _hash_pre_signal_row(row_values)
        row_idx = old_symbol_to_row.get(symbol)
        if row_idx is None:
            row_idx = next_row
            next_row += 1
        new_symbol_to_row[symbol] = row_idx
        new_row_hash[symbol] = row_hash
        if old_row_hash.get(symbol) != row_hash:
            updates.append({"range": f"A{row_idx}:AF{row_idx}", "values": [row_values]})
            rows_changed += 1

    blank_row = [""] * len(columns)
    for symbol, old_row_idx in old_symbol_to_row.items():
        if symbol in new_symbol_to_row:
            continue
        updates.append({"range": f"A{old_row_idx}:AF{old_row_idx}", "values": [blank_row]})
        rows_changed += 1

    if updates:
        ws.batch_update(updates)

    rows_written = rows_changed
    return len(rows_payload), rows_written, new_symbol_to_row, new_row_hash


def export_all_pre_signal_params_to_sheets():
    global PRE_SIGNAL_SHEETS_EXPORT_PAUSED_UNTIL
    if not PRE_SIGNAL_TEST_EXPORT_ENABLED or not GOOGLE_SERVICE_ACCOUNT_JSON:
        return 0
    now_s = now_ts_s()
    if now_s < PRE_SIGNAL_SHEETS_EXPORT_PAUSED_UNTIL:
        remaining = PRE_SIGNAL_SHEETS_EXPORT_PAUSED_UNTIL - now_s
        log(f"[SHEETS EXPORT] paused_seconds_left={remaining}")
        return 0
    formatting_enabled = PRE_SIGNAL_TEST_FORMAT_ENABLED and FORMATTING_AVAILABLE
    btc_ctx = _fetch_btc_context()
    scan_time_iso = _vt_now_iso()
    analyzed_rows_payload = []
    rows_payload = []
    qualified_24h_count = 0
    qualified_projected_count = 0
    for ticker in _fetch_all_usdt_perpetual_tickers():
        symbol = ticker.get("symbol")
        quote_volume = _vt_safe_float(ticker.get("quoteVolume"), 0.0)
        if not symbol:
            continue
        klines = futures_get_klines(symbol, PRE_SIGNAL_TIMEFRAME, PRE_SIGNAL_LOOKBACK_CANDLES + 5)
        metrics = _compute_pre_signal_metrics(symbol, quote_volume, klines, btc_ctx)
        if not metrics:
            continue
        projected_24h_volume = _vt_safe_float(metrics.get("projected_24h_volume"), 0.0)
        qualifies_24h = quote_volume >= PRE_SIGNAL_MIN_24H_QUOTE_VOLUME
        qualifies_projected = projected_24h_volume >= PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME
        if not (qualifies_24h or qualifies_projected):
            continue
        if qualifies_24h:
            qualified_24h_count += 1
        if qualifies_projected:
            qualified_projected_count += 1
        row = {
            "scan_time": scan_time_iso,
            "symbol": symbol,
            "daily_change_pct": round(_vt_safe_float(ticker.get("priceChangePercent"), 0.0), 4),
            "quote_volume": round(quote_volume, 2),
            **metrics,
        }
        decision = evaluate_pre_signal_thresholds(row)
        prox = _build_pre_signal_proximity(row)
        row["pre_signal_score"] = decision.get("pre_signal_score", 0)
        row["pass_count"] = prox["pass_count"]
        row["near_count"] = prox["near_count"]
        row["fail_count"] = prox["fail_count"]
        row["is_pre_signal"] = bool(decision.get("is_pre_signal"))
        row["reject_reasons"] = ", ".join(prox["reject_reasons"])
        if formatting_enabled:
            row["_metric_colors"] = {
                **prox["metric_colors"],
                **_build_pre_signal_volume_insight_colors(row),
            }
        analyzed_rows_payload.append(row)
        if (
            quote_volume >= PRE_SIGNAL_SHEET_MIN_24H_QUOTE_VOLUME
            or projected_24h_volume >= PRE_SIGNAL_SHEET_MIN_PROJECTED_24H_VOLUME
        ):
            rows_payload.append(row)
    analyzed_count = len(analyzed_rows_payload)
    visible_count = len(rows_payload)
    hidden_by_volume_count = analyzed_count - visible_count
    setup_warning_summary = _build_pre_signal_setup_warning_summary(analyzed_rows_payload)
    STATE["last_pre_signal_sheet_analyzed_count"] = analyzed_count
    STATE["last_pre_signal_sheet_visible_symbols"] = visible_count
    STATE["last_pre_signal_sheet_hidden_by_volume"] = hidden_by_volume_count
    STATE["last_pre_signal_healthy_count"] = int(setup_warning_summary.get("healthy_count", 0))
    STATE["last_pre_signal_caution_count"] = int(setup_warning_summary.get("caution_count", 0))
    STATE["last_pre_signal_high_risk_count"] = int(setup_warning_summary.get("high_risk_count", 0))
    STATE["last_pre_signal_warning_ratio"] = _vt_safe_float(setup_warning_summary.get("warning_ratio"), 0.0)
    STATE["last_pre_signal_avg_warning_score"] = _vt_safe_float(setup_warning_summary.get("avg_warning_score"), 0.0)
    STATE["last_pre_signal_top_warning_reason"] = str(setup_warning_summary.get("top_warning_reason", "NONE") or "NONE")
    STATE["last_pre_signal_top_warning_reason_count"] = int(setup_warning_summary.get("top_warning_reason_count", 0))
    STATE["last_pre_signal_24h_volume_qualified"] = int(qualified_24h_count)
    STATE["last_pre_signal_projected_volume_qualified"] = int(qualified_projected_count)
    STATE["last_pre_signal_scan_volume_threshold"] = int(PRE_SIGNAL_MIN_24H_QUOTE_VOLUME)
    STATE["last_pre_signal_scan_projected_volume_threshold"] = int(PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME)
    STATE["last_pre_signal_sheet_volume_threshold"] = int(PRE_SIGNAL_SHEET_MIN_24H_QUOTE_VOLUME)
    STATE["last_pre_signal_sheet_projected_volume_threshold"] = int(PRE_SIGNAL_SHEET_MIN_PROJECTED_24H_VOLUME)
    log("[SHEETS EXPORT]")
    log(f"Analyzed: {analyzed_count}")
    log(f"Exported: {visible_count}")
    log(f"Hidden by volume filter: {hidden_by_volume_count}")
    rows_payload.sort(key=lambda r: (
        0 if r.get("is_pre_signal") else 1,
        -_vt_safe_float(r.get("pre_signal_score"), 0.0),
        -_vt_safe_float(r.get("pass_count"), 0.0),
        _vt_safe_float(r.get("fail_count"), 0.0),
    ))
    columns = [
        "scan_time", "symbol", "daily_change_pct", "quote_volume", "price_change_4h_pct",
        "projected_24h_volume", "volume_growth_factor",
        "volume_change_4h_pct", "avg_volume_ratio", "max_volume_ratio", "avg_body_ratio", "max_body_ratio",
        "ema_fast_slope", "ema_slow_slope", "rsi_start", "rsi_end", "rsi_change", "range_pct",
        "compression_score", "volume_acceleration", "whale_candle_count", "breakout_distance_pct",
        "trend_age", "btc_4h_change_pct", "pre_signal_score", "pass_count", "near_count", "fail_count",
        "is_pre_signal", "reject_reasons",
    ]
    rows = [columns] + [[item.get(c, "") for c in columns] for item in rows_payload]
    try:
        cache = _normalize_pre_signal_sheet_cache(safe_load(PRE_SIGNAL_SHEET_CACHE_FILE, {}))
        old_symbol_to_row = cache.get("symbol_to_row") or {}
        old_row_hash = cache.get("row_hash_by_symbol") or {}
        is_first_export = not old_symbol_to_row or not old_row_hash
        gc = _get_gspread_client()
        if gc is None:
            return 0
        sh = gc.open_by_key(GOOGLE_SHEETS_ID)
        ws = _ensure_pre_signal_test_tab(sh)
        if not ws:
            raise RuntimeError(f"Could not open/create tab: {PRE_SIGNAL_TEST_TAB} in sheet {GOOGLE_SHEETS_ID}")
        if is_first_export:
            _write_pre_signal_test_rows(ws, rows)
            symbol_to_row = {}
            row_hash_by_symbol = {}
            for idx, item in enumerate(rows_payload, start=2):
                symbol = str(item.get("symbol") or "").strip()
                if not symbol:
                    continue
                row_values = [item.get(c, "") for c in columns]
                symbol_to_row[symbol] = idx
                row_hash_by_symbol[symbol] = _hash_pre_signal_row(row_values)
            rows_total = len(rows_payload)
            rows_changed = len(rows_payload)
            rows_written = len(rows_payload)
            safe_save(
                PRE_SIGNAL_SHEET_CACHE_FILE,
                _build_pre_signal_sheet_cache(
                    columns,
                    rows_payload,
                    symbol_to_row,
                    row_hash_by_symbol,
                    analyzed_rows_payload=analyzed_rows_payload,
                ),
            )
        else:
            rows_total, rows_written, symbol_to_row, row_hash_by_symbol = _apply_incremental_pre_signal_sheet_export(
                ws=ws,
                columns=columns,
                rows_payload=rows_payload,
                cache=cache,
            )
            rows_changed = rows_written
            if rows_changed > 0:
                safe_save(
                    PRE_SIGNAL_SHEET_CACHE_FILE,
                    _build_pre_signal_sheet_cache(
                        columns,
                        rows_payload,
                        symbol_to_row,
                        row_hash_by_symbol,
                        analyzed_rows_payload=analyzed_rows_payload,
                    ),
                )
            else:
                log("[SHEETS EXPORT] rows_changed=0, skip write")
        log(f"[SHEETS EXPORT] rows_total={rows_total} rows_changed={rows_changed} rows_written={rows_written}")
        if formatting_enabled and rows_written > 0:
            _apply_pre_signal_test_formatting(ws, rows_payload, columns)
            log("[SHEETS EXPORT] formatting=ENABLED")
        else:
            log("[SHEETS EXPORT] values updated only, formatting preserved")
        return rows_written
    except Exception as e:
        if _is_sheets_rate_limit_error(e):
            PRE_SIGNAL_SHEETS_EXPORT_PAUSED_UNTIL = now_ts_s() + SHEETS_EXPORT_COOLDOWN_SECONDS
            log(f"[SHEETS EXPORT] paused_for_seconds={SHEETS_EXPORT_COOLDOWN_SECONDS} reason=429")
        log(f"[SHEETS ERROR] {e}")
        tg_send(f"[SHEETS ERROR] {e}")
        return 0


def export_pre_signal_test_to_google_sheets():
    return export_all_pre_signal_params_to_sheets()


def _get_pre_signal_quote_volume_map() -> Dict[str, float]:
    ticker_response = requests.get(BINANCE_FAPI + "/fapi/v1/ticker/24hr", timeout=15).json()
    out: Dict[str, float] = {}
    for t in ticker_response if isinstance(ticker_response, list) else []:
        symbol = t.get("symbol")
        if not symbol:
            continue
        out[symbol] = safe_float(t.get("quoteVolume"), 0.0)
    return out


def _get_pre_signal_ticker_map() -> Dict[str, dict]:
    ticker_response = requests.get(BINANCE_FAPI + "/fapi/v1/ticker/24hr", timeout=15).json()
    out: Dict[str, dict] = {}
    for t in ticker_response if isinstance(ticker_response, list) else []:
        symbol = t.get("symbol")
        if not symbol:
            continue
        out[symbol] = {
            "quote_volume": safe_float(t.get("quoteVolume"), 0.0),
            "daily_change_pct": safe_float(t.get("priceChangePercent"), 0.0),
        }
    return out


def get_all_futures_usdt_symbols_for_pre_signal() -> List[Tuple[str, float, float]]:
    try:
        info = requests.get(BINANCE_FAPI + "/fapi/v1/exchangeInfo", timeout=10).json()
        valid_symbols = {
            s["symbol"] for s in info.get("symbols", [])
            if s.get("quoteAsset") == "USDT"
            and s.get("status") == "TRADING"
            and s.get("contractType") == "PERPETUAL"
        }
        STATE["last_pre_signal_total_futures_count"] = len(valid_symbols)
        log("[PRE-SIGNAL]")
        log(f"Total futures symbols: {len(valid_symbols)}")

        ticker_map = _get_pre_signal_ticker_map()
        out = []
        for symbol in valid_symbols:
            ticker = ticker_map.get(symbol, {})
            quote_volume = _vt_safe_float(ticker.get("quote_volume"), 0.0)
            daily_change_pct = _vt_safe_float(ticker.get("daily_change_pct"), 0.0)
            if not (PRE_SIGNAL_DAILY_CHANGE_MIN_PCT <= daily_change_pct <= PRE_SIGNAL_DAILY_CHANGE_MAX_PCT):
                continue
            out.append((symbol, quote_volume, daily_change_pct))
        out.sort(key=lambda x: x[1], reverse=True)
        log(f"Candidates after daily change filter: {len(out)}")
        if PRE_SIGNAL_MAX_SYMBOLS > 0:
            out = out[:PRE_SIGNAL_MAX_SYMBOLS]
        return out
    except Exception as e:
        log(f"[PRE-SIGNAL UNIVERSE ERR] {e}")
        return []


def _ensure_sheets_status_tab(sheet_client) -> Optional[object]:
    try:
        return sheet_client.worksheet(SHEETS_STATUS_TAB)
    except Exception:
        try:
            return sheet_client.add_worksheet(title=SHEETS_STATUS_TAB, rows=20, cols=5)
        except Exception:
            return None


def _ensure_pre_signal_test_tab(sheet_client) -> Optional[object]:
    try:
        return sheet_client.worksheet(PRE_SIGNAL_TEST_TAB)
    except Exception:
        pass
    try:
        gid = int(str(GOOGLE_SHEET_GID).strip())
        ws = sheet_client.get_worksheet_by_id(gid)
        if ws:
            return ws
    except Exception:
        pass
    try:
        return sheet_client.add_worksheet(title=PRE_SIGNAL_TEST_TAB, rows=5000, cols=40)
    except Exception:
        return None


def _get_gspread_client():
    if not GOOGLE_SERVICE_ACCOUNT_JSON or not GOOGLE_SHEETS_ID:
        return None
    try:
        credentials = Credentials.from_service_account_info(
            json.loads(GOOGLE_SERVICE_ACCOUNT_JSON),
            scopes=GOOGLE_SHEETS_SCOPES,
        )
    except json.JSONDecodeError:
        credentials = Credentials.from_service_account_file(
            GOOGLE_SERVICE_ACCOUNT_JSON,
            scopes=GOOGLE_SHEETS_SCOPES,
        )
    return gspread.authorize(credentials)


def test_google_sheets_connection():
    if not SHEETS_HEARTBEAT_ENABLED:
        return False
    try:
        gc = _get_gspread_client()
        if gc is None:
            return False
        sh = gc.open_by_key(GOOGLE_SHEETS_ID)
        if not _ensure_sheets_status_tab(sh):
            raise RuntimeError(f"Could not open/create tab: {SHEETS_STATUS_TAB}")
        log("[SHEETS TEST] OK")
        return True
    except Exception as e:
        log(f"[SHEETS ERROR] {e}")
        tg_send(f"[SHEETS ERROR] {e}")
        return False


def _build_pre_signal_setup_warning_summary(rows_payload: List[dict]) -> dict:
    total = len(rows_payload)
    if total <= 0:
        return {
            "healthy_count": 0,
            "caution_count": 0,
            "high_risk_count": 0,
            "warning_ratio": 0.0,
            "avg_warning_score": 0.0,
            "top_warning_reason": "NONE",
            "top_warning_reason_count": 0,
        }
    healthy_count = 0
    caution_count = 0
    high_risk_count = 0
    warning_scores = []
    reason_counts = {}
    for row in rows_payload:
        fail_count = int(_vt_safe_float(row.get("fail_count"), 0))
        near_count = int(_vt_safe_float(row.get("near_count"), 0))
        warning_score = fail_count * PRE_SIGNAL_WARNING_FAIL_WEIGHT + near_count
        warning_scores.append(warning_score)
        if fail_count <= PRE_SIGNAL_WARNING_HEALTHY_MAX_FAILS:
            healthy_count += 1
        elif fail_count <= PRE_SIGNAL_WARNING_CAUTION_MAX_FAILS:
            caution_count += 1
        else:
            high_risk_count += 1
        reject_reasons = row.get("reject_reasons", [])
        if isinstance(reject_reasons, str):
            reject_reasons = [r.strip() for r in reject_reasons.split(",") if r.strip()]
        elif not isinstance(reject_reasons, list):
            reject_reasons = []
        for reason in reject_reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    top_warning_reason = "NONE"
    top_warning_reason_count = 0
    if reason_counts:
        top_warning_reason, top_warning_reason_count = max(reason_counts.items(), key=lambda kv: kv[1])
    warning_count = caution_count + high_risk_count
    return {
        "healthy_count": healthy_count,
        "caution_count": caution_count,
        "high_risk_count": high_risk_count,
        "warning_ratio": round((warning_count / total) * 100.0, 2),
        "avg_warning_score": round(sum(warning_scores) / total, 2),
        "top_warning_reason": top_warning_reason,
        "top_warning_reason_count": int(top_warning_reason_count),
    }


def _build_pre_signal_status_performance_summary() -> dict:
    all_records = [r for r in load_pre_signals() if isinstance(r, dict)]
    closed_perf = [r for r in load_closed_pre_signal_performance() if isinstance(r, dict)]
    return {
        "expired_count": sum(1 for r in closed_perf if str(r.get("final_status")).upper() in PRE_SIGNAL_EXPIRED_FINAL_STATUSES),
        "open_count": sum(1 for r in all_records if str(r.get("status")).upper() == "OPEN"),
        "tp_count": sum(1 for r in all_records if str(r.get("status")).upper() == "TP"),
    }


def update_sheets_heartbeat(symbol_count=None, last_scan_time=None, last_error=None):
    global LAST_SHEETS_HEARTBEAT_TS
    if not SHEETS_HEARTBEAT_ENABLED:
        return
    now_s = now_ts_s()
    if now_s - LAST_SHEETS_HEARTBEAT_TS < SHEETS_HEARTBEAT_INTERVAL_SECONDS:
        return
    LAST_SHEETS_HEARTBEAT_TS = now_s
    gc = _get_gspread_client()
    if gc is None:
        return
    if symbol_count is not None:
        STATE["last_pre_signal_symbol_count"] = int(symbol_count)
    if last_scan_time is not None:
        STATE["last_pre_signal_scan_time"] = str(last_scan_time)
    if last_error is not None:
        STATE["last_pre_signal_error"] = str(last_error) if str(last_error).strip() else "NONE"
    last_scan_time = STATE.get("last_pre_signal_scan_time") or "N/A"
    err_val = STATE.get("last_pre_signal_error") or "NONE"
    if str(err_val).strip() == "":
        err_val = "NONE"
    setup_warning_summary = {
        "healthy_count": int(STATE.get("last_pre_signal_healthy_count", 0)),
        "caution_count": int(STATE.get("last_pre_signal_caution_count", 0)),
        "high_risk_count": int(STATE.get("last_pre_signal_high_risk_count", 0)),
        "warning_ratio": _vt_safe_float(STATE.get("last_pre_signal_warning_ratio", 0.0), 0.0),
        "avg_warning_score": _vt_safe_float(STATE.get("last_pre_signal_avg_warning_score", 0.0), 0.0),
        "top_warning_reason": str(STATE.get("last_pre_signal_top_warning_reason", "NONE") or "NONE"),
        "top_warning_reason_count": int(STATE.get("last_pre_signal_top_warning_reason_count", 0)),
    }
    performance_summary = _build_pre_signal_status_performance_summary()
    try:
        sh = gc.open_by_key(GOOGLE_SHEETS_ID)
        ws = _ensure_sheets_status_tab(sh)
        if not ws:
            raise RuntimeError(f"Could not open/create tab: {SHEETS_STATUS_TAB}")
        now_text = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        rows = [
            ["Last alive", now_text],
            ["Service", "RUNNING"],
            ["Last pre-signal scan symbols", int(STATE.get("last_pre_signal_symbol_count", 0))],
            ["Last scan time", last_scan_time],
            ["Last error", err_val],
            ["Total futures symbols", int(STATE.get("last_pre_signal_total_futures_count", 0))],
            ["24h volume qualified symbols", int(STATE.get("last_pre_signal_24h_volume_qualified", 0))],
            ["Projected volume qualified symbols", int(STATE.get("last_pre_signal_projected_volume_qualified", 0))],
            ["Total analyzed symbols", int(STATE.get("last_pre_signal_filtered_count", STATE.get("last_pre_signal_after_volume_filter", 0)))],
            ["Generated pre-signals", int(STATE.get("last_pre_signal_generated_count", 0))],
            [f"Sheet analyzed (24h>={int(PRE_SIGNAL_MIN_24H_QUOTE_VOLUME)} OR projected>={int(PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME)})", int(STATE.get("last_pre_signal_sheet_analyzed_count", 0))],
            [f"PRE_SIGNAL_TEST (24h>={int(PRE_SIGNAL_SHEET_MIN_24H_QUOTE_VOLUME)} OR projected>={int(PRE_SIGNAL_SHEET_MIN_PROJECTED_24H_VOLUME)})", int(STATE.get("last_pre_signal_sheet_visible_symbols", 0))],
            ["Healthy setups", setup_warning_summary.get("healthy_count", 0)],
            ["Caution setups", setup_warning_summary.get("caution_count", 0)],
            ["High risk setups", setup_warning_summary.get("high_risk_count", 0)],
            ["Warning ratio %", setup_warning_summary.get("warning_ratio", 0)],
            ["Average warning score", setup_warning_summary.get("avg_warning_score", 0)],
            ["Top warning reason", setup_warning_summary.get("top_warning_reason", "NONE")],
            ["Top warning reason count", setup_warning_summary.get("top_warning_reason_count", 0)],
            ["Expired setups", performance_summary.get("expired_count", 0)],
            ["Open setups", performance_summary.get("open_count", 0)],
            ["TP setups", performance_summary.get("tp_count", 0)],
            ["Sheet hidden by volume", int(STATE.get("last_pre_signal_sheet_hidden_by_volume", 0))],
            ["Scan volume threshold", int(STATE.get("last_pre_signal_scan_volume_threshold", PRE_SIGNAL_MIN_24H_QUOTE_VOLUME))],
            ["Scan projected threshold", int(STATE.get("last_pre_signal_scan_projected_volume_threshold", PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME))],
            ["Sheet volume threshold", int(STATE.get("last_pre_signal_sheet_volume_threshold", PRE_SIGNAL_SHEET_MIN_24H_QUOTE_VOLUME))],
            ["Sheet projected threshold", int(STATE.get("last_pre_signal_sheet_projected_volume_threshold", PRE_SIGNAL_SHEET_MIN_PROJECTED_24H_VOLUME))],
        ]
        ws.update("A1", rows)
        log("[SHEETS] Heartbeat updated")
    except Exception as e:
        log(f"[SHEETS ERROR] {e}")
        tg_send(f"[SHEETS ERROR] {e}")


def _compute_pre_signal_metrics(symbol: str, quote_volume_24h: float, klines_15m: List[list], btc_ctx: dict) -> Optional[dict]:
    candles = (klines_15m or [])[-PRE_SIGNAL_LOOKBACK_CANDLES:]
    if len(candles) < PRE_SIGNAL_LOOKBACK_CANDLES:
        return None
    try:
        opens = [float(k[1]) for k in candles]
        highs = [float(k[2]) for k in candles]
        lows = [float(k[3]) for k in candles]
        closes = [float(k[KLINE_IDX_CLOSE]) for k in candles]
        volumes = [float(k[KLINE_IDX_VOLUME]) for k in candles]
        quote_volumes = []
        for k in candles:
            fallback_quote_volume = _vt_safe_float(k[KLINE_IDX_VOLUME], 0.0) * _vt_safe_float(k[KLINE_IDX_CLOSE], 0.0)
            quote_volumes.append(_vt_safe_float(k[KLINE_IDX_QUOTE_VOLUME], fallback_quote_volume) if len(k) > KLINE_IDX_QUOTE_VOLUME else fallback_quote_volume)
        ranges = [max(h - l, 1e-12) for h, l in zip(highs, lows)]
        body_ratios = [abs(c - o) / r for o, c, r in zip(opens, closes, ranges)]
        recent_1h_quote_volume = float(sum(quote_volumes[-4:])) if quote_volumes else 0.0
        projected_24h_volume = max(0.0, recent_1h_quote_volume * PRE_SIGNAL_PROJECTED_24H_MULTIPLIER)
        volume_growth_factor = projected_24h_volume / max(float(quote_volume_24h), 1.0)

        vol_series = pd.Series(volumes)
        vol_ma = vol_series.rolling(window=8, min_periods=1).mean()
        volume_ratios = (vol_series / vol_ma.replace(0, np.nan)).fillna(0.0).tolist()

        ema_fast_vals = ema(closes, 9)
        ema_slow_vals = ema(closes, 21)
        rsi_vals = rsi(closes, period=14)
        atr_vals = atr_like(highs, lows, closes, period=14)

        highest_high = max(highs)
        lowest_low = min(lows)
        range_pct = ((highest_high - lowest_low) / lowest_low * 100.0) if lowest_low > 0 else 0.0
        breakout_level = max(highs[:-1]) if len(highs) > 1 else highest_high
        breakout_distance_pct = _safe_pct_change(breakout_level, closes[-1]) if breakout_level > 0 else 0.0

        btc_1h = _vt_safe_float(btc_ctx.get("btc_1h_change_pct"), 0.0)
        btc_aligned_with_long = btc_1h > 0

        fast_start_idx = max(0, len(ema_fast_vals) - EMA_SLOPE_LOOKBACK_CANDLES)
        slow_start_idx = max(0, len(ema_slow_vals) - EMA_SLOPE_LOOKBACK_CANDLES)
        whale_candle_indices = [idx for idx, br in enumerate(body_ratios) if br > WHALE_CANDLE_BODY_RATIO_THRESHOLD]
        if whale_candle_indices:
            first_whale_time = _ms_to_iso_utc(candles[whale_candle_indices[0]][0])
            last_whale_time = _ms_to_iso_utc(candles[whale_candle_indices[-1]][0])
        else:
            first_whale_time = None
            last_whale_time = None

        return {
            "symbol": symbol,
            "candles_15m": [
                {
                    "open_time": int(k[0]),
                    "open": round(float(k[1]), 8),
                    "high": round(float(k[2]), 8),
                    "low": round(float(k[3]), 8),
                    "close": round(float(k[4]), 8),
                    "volume": round(float(k[5]), 4),
                }
                for k in candles
            ],
            "quote_volume_24h": round(float(quote_volume_24h), 2),
            "projected_24h_volume": round(float(projected_24h_volume), 2),
            "volume_growth_factor": round(float(volume_growth_factor), 4),
            "price_change_4h_pct": round(_safe_pct_change(closes[0], closes[-1]), 4),
            "volume_change_4h_pct": round(_safe_pct_change(volumes[0], volumes[-1]), 4),
            "avg_volume_ratio": round(float(np.mean(volume_ratios)), 4),
            "max_volume_ratio": round(float(np.max(volume_ratios)), 4),
            "avg_body_ratio": round(float(np.mean(body_ratios)), 4),
            "max_body_ratio": round(float(np.max(body_ratios)), 4),
            "ema_fast_slope": round(_safe_pct_change(ema_fast_vals[fast_start_idx], ema_fast_vals[-1]), 4),
            "ema_slow_slope": round(_safe_pct_change(ema_slow_vals[slow_start_idx], ema_slow_vals[-1]), 4),
            "rsi_start": round(float(rsi_vals[0]), 4),
            "rsi_end": round(float(rsi_vals[-1]), 4),
            "rsi_change": round(float(rsi_vals[-1] - rsi_vals[0]), 4),
            "highest_high": round(float(highest_high), 8),
            "lowest_low": round(float(lowest_low), 8),
            "range_pct": round(float(range_pct), 4),
            "compression_score": round(max(0.0, 100.0 - range_pct), 4),
            "volume_acceleration": round(_compute_volume_acceleration(volume_ratios), 6),
            "whale_candle_count": int(sum(1 for br in body_ratios if br > WHALE_CANDLE_BODY_RATIO_THRESHOLD)),
            "breakout_distance_pct": round(float(breakout_distance_pct), 4),
            "trend_age": _compute_trend_age(closes, direction="LONG"),
            "atr_now": round(float(atr_vals[-1]), 8) if atr_vals else 0.0,
            "btc_15m_change_pct": btc_ctx.get("btc_15m_change_pct"),
            "btc_1h_change_pct": btc_ctx.get("btc_1h_change_pct"),
            "btc_4h_change_pct": btc_ctx.get("btc_4h_change_pct"),
            "btc_market_direction": btc_ctx.get("btc_market_direction", "UNKNOWN"),
            "btc_alignment_with_signal": "YES" if btc_aligned_with_long else "NO",
            "first_whale_candle_time": first_whale_time,
            "last_whale_candle_time": last_whale_time,
        }
    except Exception as e:
        log(f"[PRE SIGNAL METRICS ERR] {symbol}: {e}")
        return None


def evaluate_core_v1_filter(metrics: dict, signal_time_iso: Optional[str] = None) -> dict:
    """Evaluate the CORE_V1 gate without mutating the raw PRE-SIGNAL metrics."""
    m = metrics if isinstance(metrics, dict) else {}
    hour = int(_vt_safe_float(m.get("istanbul_hour"), -1))
    avg_body = _vt_safe_float(m.get("avg_body_ratio"), 0.0)
    max_body = _vt_safe_float(m.get("max_body_ratio"), 0.0)
    breakout = _vt_safe_float(m.get("breakout_distance_pct"), -999.0)

    first_whale = m.get("first_whale_candle_time")
    signal_dt = _parse_iso_utc(signal_time_iso or m.get("signal_time") or m.get("scan_time"))
    first_whale_dt = _parse_iso_utc(first_whale) if first_whale else None
    whale_minutes = None
    if signal_dt and first_whale_dt:
        whale_minutes = round((signal_dt - first_whale_dt).total_seconds() / 60.0, 2)

    checks = {
        "istanbul_hour": hour in CORE_V1_ISTANBUL_HOURS,
        "avg_body_ratio": avg_body >= CORE_V1_MIN_AVG_BODY_RATIO,
        "max_body_ratio": max_body >= CORE_V1_MIN_MAX_BODY_RATIO,
        "breakout_distance_pct": breakout >= CORE_V1_MIN_BREAKOUT_DISTANCE_PCT,
        "minutes_whale_to_signal": whale_minutes is not None and whale_minutes >= CORE_V1_MIN_WHALE_TO_SIGNAL_MINUTES,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "enabled": CORE_V1_ENABLED,
        "passed": bool(all(checks.values())) if CORE_V1_ENABLED else True,
        "checks": checks,
        "failed_checks": failed,
        "minutes_whale_to_signal": whale_minutes,
        "rules": {
            "istanbul_hours": sorted(CORE_V1_ISTANBUL_HOURS),
            "min_avg_body_ratio": CORE_V1_MIN_AVG_BODY_RATIO,
            "min_max_body_ratio": CORE_V1_MIN_MAX_BODY_RATIO,
            "min_breakout_distance_pct": CORE_V1_MIN_BREAKOUT_DISTANCE_PCT,
            "min_minutes_whale_to_signal": CORE_V1_MIN_WHALE_TO_SIGNAL_MINUTES,
        },
    }


def _is_pre_signal(metrics: dict) -> bool:
    if not metrics:
        return False
    return bool(evaluate_pre_signal_thresholds(metrics).get("is_pre_signal"))


def _send_pre_signal_(metrics: dict) -> str:
    symbol = metrics.get("symbol", "")
    entry = _vt_safe_float(metrics.get("entry"), 0.0)
    tp = round(entry * (1 + PRE_SIGNAL_TP_PCT), 8) if entry > 0 else 0.0
    trade_id = metrics.get("trade_id")
    is_low_score = bool(metrics.get("low_score_pre_signal"))
    score_text = f"Quality Score: {metrics.get('pre_signal_score')}/100\n\n"
    status_text = "Low Score Candidate (50-69)" if is_low_score else "Potential Early Entry"
    msg = (
        f"🚨 PRE-SIGNAL LONG\n\n"
        f"Trade ID: {trade_id}\n"
        f"Coin: {symbol}\n\n"
        f"Entry: {entry}\n"
        f"TP: {tp}\n\n"
        f"{score_text}"
        f"4H Price Change: %{metrics.get('price_change_4h_pct')}\n"
        f"RSI Change: {metrics.get('rsi_change')}\n"
        f"EMA Fast Slope: {metrics.get('ema_fast_slope')}\n"
        f"EMA Slow Slope: {metrics.get('ema_slow_slope')}\n"
        f"Compression: {metrics.get('compression_score')}\n"
        f"Max Volume Ratio: {metrics.get('max_volume_ratio')}\n"
        f"Whale Candles: {metrics.get('whale_candle_count')}\n"
        f"BTC 4H: %{metrics.get('btc_4h_change_pct')}\n\n"
        f"Status:\n"
        f"{status_text}"
    )
    tg_send(msg)
    return msg


def _build_pre_signal_trade_record(symbol: str, entry_price: float, signal_time: str, metrics: dict) -> dict:
    tp_price = round(entry_price * (1 + PRE_SIGNAL_TP_PCT), 8) if entry_price > 0 else 0.0
    first_whale = metrics.get("first_whale_candle_time")
    last_whale = metrics.get("last_whale_candle_time")
    signal_dt = _parse_iso_utc(signal_time)
    first_whale_dt = _parse_iso_utc(first_whale) if first_whale else None
    trade_id = _generate_trade_id(symbol)
    minutes_whale_to_signal = None
    if signal_dt and first_whale_dt:
        minutes_whale_to_signal = round((signal_dt - first_whale_dt).total_seconds() / 60.0, 2)
    return {
        "trade_id": trade_id,
        "type": PRE_SIGNAL_TYPE,
        "symbol": symbol,
        "direction": "LONG",
        "entry_price": round(entry_price, 8),
        "tp_pct": PRE_SIGNAL_TP_PCT,
        "tp_price": tp_price,
        "signal_time": signal_time,
        "status": "OPEN",
        "max_price_seen": round(entry_price, 8),
        "max_profit_pct": 0.0,
        "bars_open": 0,
        "hours_open": 0.0,
        "close_time": None,
        "close_price": None,
        "profit_pct": None,
        "bars_to_tp": None,
        "hours_to_tp": None,
        "first_whale_candle_time": first_whale,
        "last_whale_candle_time": last_whale,
        "minutes_whale_to_signal": minutes_whale_to_signal,
        "minutes_whale_to_tp": None,
        "bars_whale_to_tp": None,
        "hours_whale_to_tp": None,
        "bars_signal_to_tp": None,
        "hours_signal_to_tp": None,
        "metrics": metrics,
    }


def _update_pre_signals_master_record(updated_record: dict):
    trade_id = updated_record.get("trade_id")
    symbol = updated_record.get("symbol")
    signal_time = updated_record.get("signal_time")
    if not (trade_id or (symbol and signal_time)):
        return
    data = load_pre_signals()
    for idx in range(len(data) - 1, -1, -1):
        item = data[idx] if isinstance(data[idx], dict) else {}
        same_trade = bool(trade_id and item.get("trade_id") == trade_id)
        same_legacy_key = item.get("symbol") == symbol and item.get("signal_time") == signal_time
        if same_trade or same_legacy_key:
            merged = dict(item)
            merged.update(updated_record)
            data[idx] = merged
            save_pre_signals(data)
            return


def _avg(vals: List[float]) -> Optional[float]:
    clean = [v for v in vals if isinstance(v, (int, float))]
    if not clean:
        return None
    return round(float(np.mean(clean)), 6)


def update_open_pre_signals_tp():
    open_records = load_open_pre_signals()
    if not open_records:
        return
    now_dt = datetime.now(timezone.utc)
    still_open = []
    closed_now = []
    for rec in open_records:
        if not isinstance(rec, dict):
            continue
        symbol = rec.get("symbol")
        entry = _vt_safe_float(rec.get("entry_price"), 0.0)
        tp_price = _vt_safe_float(rec.get("tp_price"), entry * (1 + PRE_SIGNAL_TP_PCT))
        if not symbol or entry <= 0:
            still_open.append(rec)
            continue
        last_price = _vt_safe_float(futures_get_price(symbol), 0.0)
        if last_price <= 0:
            still_open.append(rec)
            continue
        signal_dt = _parse_iso_utc(rec.get("signal_time")) or now_dt
        elapsed_hours = max(0.0, (now_dt - signal_dt).total_seconds() / (MINUTES_PER_HOUR * MINUTES_PER_HOUR))
        rec["hours_open"] = round(elapsed_hours, 4)
        rec["bars_open"] = max(0, int(round((elapsed_hours * MINUTES_PER_HOUR) / PRE_SIGNAL_BAR_INTERVAL_MINUTES)))
        rec["max_price_seen"] = round(max(_vt_safe_float(rec.get("max_price_seen"), entry), last_price), 8)
        rec["max_profit_pct"] = round(((rec["max_price_seen"] / entry) - 1.0) * 100.0, 6)
        rec["status"] = "OPEN"

        if last_price >= tp_price:
            close_dt = now_dt
            rec["status"] = "TP"
            rec["close_time"] = close_dt.isoformat()
            rec["close_price"] = round(last_price, 8)
            rec["profit_pct"] = round(((last_price / entry) - 1.0) * 100.0, 6)
            rec["bars_to_tp"] = rec["bars_open"]
            rec["hours_to_tp"] = rec["hours_open"]
            rec["bars_signal_to_tp"] = rec["bars_open"]
            rec["hours_signal_to_tp"] = rec["hours_open"]

            first_whale_dt = _parse_iso_utc(rec.get("first_whale_candle_time"))
            if first_whale_dt:
                whale_to_tp_min = max(0.0, (close_dt - first_whale_dt).total_seconds() / MINUTES_PER_HOUR)
                rec["minutes_whale_to_tp"] = round(whale_to_tp_min, 2)
                rec["bars_whale_to_tp"] = int(round(whale_to_tp_min / PRE_SIGNAL_BAR_INTERVAL_MINUTES))
                rec["hours_whale_to_tp"] = round(whale_to_tp_min / MINUTES_PER_HOUR, 4)
            closed_now.append(rec)
        else:
            still_open.append(rec)

        _update_pre_signals_master_record(rec)

    if closed_now:
        closed_records = load_closed_pre_signals()
        closed_records.extend(closed_now)
        save_closed_pre_signals(closed_records)
    save_open_pre_signals(still_open)


def _build_pre_signal_daily_report() -> dict:
    all_records = [r for r in load_pre_signals() if isinstance(r, dict)]
    tp_records = [r for r in all_records if r.get("status") == "TP"]
    open_records = [r for r in all_records if r.get("status") == "OPEN"]
    total = len(all_records)
    tp_count = len(tp_records)
    open_count = len(open_records)
    tp_rate = round((tp_count / total) * 100.0, 4) if total > 0 else 0.0
    return {
        "generated_at": _vt_now_iso(),
        "total_pre_signals": total,
        "tp_count": tp_count,
        "open_count": open_count,
        "tp_rate": tp_rate,
        "avg_profit_pct": _avg([_vt_safe_float(r.get("profit_pct"), 0.0) for r in tp_records]),
        "avg_hours_to_tp": _avg([_vt_safe_float(r.get("hours_to_tp"), 0.0) for r in tp_records]),
        "avg_bars_to_tp": _avg([_vt_safe_float(r.get("bars_to_tp"), 0.0) for r in tp_records]),
        "avg_whale_to_tp_minutes": _avg([_vt_safe_float(r.get("minutes_whale_to_tp"), 0.0) for r in tp_records]),
        "avg_whale_to_tp_bars": _avg([_vt_safe_float(r.get("bars_whale_to_tp"), 0.0) for r in tp_records]),
        "avg_signal_to_tp_minutes": _avg([_vt_safe_float(r.get("hours_signal_to_tp"), 0.0) * MINUTES_PER_HOUR for r in tp_records]),
        "avg_signal_to_tp_bars": _avg([_vt_safe_float(r.get("bars_signal_to_tp"), 0.0) for r in tp_records]),
    }


def _build_pre_signal_parameter_stats() -> dict:
    records = [r for r in load_pre_signals() if isinstance(r, dict)]
    params = [
        "compression_score",
        "rsi_change",
        "ema_fast_slope",
        "ema_slow_slope",
        "whale_candle_count",
        "max_volume_ratio",
        "volume_acceleration",
        "breakout_distance_pct",
    ]

    def _group_avg(group_records: List[dict]) -> dict:
        out = {}
        for p in params:
            vals = []
            for rec in group_records:
                metrics = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else {}
                vals.append(_vt_safe_float(metrics.get(p), 0.0))
            out[p] = _avg(vals)
        return out

    tp_group = [r for r in records if r.get("status") == "TP"]
    non_tp_group = [r for r in records if r.get("status") != "TP"]
    return {
        "generated_at": _vt_now_iso(),
        "tp_count": len(tp_group),
        "non_tp_count": len(non_tp_group),
        "tp": _group_avg(tp_group),
        "non_tp": _group_avg(non_tp_group),
        "missed_open": _group_avg(non_tp_group),
    }


def generate_pre_signal_daily_reports_if_due():
    today = datetime.now(timezone.utc).date().isoformat()
    if STATE.get("last_pre_signal_daily_report_date") == today:
        return
    daily_report = _build_pre_signal_daily_report()
    parameter_stats = _build_pre_signal_parameter_stats()
    safe_save(DAILY_PRE_SIGNAL_REPORT_FILE, daily_report)
    safe_save(PRE_SIGNAL_PARAMETER_STATS_FILE, parameter_stats)
    STATE["last_pre_signal_daily_report_date"] = today


def _log_pre_signal_debug(total_symbols_scanned: int, after_volume_filter: int, total_candidates: int, total_rejected: int, total_saved: int, sheet_export_rows: int):
    log("[PRE-SIGNAL DEBUG]\n"
        f"total_symbols_scanned={total_symbols_scanned}\n"
        f"after_volume_filter={after_volume_filter}\n"
        f"total_candidates={total_candidates}\n"
        f"total_rejected={total_rejected}\n"
        f"total_saved={total_saved}\n"
        f"sheet_export_rows={sheet_export_rows}")


def run_pre_signal_scan(all_symbols: List[str]):
    now_s = now_ts_s()
    if now_s - int(STATE.get("last_pre_signal_scan_ts", 0)) < PRE_SIGNAL_SCAN_INTERVAL_SECONDS:
        return

    log(f"[PRE-SIGNAL] Source mode: {PRE_SIGNAL_SOURCE_MODE}")
    total_symbols_scanned = 0
    after_volume_filter = 0
    if PRE_SIGNAL_SOURCE_MODE == "ALL_FUTURES":
        universe = get_all_futures_usdt_symbols_for_pre_signal()
        total_symbols_scanned = int(STATE.get("last_pre_signal_total_futures_count", 0))
        after_volume_filter = 0
    else:
        try:
            ticker_map = _get_pre_signal_ticker_map()
        except Exception as e:
            log(f"[PRE-SIGNAL FALLBACK UNIVERSE ERR] {e}")
            ticker_map = {}
        universe = []
        for symbol in all_symbols:
            ticker = ticker_map.get(symbol, {})
            quote_volume = _vt_safe_float(ticker.get("quote_volume"), 0.0)
            daily_change_pct = _vt_safe_float(ticker.get("daily_change_pct"), 0.0)
            if not (PRE_SIGNAL_DAILY_CHANGE_MIN_PCT <= daily_change_pct <= PRE_SIGNAL_DAILY_CHANGE_MAX_PCT):
                continue
            universe.append((symbol, quote_volume, daily_change_pct))
        universe.sort(key=lambda x: x[1], reverse=True)
        if PRE_SIGNAL_MAX_SYMBOLS > 0:
            universe = universe[:PRE_SIGNAL_MAX_SYMBOLS]
        total_symbols_scanned = len(all_symbols)
        after_volume_filter = 0
        STATE["last_pre_signal_total_futures_count"] = total_symbols_scanned
        log("[PRE-SIGNAL]")
        log(f"Total futures symbols: {total_symbols_scanned}")
        log(f"Candidates after daily change filter: {len(universe)}")

    STATE["last_pre_signal_scan_volume_threshold"] = int(PRE_SIGNAL_MIN_24H_QUOTE_VOLUME)
    STATE["last_pre_signal_scan_projected_volume_threshold"] = int(PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME)
    STATE["last_pre_signal_sheet_volume_threshold"] = int(PRE_SIGNAL_SHEET_MIN_24H_QUOTE_VOLUME)
    STATE["last_pre_signal_sheet_projected_volume_threshold"] = int(PRE_SIGNAL_SHEET_MIN_PROJECTED_24H_VOLUME)

    print(f"[PRE-SIGNAL] Scanning {len(universe)} futures symbols", flush=True)
  

    if not universe:
        STATE["last_pre_signal_scan_ts"] = now_s
        STATE["last_pre_signal_scan_time"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        STATE["last_pre_signal_symbol_count"] = 0
        STATE["last_pre_signal_error"] = "NONE"
        STATE["last_pre_signal_after_volume_filter"] = after_volume_filter
        STATE["last_pre_signal_filtered_count"] = after_volume_filter
        STATE["last_pre_signal_generated_count"] = 0
        STATE["last_pre_signal_24h_volume_qualified"] = 0
        STATE["last_pre_signal_projected_volume_qualified"] = 0
        STATE["last_pre_signal_sheet_analyzed_count"] = 0
        STATE["last_pre_signal_sheet_visible_symbols"] = 0
        STATE["last_pre_signal_sheet_hidden_by_volume"] = 0
        STATE["last_pre_signal_healthy_count"] = 0
        STATE["last_pre_signal_caution_count"] = 0
        STATE["last_pre_signal_high_risk_count"] = 0
        STATE["last_pre_signal_warning_ratio"] = 0.0
        STATE["last_pre_signal_avg_warning_score"] = 0.0
        STATE["last_pre_signal_top_warning_reason"] = "NONE"
        STATE["last_pre_signal_top_warning_reason_count"] = 0
        _log_pre_signal_debug(total_symbols_scanned, after_volume_filter, 0, 0, 0, 0)
        log("[PRE-SIGNAL] Scan completed")
        return

    open_real_symbols = set(REAL_POSITIONS_TRACKER.keys())
    open_pre_symbols = {r.get("symbol") for r in load_open_pre_signals() if isinstance(r, dict)}
    cutoff = datetime.now(timezone.utc) - timedelta(hours=PRE_SIGNAL_COOLDOWN_HOURS)
    recent_pre_symbols = set()
    for item in load_pre_signals():
        if not isinstance(item, dict):
            continue
        ts = item.get("signal_time")
        try:
            if ts and datetime.fromisoformat(ts) >= cutoff:
                recent_pre_symbols.add(item.get("symbol"))
        except Exception:
            continue
    btc_ctx = _fetch_btc_context()
    scan_time_iso = _vt_now_iso()
    scan_records = []

    def _scan_one(item: Tuple[str, float, float]):
        symbol, quote_volume, daily_change_pct = item
        row = {
            "scan_time": scan_time_iso,
            "symbol": symbol,
            "quote_volume_24h": round(float(quote_volume), 2),
            "projected_24h_volume": 0.0,
            "volume_growth_factor": 0.0,
            "recent_1h_quote_volume": 0.0,
            "volume_24h_qualified": False,
            "volume_1h_qualified": False,
            "projected_volume_qualified": False,
            "volume_filter_passed": False,
            "daily_change_pct": round(float(daily_change_pct), 4),
            "daily_change_filter_passed": bool(PRE_SIGNAL_DAILY_CHANGE_MIN_PCT <= daily_change_pct <= PRE_SIGNAL_DAILY_CHANGE_MAX_PCT),
            "source_mode": PRE_SIGNAL_SOURCE_MODE,
            "timeframe": PRE_SIGNAL_TIMEFRAME,
            "lookback_candles": PRE_SIGNAL_LOOKBACK_CANDLES,
            "pre_signal": False,
        }
        if not row["daily_change_filter_passed"]:
            row["skip_reason"] = "DAILY_CHANGE_FILTER"
            return row, None

        klines = futures_get_klines(symbol, PRE_SIGNAL_TIMEFRAME, PRE_SIGNAL_LOOKBACK_CANDLES + 5)
        recent_candles = (klines or [])[-4:]
        recent_1h_quote_volume = 0.0
        for k in recent_candles:
            fallback_quote_volume = _vt_safe_float(k[KLINE_IDX_VOLUME], 0.0) * _vt_safe_float(k[KLINE_IDX_CLOSE], 0.0)
            recent_1h_quote_volume += _vt_safe_float(k[KLINE_IDX_QUOTE_VOLUME], fallback_quote_volume) if len(k) > KLINE_IDX_QUOTE_VOLUME else fallback_quote_volume
        row["recent_1h_quote_volume"] = round(float(recent_1h_quote_volume), 2)
        row["volume_1h_qualified"] = bool(recent_1h_quote_volume >= PRE_SIGNAL_MIN_1H_QUOTE_VOLUME)
        if not row["volume_1h_qualified"]:
            row["skip_reason"] = "LOW_1H_VOLUME"
            return row, None

        metrics = _compute_pre_signal_metrics(symbol, quote_volume, klines, btc_ctx)
        if not metrics:
            row["skip_reason"] = "INSUFFICIENT_DATA"
            return row, None
        row.update(metrics)
        row["daily_change_pct"] = round(float(daily_change_pct), 4)
        row["recent_1h_quote_volume"] = round(float(recent_1h_quote_volume), 2)
        row["volume_24h_qualified"] = bool(quote_volume >= PRE_SIGNAL_MIN_24H_QUOTE_VOLUME)
        row["volume_1h_qualified"] = bool(recent_1h_quote_volume >= PRE_SIGNAL_MIN_1H_QUOTE_VOLUME)
        row["projected_volume_qualified"] = bool(_vt_safe_float(row.get("projected_24h_volume"), 0.0) >= PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME)
        row["volume_filter_passed"] = bool(row["volume_1h_qualified"] and (row["volume_24h_qualified"] or row["projected_volume_qualified"]))
        if not row["volume_filter_passed"]:
            row["skip_reason"] = "VOLUME_FILTER"
            return row, None
        if symbol in open_real_symbols:
            row["skip_reason"] = "OPEN_POSITION"
            return row, None
        if symbol in open_pre_symbols:
            row["skip_reason"] = "OPEN_PRE_SIGNAL"
            return row, None
        if symbol in recent_pre_symbols:
            row["skip_reason"] = "COOLDOWN"
            return row, None
        entry_price = _vt_safe_float(klines[-1][4], 0.0) if klines else 0.0
        row["entry"] = round(entry_price, 8) if entry_price > 0 else 0.0

        decision = evaluate_pre_signal_thresholds(row)
        proximity = _build_pre_signal_proximity(row)
        row["threshold_checks"] = decision.get("checks", [])
        pre_signal_score = int(decision.get("pre_signal_score", 0))
        row["pre_signal_score"] = pre_signal_score
        row["parameter_score"] = decision.get("parameter_score", 0)
        row["day_bonus"] = decision.get("day_bonus", 0)
        row["hour_bonus"] = decision.get("hour_bonus", 0)
        row["score_penalty"] = decision.get("score_penalty", 0)
        row["score_breakdown"] = decision.get("score_breakdown", {})
        row["istanbul_weekday"] = decision.get("istanbul_weekday")
        row["istanbul_hour"] = decision.get("istanbul_hour")
        row["pass_count"] = proximity.get("pass_count", 0)
        row["near_count"] = proximity.get("near_count", 0)
        row["fail_count"] = proximity.get("fail_count", 0)
        row["reject_reasons"] = proximity.get("reject_reasons", [])
        row["would_pre_signal"] = bool(decision.get("is_pre_signal"))
        is_pre = bool(decision.get("is_pre_signal"))
        is_low_score = bool(
            not is_pre
            and PRE_SIGNAL_LOW_SCORE_MIN <= pre_signal_score <= PRE_SIGNAL_LOW_SCORE_MAX
        )
        row["pre_signal"] = is_pre
        row["qualified_pre_signal"] = is_pre
        row["low_score_pre_signal"] = is_low_score
        row["signal_tier"] = "QUALIFIED" if is_pre else "LOW_SCORE" if is_low_score else "REJECTED"
        if not (is_pre or is_low_score):
            row["skip_reason"] = "CONDITIONS_NOT_MET"
            return row, None

        signal_time = _vt_now_iso()

        # CORE_V1 is an execution/output gate. Raw scan rows remain available for analysis.
        core_v1 = evaluate_core_v1_filter(row, signal_time)
        row["core_v1_pass"] = bool(core_v1.get("passed"))
        row["core_v1_failed_checks"] = core_v1.get("failed_checks", [])
        row["core_v1_checks"] = core_v1.get("checks", {})
        row["core_v1_rules"] = core_v1.get("rules", {})
        row["minutes_whale_to_signal"] = core_v1.get("minutes_whale_to_signal")
        if CORE_V1_ENABLED and not row["core_v1_pass"]:
            row["skip_reason"] = "CORE_V1_FILTER"
            return row, None

        metric_keys = {
            "candles_15m",
            "price_change_4h_pct", "volume_change_4h_pct",
            "avg_volume_ratio", "max_volume_ratio",
            "avg_body_ratio", "max_body_ratio",
            "ema_fast_slope", "ema_slow_slope",
            "rsi_start", "rsi_end", "rsi_change",
            "highest_high", "lowest_low", "range_pct",
            "compression_score", "volume_acceleration",
            "whale_candle_count", "breakout_distance_pct",
            "trend_age", "atr_now",
            "btc_15m_change_pct", "btc_1h_change_pct",
            "btc_4h_change_pct", "btc_market_direction",
            "btc_alignment_with_signal", "quote_volume_24h",
            "projected_24h_volume", "volume_growth_factor",
            "daily_change_pct", "recent_1h_quote_volume",
            "first_whale_candle_time", "last_whale_candle_time",
            "pre_signal_score", "parameter_score",
            "day_bonus", "hour_bonus", "score_penalty", "score_breakdown",
            "istanbul_weekday", "istanbul_hour",
            "qualified_pre_signal", "low_score_pre_signal", "signal_tier",
            "core_v1_pass", "core_v1_failed_checks", "core_v1_checks", "core_v1_rules",
            "minutes_whale_to_signal",
        }
        signal_record = _build_pre_signal_trade_record(
            symbol=symbol,
            entry_price=round(entry_price, 8) if entry_price > 0 else 0.0,
            signal_time=signal_time,
            metrics={k: row.get(k) for k in metric_keys},
        )
        signal_record["qualified"] = is_pre
        signal_record["signal_tier"] = row["signal_tier"]
        return row, signal_record

    generated_signals = []
    with ThreadPoolExecutor(max_workers=PRE_SIGNAL_MAX_WORKERS) as ex:
        futs = [ex.submit(_scan_one, item) for item in universe]
        for f in as_completed(futs):
            try:
                row, signal_record = f.result()
            except Exception as e:
                log(f"[PRE SIGNAL SCAN ERR] {e}")
                continue
            scan_records.append(row)
            if signal_record:
                generated_signals.append(signal_record)
                recent_pre_symbols.add(signal_record.get("symbol"))

    append_pre_signal_scan_log(scan_records)
    for row in scan_records:
        append_pre_signal_live_state(row)
    for rec in generated_signals:
        telegram_message = _send_pre_signal_({
            "trade_id": rec.get("trade_id"),
            "symbol": rec.get("symbol"),
            "entry": rec.get("entry_price"),
            **(rec.get("metrics") or {}),
        })
        rec["telegram_message"] = telegram_message
        append_pre_signal_record(rec)
        append_open_pre_signal(rec)
        create_pre_signal_performance_record(rec, rec.get("metrics") or {})
        log(f"[PRE SIGNAL] {rec.get('symbol')} trade_id={rec.get('trade_id')} entry={rec.get('entry_price')} tp_pct={rec.get('tp_pct')}")

    qualified_24h_count = sum(1 for row in scan_records if bool(row.get("volume_24h_qualified")))
    qualified_1h_count = sum(1 for row in scan_records if bool(row.get("volume_1h_qualified")))
    qualified_projected_count = sum(1 for row in scan_records if bool(row.get("projected_volume_qualified")))
    after_volume_filter = sum(1 for row in scan_records if bool(row.get("volume_filter_passed")))
    STATE["last_pre_signal_after_volume_filter"] = after_volume_filter
    STATE["last_pre_signal_filtered_count"] = after_volume_filter
    STATE["last_pre_signal_24h_volume_qualified"] = qualified_24h_count
    STATE["last_pre_signal_projected_volume_qualified"] = qualified_projected_count
    log("[PRE-SIGNAL VOLUME]")
    log(f"24h qualified = {qualified_24h_count}")
    log(f"1h qualified = {qualified_1h_count}")
    log(f"Projected qualified = {qualified_projected_count}")
    log(f"Total analyzed = {after_volume_filter}")

    log(
        f"[PRE SIGNAL SCAN] scanned={len(scan_records)} "
        f"generated={len(generated_signals)} daily_change={PRE_SIGNAL_DAILY_CHANGE_MIN_PCT}..{PRE_SIGNAL_DAILY_CHANGE_MAX_PCT} "
        f"volume_1h_min={PRE_SIGNAL_MIN_1H_QUOTE_VOLUME} volume_24h_min={PRE_SIGNAL_MIN_24H_QUOTE_VOLUME} "
        f"projected_24h_min={PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME}"
    )
    log("[PRE-SIGNAL] Scan completed")
    STATE["last_pre_signal_scan_ts"] = now_s
    STATE["last_pre_signal_scan_time"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    STATE["last_pre_signal_symbol_count"] = len(scan_records)
    STATE["last_pre_signal_error"] = "NONE"
    STATE["last_pre_signal_generated_count"] = len(generated_signals)
    sheet_export_rows = export_all_pre_signal_params_to_sheets() if PRE_SIGNAL_TEST_EXPORT_ENABLED else 0
    total_candidates = sum(1 for row in scan_records if bool(row.get("would_pre_signal", row.get("pre_signal"))))
    total_rejected = sum(1 for row in scan_records if not bool(row.get("pre_signal")))
    _log_pre_signal_debug(total_symbols_scanned, after_volume_filter, total_candidates, total_rejected, len(generated_signals), sheet_export_rows)


def _compute_trend_age(closes: List[float], direction: str = "LONG") -> int:
    if not closes or len(closes) < 2:
        return 0
    age = 1
    cmp_long = direction.upper() == "LONG"
    for i in range(len(closes) - 1, 0, -1):
        if (cmp_long and closes[i] >= closes[i - 1]) or (not cmp_long and closes[i] <= closes[i - 1]):
            age += 1
        else:
            break
    return age


def _compute_volume_acceleration(volume_ratios: List[float]) -> float:
    if len(volume_ratios) < 4:
        return 0.0
    diffs = np.diff(np.array(volume_ratios, dtype=float))
    if len(diffs) < 2:
        return 0.0
    accel = np.diff(diffs)
    return float(np.mean(accel)) if len(accel) > 0 else 0.0


def _fetch_btc_context() -> dict:
    out = {
        "btc_15m_change_pct": None,
        "btc_1h_change_pct": None,
        "btc_4h_change_pct": None,
        "btc_market_direction": "UNKNOWN",
    }
    try:
        kl = futures_get_klines(BTC_REFERENCE_SYMBOL, PRE_SIGNAL_INTERVAL, PRE_SIGNAL_CANDLE_COUNT + 1)
        if not kl or len(kl) < 5:
            return out
        closes = [float(k[4]) for k in kl]
        out["btc_15m_change_pct"] = round(_safe_pct_change(closes[-2], closes[-1]), 4)
        out["btc_1h_change_pct"] = round(_safe_pct_change(closes[-5], closes[-1]), 4) if len(closes) >= 5 else None
        out["btc_4h_change_pct"] = round(_safe_pct_change(closes[0], closes[-1]), 4)
        if out["btc_4h_change_pct"] is not None:
            if out["btc_4h_change_pct"] > BTC_DIRECTION_UP_THRESHOLD_PCT:
                out["btc_market_direction"] = "UP"
            elif out["btc_4h_change_pct"] < BTC_DIRECTION_DOWN_THRESHOLD_PCT:
                out["btc_market_direction"] = "DOWN"
            else:
                out["btc_market_direction"] = "FLAT"
    except Exception as _btc_err:
        log(f"[PRE SIGNAL BTC CONTEXT ERR] {_btc_err}")
    return out


def build_pre_signal_context(symbol: str, direction: str, setup: dict, klines_15m: List[list], signal_price: float, signal_time_iso: str) -> dict:
    candles = klines_15m[-PRE_SIGNAL_CANDLE_COUNT:] if klines_15m else []
    if len(candles) < PRE_SIGNAL_CANDLE_COUNT:
        return {}
    try:
        opens = [float(k[1]) for k in candles]
        highs = [float(k[2]) for k in candles]
        lows = [float(k[3]) for k in candles]
        closes = [float(k[4]) for k in candles]
        volumes = [float(k[5]) for k in candles]
        ranges = [max(h - l, 1e-12) for h, l in zip(highs, lows)]
        body_ratios = [abs(c - o) / r for o, c, r in zip(opens, closes, ranges)]

        vol_series = pd.Series(volumes)
        vol_ma = vol_series.rolling(window=8, min_periods=1).mean()
        volume_ratios = (vol_series / vol_ma.replace(0, np.nan)).fillna(0.0).tolist()

        atr_vals = atr_like(highs, lows, closes, period=14)
        ema_fast_vals = ema(closes, 9)
        ema_slow_vals = ema(closes, 21)
        rsi_vals = rsi(closes, period=14)

        highest_high = max(highs)
        lowest_low = min(lows)
        range_pct = ((highest_high - lowest_low) / lowest_low * 100.0) if lowest_low > 0 else 0.0
        trend_created_at = setup.get("created_at")
        hours_to_breakout = None
        try:
            if trend_created_at:
                created_dt = datetime.fromisoformat(trend_created_at)
                signal_dt = datetime.fromisoformat(signal_time_iso)
                hours_to_breakout = round(max(0.0, (signal_dt - created_dt).total_seconds() / 3600.0), 4)
        except Exception:
            hours_to_breakout = None

        breakout_level = _vt_safe_float(
            setup.get("reference_level", (setup.get("pattern") or {}).get("swing_high", 0.0)),
            0.0,
        )
        breakout_distance_pct = 0.0
        if breakout_level > 0:
            breakout_distance_pct = ((float(signal_price) - breakout_level) / breakout_level) * 100.0

        pre_4h = {
            "candles_15m": [
                {
                    "open_time": int(k[0]),
                    "open": round(float(k[1]), 8),
                    "high": round(float(k[2]), 8),
                    "low": round(float(k[3]), 8),
                    "close": round(float(k[4]), 8),
                    "volume": round(float(k[5]), 4),
                    "volume_ratio": round(float(vr), 4),
                    "body_ratio": round(float(br), 4),
                }
                for k, vr, br in zip(candles, volume_ratios, body_ratios)
            ],
            "price_change_4h_pct": round(_safe_pct_change(closes[0], closes[-1]), 4),
            "volume_change_4h_pct": round(_safe_pct_change(volumes[0], volumes[-1]), 4),
            "avg_volume_ratio": round(float(np.mean(volume_ratios)), 4),
            "max_volume_ratio": round(float(np.max(volume_ratios)), 4),
            "avg_body_ratio": round(float(np.mean(body_ratios)), 4),
            "max_body_ratio": round(float(np.max(body_ratios)), 4),
            "atr_change_pct": round(_safe_pct_change(atr_vals[0], atr_vals[-1]), 4),
            "ema_fast_slope": round(_safe_pct_change(ema_fast_vals[max(0, len(ema_fast_vals) - EMA_SLOPE_LOOKBACK_CANDLES)], ema_fast_vals[-1]), 4),
            "ema_slow_slope": round(_safe_pct_change(ema_slow_vals[max(0, len(ema_slow_vals) - EMA_SLOPE_LOOKBACK_CANDLES)], ema_slow_vals[-1]), 4),
            "rsi_start": round(float(rsi_vals[0]), 4),
            "rsi_end": round(float(rsi_vals[-1]), 4),
            "rsi_change": round(float(rsi_vals[-1] - rsi_vals[0]), 4),
            "highest_high": round(float(highest_high), 8),
            "lowest_low": round(float(lowest_low), 8),
            "range_pct": round(float(range_pct), 4),
            "hours_to_breakout": hours_to_breakout,
            "compression_score": round(max(0.0, 100.0 - range_pct), 4),
            "volume_acceleration": round(_compute_volume_acceleration(volume_ratios), 6),
            "whale_candle_count": int(sum(1 for br in body_ratios if br > WHALE_CANDLE_BODY_RATIO_THRESHOLD)),
            "breakout_distance_pct": round(float(breakout_distance_pct), 4),
            "trend_age": _compute_trend_age(closes, direction=direction),
            "atr_now": round(float(atr_vals[-1]), 8),
            "atr_1h_ago": round(float(atr_vals[-5]), 8) if len(atr_vals) >= 5 else None,
            "atr_2h_ago": round(float(atr_vals[-9]), 8) if len(atr_vals) >= 9 else None,
            "volume_ratio_series": [round(float(v), 4) for v in volume_ratios],
            "body_ratio_series": [round(float(v), 4) for v in body_ratios],
        }
        pre_4h.update(_fetch_btc_context())
        btc_1h = _vt_safe_float(pre_4h.get("btc_1h_change_pct"), 0.0)
        if direction.upper() == "LONG":
            aligned = btc_1h > 0
        else:
            aligned = btc_1h < 0
        pre_4h["btc_alignment_with_signal"] = "YES" if aligned else "NO"
        return pre_4h
    except Exception as _ctx_err:
        log(f"[PRE SIGNAL CONTEXT BUILD ERR] {symbol}: {_ctx_err}")
        return {}


def build_pre_signal_record(symbol: str, direction: str, setup: dict, klines_15m: List[list], signal_price: float, signal_time_iso: str) -> dict:
    return {
        "symbol": symbol,
        "direction": direction,
        "signal_time": signal_time_iso,
        "status": "SIGNAL_CREATED",
        "pre_signal_context_log_only": PRE_SIGNAL_CONTEXT_LOG_ONLY,
        "filter_note": BREAKOUT_FILTER_NOTE,
        "pre_4h": build_pre_signal_context(
            symbol=symbol,
            direction=direction,
            setup=setup or {},
            klines_15m=klines_15m or [],
            signal_price=signal_price,
            signal_time_iso=signal_time_iso,
        ),
    }


def _classify_runner(trade):
    max_after_signal = _vt_safe_float(trade.get("max_after_signal_pct"), 0.0)
    pullback = _vt_safe_float(trade.get("pullback_after_signal_pct"), 0.0)
    volume_ratio = _vt_safe_float(trade.get("volume_ratio"), 0.0)
    body_ratio = _vt_safe_float(trade.get("body_ratio"), 0.0)
    if (
        max_after_signal >= RUNNER_MIN_MOVE_PCT
        and pullback <= RUNNER_MAX_PULLBACK_PCT
        and volume_ratio >= RUNNER_MIN_VOLUME_RATIO
        and body_ratio >= RUNNER_MIN_BODY_RATIO
    ):
        return "MOMENTUM_RUNNER"
    return "MISSED_RUNNER"


def load_virtual_trades():
    if not os.path.exists(VIRTUAL_FILE):
        return []
    try:
        with open(VIRTUAL_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_virtual_trades(data):
    os.makedirs(os.path.dirname(VIRTUAL_FILE), exist_ok=True)
    with open(VIRTUAL_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def cleanup_old_trades():
    data = load_virtual_trades()
    limit = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)
    cleaned = []
    for t in data:
        try:
            created = datetime.fromisoformat(t["created_at"])
            if created >= limit:
                cleaned.append(t)
        except Exception:
            cleaned.append(t)
    save_virtual_trades(cleaned)


def _create_hybrid_virtual_entries(symbol: str, current_price: float,
                                    confidence: int, setup: dict,
                                    momentum_score: int,
                                    pre_signal_record: Optional[dict] = None):
    """
    Hybrid Entry: 35% immediate + 65% retest virtual positions.

    Opened only in virtual mode (no real trade).  The two legs are stored
    separately in the virtual trades JSON with 'hybrid_leg' metadata so the
    AI can later evaluate which leg performed better.

    Logs to Telegram (unless quiet hours) with a clear summary.
    """
    sd = _build_virtual_setup_context(setup, momentum_score=momentum_score)
    dyn_tp_pct = _momentum_tp_pct(momentum_score)

    # Leg 1 — immediate (35 %)
    reason_imm = (f"HYBRID_IMMEDIATE (momentum_score={momentum_score}) "
                  f"35% entry at market price")
    sd1 = {**sd, "hybrid_leg": "IMMEDIATE_35PCT",
           "momentum_score": momentum_score, "hybrid_entry_pct": 35}
    created1 = create_virtual_long(
        symbol=symbol, entry_level=current_price, current_price=current_price,
        confidence=confidence, reason=reason_imm, setup_data=sd1,
        pre_signal_record=pre_signal_record,
    )

    # Leg 2 — retest (65%): target entry at fib_382 pullback if available,
    # else 0.5% below current price
    ref = float(setup.get("reference_level") or setup.get("swing_high") or current_price)
    swing_low = float(setup.get("swing_low") or current_price * 0.95)
    fib_382 = ref - 0.382 * (ref - swing_low)
    # Use fib_382 only if it's actually below the current price (a proper pullback target)
    retest_entry = round(float(fib_382) if fib_382 < current_price else current_price * 0.995, 8)

    reason_ret = (f"HYBRID_RETEST (momentum_score={momentum_score}) "
                  f"65% entry at fib38.2 retest")
    sd2 = {**sd, "hybrid_leg": "RETEST_65PCT",
           "momentum_score": momentum_score, "hybrid_entry_pct": 65}
    # If the immediate leg was not created, the symbol already has an active virtual trade
    # — skip both legs entirely.
    created2 = False
    if not created1:
        log(f"[HYBRID ENTRY] {symbol} — skipped (active virtual trade already exists)")
        return

    # The retest leg is appended directly (bypassing create_virtual_long which would
    # reject it as a duplicate since the immediate leg is now WAIT_ENTRY/OPEN for the
    # same symbol).  It targets a lower entry price so it can co-exist as a separate record.
    data = load_virtual_trades()
    now_iso = _vt_now_iso()
    sd2_full = sd2.copy()
    breakout_level = float(sd2.get("breakout_level") or
                           sd2.get("reference_level") or current_price)
    breakout_dist = (current_price - breakout_level) / breakout_level if breakout_level > 0 else 0.0
    retest_trade = {
        "id": f"{symbol}_hyb_ret_{int(time.time())}",
        "symbol": symbol,
        "direction": "LONG",
        "status": "WAIT_ENTRY",
        "aftermath_label": None,
        "breakout_level": round(breakout_level, 8),
        "entry_level": retest_entry,
         "tp_level": round(retest_entry * (1 + dyn_tp_pct), 8),
         "tp_pct": dyn_tp_pct,
        "signal_price": current_price,
        "current_price_at_signal": current_price,
        "confidence": confidence,
        "reason": reason_ret,
        "signal_time": now_iso,
        "created_at": now_iso,
        "entry_hit_at": None, "entry_touched": False,
        "entry_delay_minutes": None, "age_hours": 0.0,
        "tp_hit_time": None, "tp_hit": False, "tp_hit_minutes": None,
        "closed_at": None, "close_minutes": None,
        "floating_pnl_pct": 0.0, "max_profit_pct": 0.0,
        "max_drawdown_pct": 0.0, "max_after_signal_pct": 0.0,
        "pullback_after_signal_pct": 0.0,
        "peak_after_signal_price": current_price,
        "trough_after_peak_price": current_price,
        "tp_missed_by_pct": None,
        "price_back_to_entry": False,
        "close_reason": None,
        "breakout_distance_pct": round(breakout_dist, 4),
        "volume_ratio": _extract_setup_quality_metrics(sd2)[0],
        "body_ratio": _extract_setup_quality_metrics(sd2)[1],
        "fake_breakout": bool(sd2.get("fake_breakout", False)),
        "retest_done": bool(sd2.get("retest_confirmed", False)),
        "pre_signal_context": (pre_signal_record or {}).get("pre_4h"),
        "setup": sd2_full,
    }
    data.append(retest_trade)
    save_virtual_trades(data)
    created2 = True

    log(f"[HYBRID ENTRY] {symbol} — leg1(imm)={created1} leg2(ret)={created2} "
        f"momentum={momentum_score} imm_entry={current_price} ret_entry={retest_entry}")

    tp1 = round(current_price * (1 + dyn_tp_pct), 8)
    tp2 = round(retest_entry * (1 + dyn_tp_pct), 8)
    tp_pct_show = round(dyn_tp_pct * 100, 2)
    tg_send(
        f"⚡ HYBRID VIRTUAL ENTRY — {symbol}\n"
        f"Momentum Score: {momentum_score}/100\n"
        f"━━━━━━━━━━━━━━━━\n"
        f"🟢 35% Immediate  | Entry: {current_price} | TP: {tp1}\n"
        f"🔵 65% Retest     | Entry: {retest_entry} | TP: {tp2}\n"
        f"🎯 Dynamic TP: +{tp_pct_show}%\n"
        f"  (retest @ fib38.2 pullback)\n"
        f"time: {now_local_iso()}{get_real_window_warning_note()}"
    )



def create_virtual_long(symbol, entry_level, current_price, confidence, reason, setup_data=None, pre_signal_record: Optional[dict] = None):
    data = load_virtual_trades()
    for t in data:
        if t["symbol"] == symbol and t["status"] in ("WAIT_ENTRY", "OPEN"):
            return False
    now_iso = _vt_now_iso()
    sd = setup_data or {}
    bl = sd.get("breakout_level")
    rl = sd.get("reference_level")
    breakout_level = float(bl if bl is not None else (rl if rl is not None else entry_level))
    retest_done = bool(sd.get("retest_confirmed", False))
    fake_breakout = bool(sd.get("fake_breakout", False))
    signal_price = float(current_price) if current_price else float(entry_level)
    breakout_distance_pct = 0.0
    if breakout_level > 0:
        breakout_distance_pct = ((signal_price - breakout_level) / breakout_level)
    volume_ratio, body_ratio = _extract_setup_quality_metrics(sd)
    dyn_tp_pct = _momentum_tp_pct(_vt_safe_float(sd.get("momentum_score"), 0))
    trade = {
        "id": f"{symbol}_{int(time.time())}",
        "symbol": symbol,
        "direction": "LONG",
        "status": "WAIT_ENTRY",
        "aftermath_label": None,
        "breakout_level": round(breakout_level, 8),
        "entry_level": float(entry_level),
        "tp_level": round(float(entry_level) * (1 + dyn_tp_pct), 8),
        "tp_pct": dyn_tp_pct,
        "signal_price": signal_price,
        "current_price_at_signal": signal_price,
        "confidence": confidence,
        "reason": reason,
        "signal_time": now_iso,
        "created_at": now_iso,
        "entry_hit_at": None,
        "entry_touched": False,
        "entry_delay_minutes": None,
        "age_hours": 0.0,
        "tp_hit_time": None,
        "tp_hit": False,
        "tp_hit_minutes": None,
        "closed_at": None,
        "close_minutes": None,
        "floating_pnl_pct": 0.0,
        "max_profit_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "max_after_signal_pct": 0.0,
        "pullback_after_signal_pct": 0.0,
        "peak_after_signal_price": signal_price,
        "trough_after_peak_price": signal_price,
        "tp_missed_by_pct": None,
        "price_back_to_entry": False,
        "close_reason": None,
        "breakout_distance_pct": round(breakout_distance_pct, 4),
        "volume_ratio": volume_ratio,
        "body_ratio": body_ratio,
        "fake_breakout": fake_breakout,
        "retest_done": retest_done,
        "pre_signal_context": (pre_signal_record or {}).get("pre_4h"),
        "setup": sd,
    }
    data.append(trade)
    save_virtual_trades(data)
    return True


def update_virtual_trades(symbol, last_price):
    data = load_virtual_trades()
    changed = False
    now_dt = datetime.now(timezone.utc)
    for t in data:
        if t["symbol"] != symbol:
            continue
        if t.get("status") in ("TP_CLOSED", "MISSED_RUNNER", "ENTRY_NOT_TOUCHED_AND_FAILED", "FAKE_BREAKOUT", "OVEREXTENDED_LOSS"):
            continue
        price = float(last_price)
        if t["status"] == "WAIT_ENTRY":
            signal_price = _vt_safe_float(t.get("signal_price") or t.get("current_price_at_signal"), t.get("entry_level"))
            entry = _vt_safe_float(t.get("entry_level"), 0.0)
            tp = _vt_safe_float(t.get("tp_level"), entry * (1 + TP_PCT))
            if signal_price > 0:
                peak_price = _vt_safe_float(t.get("peak_after_signal_price"), signal_price)
                trough_after_peak = _vt_safe_float(t.get("trough_after_peak_price"), peak_price)
                if price > peak_price:
                    peak_price = price
                    trough_after_peak = price
                else:
                    trough_after_peak = min(trough_after_peak, price)
                t["peak_after_signal_price"] = peak_price
                t["trough_after_peak_price"] = trough_after_peak
                t["max_after_signal_pct"] = max(0.0, (peak_price - signal_price) / signal_price)
                if peak_price > 0:
                    t["pullback_after_signal_pct"] = max(0.0, (peak_price - trough_after_peak) / peak_price)
                else:
                    t["pullback_after_signal_pct"] = 0.0

            t["age_hours"] = round((_vt_minutes_between(t.get("signal_time") or t.get("created_at"), now_dt) or 0.0) / 60.0, 2)

            if price <= entry:
                t["status"] = "OPEN"
                t["entry_hit_at"] = _vt_now_iso()
                t["entry_touched"] = True
                t["entry_delay_minutes"] = _vt_minutes_between(t.get("signal_time") or t.get("created_at"), now_dt)
                changed = True
            elif price >= tp:
                t["status"] = "MISSED_RUNNER"
                t["aftermath_label"] = _classify_runner(t)
                t["closed_at"] = _vt_now_iso()
                t["close_reason"] = "ENTRY_NOT_TOUCHED_PRICE_RAN"
                changed = True
            else:
                inv = _vt_safe_float((t.get("setup") or {}).get("invalidation_level"), 0.0)
                age_hours = _vt_safe_float(t.get("age_hours"), 0.0)
                inv_break = inv * (1 - WAIT_ENTRY_INVALIDATION_BUFFER_PCT)
                if inv > 0 and age_hours >= VIRTUAL_STUCK_HOURS and price < inv_break:
                    t["status"] = "ENTRY_NOT_TOUCHED_AND_FAILED"
                    t["aftermath_label"] = "ENTRY_NOT_TOUCHED_AND_FAILED"
                    t["closed_at"] = _vt_now_iso()
                    t["close_reason"] = "INVALIDATED_BEFORE_ENTRY"
                    changed = True
        elif t["status"] == "OPEN":
            entry = float(t["entry_level"])
            tp = float(t["tp_level"])
            profit_pct = (price - entry) / entry
            t["max_profit_pct"] = max(float(t.get("max_profit_pct", 0)), profit_pct)
            drawdown_pct = (price - entry) / entry
            t["max_drawdown_pct"] = min(float(t.get("max_drawdown_pct", 0)), drawdown_pct)
            t["floating_pnl_pct"] = profit_pct
            age_mins = _vt_minutes_between(t.get("entry_hit_at") or t.get("created_at"), now_dt)
            t["age_hours"] = round((age_mins or 0.0) / 60.0, 2)
            if float(t.get("max_profit_pct", 0)) > 0 and price <= entry:
                t["price_back_to_entry"] = True
            t["tp_missed_by_pct"] = round(max(0.0, TP_PCT - float(t.get("max_profit_pct", 0))), 6)
            if price >= tp:
                t["status"] = "TP_CLOSED"
                t["closed_at"] = _vt_now_iso()
                t["tp_hit_time"] = t["closed_at"]
                t["tp_hit"] = True
                close_minutes = _vt_minutes_between(t.get("entry_hit_at") or t.get("created_at"))
                t["close_minutes"] = close_minutes
                t["tp_hit_minutes"] = t["close_minutes"]
                if t["close_minutes"] is not None and t["close_minutes"] <= VIRTUAL_FAST_TP_MINUTES:
                    t["aftermath_label"] = "TP_FAST_WIN"
                elif t["close_minutes"] is not None:
                    t["aftermath_label"] = "TP_SLOW_WIN"
                else:
                    t["aftermath_label"] = "TP_WIN_TIMING_UNKNOWN"
                t["close_reason"] = "TP_REACHED"
                changed = True
            else:
                age_hours = _vt_safe_float(t.get("age_hours"), 0.0)
                if age_hours >= VIRTUAL_STUCK_HOURS:
                    t["aftermath_label"] = "LONG_STUCK_TRADE"
                    if t.get("fake_breakout"):
                        t["aftermath_label"] = "FAKE_BREAKOUT"
                    if float(t.get("max_drawdown_pct", 0)) <= OVEREXTENDED_DRAWDOWN_PCT:
                        t["aftermath_label"] = "OVEREXTENDED_LOSS"
                changed = True
    if changed:
        save_virtual_trades(data)
    return changed


def _find_best_confidence_threshold(data):
    best = None
    for threshold in range(60, 96, 5):
        filtered = [t for t in data if int(t.get("confidence", 0)) >= threshold]
        if len(filtered) < 5:
            continue
        closed = [t for t in filtered if t["status"] == "TP_CLOSED"]
        rate = len(closed) / len(filtered)
        if best is None or rate > best["success_rate"]:
            best = {
                "confidence": threshold,
                "sample": len(filtered),
                "success_rate": round(rate * 100, 2),
            }
    return best


def _make_entry_recommendation(data):
    closed = [t for t in data if t.get("status") == "TP_CLOSED"]
    if len(data) < 20:
        return "Henüz karar için az veri var. En az 20 sanal işlem beklenmeli."
    success_rate = len(closed) / len(data)
    label_counts = {}
    for t in data:
        lb = t.get("aftermath_label") or t.get("status") or "UNKNOWN"
        label_counts[lb] = label_counts.get(lb, 0) + 1
    runner_count = label_counts.get("MISSED_RUNNER", 0) + label_counts.get("MOMENTUM_RUNNER", 0)
    runner_rate = runner_count / len(data) if data else 0
    if runner_rate >= RUNNER_HIGH_RATE_THRESHOLD:
        return "Runner oranı yüksek. Güçlü hacim/body koşullarında retest beklemek yerine chase entry düşünülebilir."
    if success_rate >= 0.65:
        return "Entry sistemi güçlü. Confirmed LONG sonrası entry level kullanılabilir."
    elif success_rate >= 0.45:
        return "Orta kalite. Sadece confidence yüksekse işlem açılmalı."
    else:
        return "Zayıf. Confirmed LONG tek başına yeterli değil, ekstra filtre gerekli."


def save_breakout_stats(stats: dict):
    """Persist breakout analysis stats to BREAKOUT_STATS_FILE."""
    try:
        os.makedirs(os.path.dirname(BREAKOUT_STATS_FILE), exist_ok=True)
        stats_with_ts = dict(stats)
        stats_with_ts["updated_at"] = _vt_now_iso()
        with open(BREAKOUT_STATS_FILE, "w", encoding="utf-8") as f:
            json.dump(stats_with_ts, f, indent=2, ensure_ascii=False)
    except Exception as e:
        log(f"[BREAKOUT STATS SAVE ERR] {e}")


def analyze_virtual_trades():
    data = load_virtual_trades()
    closed = [t for t in data if t.get("status") == "TP_CLOSED"]
    open_trades = [t for t in data if t.get("status") == "OPEN"]
    missed_trades = [
        t for t in data
        if t.get("status") == "MISSED_RUNNER"
        or (t.get("aftermath_label") in ("MISSED_RUNNER", "MOMENTUM_RUNNER"))
    ]
    waiting_trades = [t for t in data if t.get("status") == "WAIT_ENTRY"]
    resolved_trades = [t for t in data if t.get("status") in ("TP_CLOSED", "MISSED_RUNNER", "ENTRY_NOT_TOUCHED_AND_FAILED", "FAKE_BREAKOUT", "OVEREXTENDED_LOSS")]
    if not data:
        return {"total": 0, "message": "Yeterli veri yok"}

    def _avg_metric(items: List[dict], key: str) -> Optional[float]:
        vals = []
        for item in items:
            try:
                v = float(item.get(key, 0.0))
                if np.isfinite(v):
                    vals.append(v)
            except (TypeError, ValueError):
                continue
        if not vals:
            return None
        return round(float(np.mean(vals)), 4)

    label_counts = {}
    for t in data:
        lb = t.get("aftermath_label") or t.get("status") or "UNKNOWN"
        label_counts[lb] = label_counts.get(lb, 0) + 1
    avg_close = None
    if closed:
        valid_minutes = [t["close_minutes"] for t in closed if t.get("close_minutes") is not None]
        if valid_minutes:
            avg_close = sum(valid_minutes) / len(valid_minutes)
    per_breakout = []
    for t in data:
        per_breakout.append({
            "id":               t.get("id"),
            "symbol":           t.get("symbol"),
            "breakout_level":   t.get("breakout_level"),
            "entry_level":      t.get("entry_level"),
            "max_drawdown_pct": t.get("max_drawdown_pct"),
            "max_profit_pct":   t.get("max_profit_pct"),
            "entry_touched":    t.get("entry_touched", False),
            "entry_delay_minutes": t.get("entry_delay_minutes"),
            "tp_hit_time":      t.get("tp_hit_time"),
            "fake_breakout":    t.get("fake_breakout", False),
            "retest_done":      t.get("retest_done", False),
            "aftermath_label":  t.get("aftermath_label"),
            "status":           t.get("status"),
            "created_at":       t.get("created_at"),
        })
    stats = {
        "total": len(data),
        "closed_count": len(closed),
        "resolved_count": len(resolved_trades),
        "open_count": len(open_trades),
        "waiting_count": len(waiting_trades),
        "tp_success_rate": round(len(closed) / len(data) * 100, 2),
        "avg_close_minutes": round(avg_close, 2) if avg_close else None,
        "tp_avg_volume_ratio": _avg_metric(closed, "volume_ratio"),
        "tp_avg_body_ratio": _avg_metric(closed, "body_ratio"),
        "open_avg_volume_ratio": _avg_metric(open_trades, "volume_ratio"),
        "missed_avg_body_ratio": _avg_metric(missed_trades, "body_ratio"),
        "label_counts": label_counts,
        "best_confidence_min": _find_best_confidence_threshold(data),
        "recommendation": _make_entry_recommendation(data),
        "breakouts": per_breakout,
    }
    save_breakout_stats(stats)
    return stats

# ===================== TIME-BASED UTILITIES =====================


def get_current_utc_hour():
    """Get current UTC hour (0-23)"""
    return datetime.now(timezone.utc).hour


def get_current_utc_minute_of_day():
    now_utc = datetime.now(timezone.utc)
    return now_utc.hour * 60 + now_utc.minute


def is_real_trade_active_window_now() -> bool:
    minute = get_current_utc_minute_of_day()
    for start_min, end_min in REAL_TRADE_ACTIVE_WINDOWS_UTC:
        if start_min <= minute <= end_min:
            return True
    return False


def get_real_window_warning_note() -> str:
    if is_real_trade_active_window_now():
        return ""
    return "\n⚠️ TEHLİKELİ BÖLGE: Sinyal aktif işlem saatleri dışında üretildi."


def is_in_time_window(start_hour, end_hour):
    """
    Check if current UTC time is within the specified hour window.
    Handles wrap-around for windows that cross midnight.
    
    Args:
        start_hour: Start hour in UTC (0-23)
        end_hour: End hour in UTC (0-23)
    
    Returns:
        bool: True if current time is within window
    """
    current_hour = get_current_utc_hour()
    
    if start_hour <= end_hour:
        # Normal window (e.g., 8-10)
        return start_hour <= current_hour < end_hour
    else:
        # Wrap-around window (e.g., 23-2)
        return current_hour >= start_hour or current_hour < end_hour

def gmt_to_utc(gmt_hour):
    """Convert GMT hour to UTC hour (they're the same, but kept for clarity)"""
    return gmt_hour

def est_to_utc(est_hour):
    """Convert EST hour to UTC hour (EST = UTC-5)"""
    utc_hour = est_hour + 5
    return utc_hour % 24


# ===================== SIGNAL TRACKER =====================

FOLLOWUP_MINUTES = 15          # minutes to wait before evaluating a signal
FOLLOWUP_KLINE_INTERVAL = "1m" # kline interval used for follow-up analysis
FOLLOWUP_KLINE_LIMIT = 30      # number of klines to fetch for analysis
FOLLOWUP_RECENT_CANDLES = 3    # candles used for direction confirmation
FOLLOWUP_TOLERANCE = 0.001     # 0.1% tolerance zone around the reference level
BINANCE_SPOT_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
DEFAULT_LONG_SL_MULTIPLIER  = 0.97  # fallback SL distance for LONG when signal has no SL
DEFAULT_SHORT_SL_MULTIPLIER = 1.03  # fallback SL distance for SHORT when signal has no SL


@dataclass
class SignalEvent:
    symbol: str
    side: str                        # LONG / SHORT
    signal_time: datetime
    entry_price: float
    reference_level: float
    invalidation_level: float
    interval: str = FOLLOWUP_KLINE_INTERVAL
    status: str = "TRACKING"
    decision: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def _tracker_get_klines(symbol: str, interval: str, limit: int):
    params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
    r = requests.get(BINANCE_SPOT_KLINES_URL, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def _tracker_is_rising(closes: List[float]) -> bool:
    if len(closes) < 3:
        return False
    return closes[-3] < closes[-2] < closes[-1]


def _tracker_is_falling(closes: List[float]) -> bool:
    if len(closes) < 3:
        return False
    return closes[-3] > closes[-2] > closes[-1]


def compare_with_tolerance(
    last_close: float,
    reference_level: float,
    invalidation_level: float,
    side: str,
    tolerance_pct: float = FOLLOWUP_TOLERANCE,
) -> str:
    """Return a classification string based on how last_close compares to
    reference_level and invalidation_level, using a tolerance zone to avoid
    misclassifications from tiny price differences.

    Returns one of:
        CONFIRMED_LONG / CONFIRMED_SHORT
        WEAK_LONG      / WEAK_SHORT
        FAILED_LONG    / FAILED_SHORT
        NEUTRAL_ZONE
    """
    tolerance = reference_level * tolerance_pct
    side = side.upper()

    if side == "LONG":
        if last_close > reference_level + tolerance:
            return "CONFIRMED_LONG"
        elif last_close < invalidation_level:
            return "FAILED_LONG"
        elif last_close < reference_level - tolerance:
            return "WEAK_LONG"
        else:
            return "NEUTRAL_ZONE"

    elif side == "SHORT":
        if last_close < reference_level - tolerance:
            return "CONFIRMED_SHORT"
        elif last_close > invalidation_level:
            return "FAILED_SHORT"
        elif last_close > reference_level + tolerance:
            return "WEAK_SHORT"
        else:
            return "NEUTRAL_ZONE"

    return "NEUTRAL_ZONE"


def evaluate_signal_after_followup(signal: SignalEvent) -> SignalEvent:
    try:
        klines = _tracker_get_klines(signal.symbol, signal.interval, FOLLOWUP_KLINE_LIMIT)
    except Exception as e:
        signal.status = "FAILED"
        signal.decision = "DATA_ERROR"
        signal.notes.append(f"Kline verisi alınamadı: {e}")
        return signal

    closes = [float(k[4]) for k in klines]
    highs  = [float(k[2]) for k in klines]
    lows   = [float(k[3]) for k in klines]

    last_close = closes[-1]
    recent_closes = closes[-FOLLOWUP_RECENT_CANDLES:]

    signal.notes.append(f"Son kapanış: {last_close}")
    signal.notes.append(f"Referans seviye: {signal.reference_level}")
    signal.notes.append(f"İnvalidasyon: {signal.invalidation_level}")

    side = signal.side.upper()

    classification = compare_with_tolerance(
        last_close, signal.reference_level, signal.invalidation_level, side
    )

    if side == "LONG":
        if classification == "CONFIRMED_LONG" and _tracker_is_rising(recent_closes):
            signal.status = "CONFIRMED"
            signal.decision = "CONFIRMED_LONG"
            signal.notes.append("Fiyat referans üstünde kaldı ve son kapanışlar yükseliyor.")
        elif classification == "FAILED_LONG":
            signal.status = "FAILED"
            signal.decision = "FAILED_LONG"
            signal.notes.append("Fiyat invalidation seviyesinin altına indi.")
        elif classification == "WEAK_LONG":
            signal.status = "FAILED"
            signal.decision = "WEAK_LONG"
            signal.notes.append("Fiyat referans üstünde tutunamadı.")
        else:
            signal.status = "NEUTRAL"
            signal.decision = "NEUTRAL_LONG"
            signal.notes.append("Long yapı tamamen bozulmadı ama güçlü teyit de gelmedi.")

    elif side == "SHORT":
        if classification == "CONFIRMED_SHORT" and _tracker_is_falling(recent_closes):
            signal.status = "CONFIRMED"
            signal.decision = "CONFIRMED_SHORT"
            signal.notes.append("Fiyat referans altında kaldı ve son kapanışlar düşüyor.")
        elif classification == "FAILED_SHORT":
            signal.status = "FAILED"
            signal.decision = "FAILED_SHORT"
            signal.notes.append("Fiyat invalidation seviyesinin üstüne çıktı.")
        elif classification == "WEAK_SHORT":
            signal.status = "FAILED"
            signal.decision = "WEAK_SHORT"
            signal.notes.append("Fiyat referans altında tutunamadı.")
        else:
            signal.status = "NEUTRAL"
            signal.decision = "NEUTRAL_SHORT"
            signal.notes.append("Short yapı tamamen bozulmadı ama güçlü teyit de gelmedi.")
    else:
        signal.status = "FAILED"
        signal.decision = "UNKNOWN"
        signal.notes.append("Signal side tanınmadı.")

    return signal


class MultiCoinSignalTracker:
    def __init__(self, followup_minutes: int = FOLLOWUP_MINUTES):
        self.followup_minutes = followup_minutes
        self.active_signals: Dict[str, SignalEvent] = {}
        self.finished_signals: List[SignalEvent] = []

    def _make_key(self, symbol: str, side: str) -> str:
        return f"{symbol.upper()}_{side.upper()}"

    def add_signal(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        reference_level: float,
        invalidation_level: float,
        interval: str = FOLLOWUP_KLINE_INTERVAL,
    ):
        key = self._make_key(symbol, side)
        if key in self.active_signals:
            return  # already tracking

        signal = SignalEvent(
            symbol=symbol.upper(),
            side=side.upper(),
            signal_time=datetime.now(timezone.utc),
            entry_price=entry_price,
            reference_level=reference_level,
            invalidation_level=invalidation_level,
            interval=interval,
        )
        self.active_signals[key] = signal
        log(f"[SIGNAL TRACKER] {signal.symbol} {signal.side} takibe alındı. "
            f"Entry:{entry_price} Ref:{reference_level} Inv:{invalidation_level}")

    def process_signals(self):
        if not self.active_signals:
            return

        finished_keys = []
        for key, signal in list(self.active_signals.items()):
            elapsed = datetime.now(timezone.utc) - signal.signal_time
            if elapsed >= timedelta(minutes=self.followup_minutes):
                result = evaluate_signal_after_followup(signal)
                self._send_result(result)
                self.finished_signals.append(result)
                finished_keys.append(key)

        for key in finished_keys:
            del self.active_signals[key]

    @staticmethod
    def _send_result(signal: SignalEvent):
        log(f"[SIGNAL TRACKER RESULT] {signal.symbol} {signal.side} → {signal.decision}")
        if signal.decision != "CONFIRMED_LONG":
            return
        msg = (
            f"✅ FOLLOW-UP SONUCU — {signal.symbol} {signal.side}\n"
            f"Karar: {signal.decision}\n"
            f"Entry: {signal.entry_price}\n"
            f"Referans: {signal.reference_level}\n"
            f"İnvalidasyon: {signal.invalidation_level}\n"
        )
        for note in signal.notes:
            msg += f"• {note}\n"
        tg_send(msg)


SIGNAL_TRACKER = MultiCoinSignalTracker(followup_minutes=FOLLOWUP_MINUTES)


# ===================== INDICATORS =====================

def ema(vals,n):
    k=2/(n+1); e=[vals[0]]
    for v in vals[1:]: e.append(v*k+e[-1]*(1-k))
    return e

def rsi(vals,period=14):
    if len(vals)<period+2: return [50]*len(vals)
    d=np.diff(vals); g=np.maximum(d,0); l=-np.minimum(d,0)
    ag=np.mean(g[:period]); al=np.mean(l[:period])
    out=[50]*period
    for i in range(period,len(d)):
        ag=(ag*(period-1)+g[i])/period; al=(al*(period-1)+l[i])/period
        rs=ag/al if al>0 else 0
        out.append(100-100/(1+rs))
    return [50]*(len(vals)-len(out))+out

def macd(vals,fast=12,slow=26,signal=9):
    ema_fast=ema(vals,fast)
    ema_slow=ema(vals,slow)
    macd_line=np.array(ema_fast)-np.array(ema_slow)
    sig_line=ema(macd_line.tolist(),signal)
    hist=macd_line-np.array(sig_line)
    return macd_line.tolist(),sig_line,hist.tolist()

def schaff_tc(vals,fast=23,slow=50,cycle=10):
    macd_line,_,_=macd(vals,fast,slow,cycle)
    return rsi(macd_line,cycle)

def atr_like(h,l,c,period=14):
    tr=[]
    for i in range(len(h)):
        if i==0: tr.append(h[i]-l[i])
        else: tr.append(max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1])))
    a=[sum(tr[:period])/period]
    for i in range(period,len(tr)): a.append((a[-1]*(period-1)+tr[i])/period)
    return [0]*(len(h)-len(a))+a

def supertrend(highs, lows, closes, period=10, multiplier=3.0):
    """
    Calculate SuperTrend indicator
    Returns: (supertrend_values, supertrend_direction)
    direction: "UP" for bullish, "DOWN" for bearish
    """
    atr_vals = atr_like(highs, lows, closes, period)
    
    basic_ub = []
    basic_lb = []
    for i in range(len(closes)):
        hl_avg = (highs[i] + lows[i]) / 2.0
        basic_ub.append(hl_avg + multiplier * atr_vals[i])
        basic_lb.append(hl_avg - multiplier * atr_vals[i])
    
    final_ub = [basic_ub[0]]
    final_lb = [basic_lb[0]]
    
    for i in range(1, len(closes)):
        # Upper band
        if basic_ub[i] < final_ub[i-1] or closes[i-1] > final_ub[i-1]:
            final_ub.append(basic_ub[i])
        else:
            final_ub.append(final_ub[i-1])
        
        # Lower band
        if basic_lb[i] > final_lb[i-1] or closes[i-1] < final_lb[i-1]:
            final_lb.append(basic_lb[i])
        else:
            final_lb.append(final_lb[i-1])
    
    # Determine SuperTrend and direction
    st_values = []
    st_direction = []
    
    # Initial direction
    if closes[0] <= final_ub[0]:
        st_values.append(final_ub[0])
        st_direction.append("DOWN")
    else:
        st_values.append(final_lb[0])
        st_direction.append("UP")
    
    for i in range(1, len(closes)):
        if st_direction[i-1] == "UP":
            if closes[i] <= final_lb[i]:
                st_values.append(final_ub[i])
                st_direction.append("DOWN")
            else:
                st_values.append(final_lb[i])
                st_direction.append("UP")
        else:  # DOWN
            if closes[i] >= final_ub[i]:
                st_values.append(final_lb[i])
                st_direction.append("UP")
            else:
                st_values.append(final_ub[i])
                st_direction.append("DOWN")
    
    return st_values, st_direction

def bollinger_bands(vals, period=20, std_dev=2.0):
    """
    Calculate Bollinger Bands
    Returns: (middle_band, upper_band, lower_band, bandwidth)
    """
    if len(vals) < period:
        return [vals[0]] * len(vals), [vals[0]] * len(vals), [vals[0]] * len(vals), [0] * len(vals)
    
    middle = []
    upper = []
    lower = []
    bandwidth = []
    
    for i in range(len(vals)):
        if i < period - 1:
            middle.append(vals[i])
            upper.append(vals[i])
            lower.append(vals[i])
            bandwidth.append(0)
        else:
            window = vals[i - period + 1:i + 1]
            mean = sum(window) / period
            variance = sum((x - mean) ** 2 for x in window) / period
            std = variance ** 0.5
            
            middle.append(mean)
            upper.append(mean + std_dev * std)
            lower.append(mean - std_dev * std)
            bandwidth.append((std_dev * std * 2) / mean if mean > 0 else 0)
    
    return middle, upper, lower, bandwidth

def stochastic_rsi(vals, period=14, smooth_k=3, smooth_d=3):
    """
    Calculate Stochastic RSI
    Returns: (stoch_k, stoch_d) - values between 0 and 100
    """
    rsi_vals = rsi(vals, period)
    
    if len(rsi_vals) < period:
        return [50] * len(vals), [50] * len(vals)
    
    stoch_rsi = []
    for i in range(len(rsi_vals)):
        if i < period - 1:
            stoch_rsi.append(50)
        else:
            window = rsi_vals[i - period + 1:i + 1]
            min_rsi = min(window)
            max_rsi = max(window)
            
            if max_rsi - min_rsi > 0:
                stoch_rsi.append(100 * (rsi_vals[i] - min_rsi) / (max_rsi - min_rsi))
            else:
                stoch_rsi.append(50)
    
    # Smooth K line
    k_line = []
    for i in range(len(stoch_rsi)):
        if i < smooth_k - 1:
            k_line.append(stoch_rsi[i])
        else:
            k_line.append(sum(stoch_rsi[i - smooth_k + 1:i + 1]) / smooth_k)
    
    # D line (SMA of K)
    d_line = []
    for i in range(len(k_line)):
        if i < smooth_d - 1:
            d_line.append(k_line[i])
        else:
            d_line.append(sum(k_line[i - smooth_d + 1:i + 1]) / smooth_d)
    
    return k_line, d_line

def fibonacci_levels(high, low):
    """
    Calculate Fibonacci retracement levels
    Returns: dict with fib levels
    """
    diff = high - low
    return {
        '0.0': high,
        '0.236': high - 0.236 * diff,
        '0.382': high - 0.382 * diff,
        '0.500': high - 0.500 * diff,
        '0.618': high - 0.618 * diff,
        '0.786': high - 0.786 * diff,
        '1.0': low
    }

# ===================== IMPROVED FIBONACCI BREAKOUT / FAKE-BREAKOUT ANALYSIS =====================

def detect_pivot_swings(highs, lows, closes, left=3, right=3):
    """
    Detect confirmed pivot-based swing highs and lows.

    A pivot high is a bar whose high is strictly greater than the 'left' bars
    before it AND the 'right' bars after it.  A pivot low is the mirror image.
    This avoids blindly picking random recent max/min values.

    Args:
        highs, lows, closes: price arrays (list or array-like)
        left:  minimum bars to the left that must be lower/higher
        right: minimum bars to the right that must be lower/higher

    Returns:
        (swing_highs, swing_lows): two lists of (index, price) tuples
    """
    swing_highs, swing_lows = [], []
    n = len(highs)
    # We need at least left+right+1 bars and cannot confirm the last `right` bars yet
    for i in range(left, n - right):
        # Pivot high
        is_ph = all(highs[i] > highs[i - j] for j in range(1, left + 1)) and \
                all(highs[i] > highs[i + j] for j in range(1, right + 1))
        if is_ph:
            swing_highs.append((i, highs[i]))
        # Pivot low
        is_pl = all(lows[i] < lows[i - j] for j in range(1, left + 1)) and \
                all(lows[i] < lows[i + j] for j in range(1, right + 1))
        if is_pl:
            swing_lows.append((i, lows[i]))
    return swing_highs, swing_lows


def detect_impulse_leg(highs, lows, closes, min_move_pct=1.5, left=3, right=3):
    """
    Identify the most recent valid impulse leg before the current price.

    An impulse leg is a significant directional move between a confirmed pivot
    low and the next confirmed pivot high (bullish) OR between a confirmed pivot
    high and the next confirmed pivot low (bearish).

    Args:
        highs, lows, closes: price arrays
        min_move_pct: minimum % move to qualify as an impulse (default 1.5%)
        left, right: pivot detection parameters

    Returns:
        dict with keys:
            direction: "UP" or "DOWN"
            start_idx, start_price
            end_idx, end_price
            move_pct
        or None if no valid impulse found
    """
    swing_highs, swing_lows = detect_pivot_swings(highs, lows, closes, left, right)
    if not swing_highs or not swing_lows:
        return None

    best = None
    best_move = min_move_pct

    # Bullish impulse: pivot_low → pivot_high (low before high)
    for (li, lp) in swing_lows:
        for (hi, hp) in swing_highs:
            if hi <= li:
                continue
            move = (hp - lp) / lp * 100
            if move > best_move:
                best_move = move
                best = {"direction": "UP", "start_idx": li, "start_price": lp,
                        "end_idx": hi, "end_price": hp, "move_pct": round(move, 2)}

    # Bearish impulse: pivot_high → pivot_low (high before low)
    for (hi, hp) in swing_highs:
        for (li, lp) in swing_lows:
            if li <= hi:
                continue
            move = (hp - lp) / hp * 100
            if move > best_move:
                best_move = move
                best = {"direction": "DOWN", "start_idx": hi, "start_price": hp,
                        "end_idx": li, "end_price": lp, "move_pct": round(move, 2)}

    # If we found a bearish leg that's larger than the bullish one already stored,
    # best already holds the right value; otherwise keep bullish.
    return best


def check_candle_quality(opens, highs, lows, closes, idx=-1,
                          min_body_ratio=0.4, max_wick_body_ratio=2.0):
    """
    Evaluate the quality of a single candle for breakout confirmation.

    Rules:
    - body_ratio = |close - open| / (high - low)  must be >= min_body_ratio
    - wick_body_ratio = (total wick size) / body_size  must be <= max_wick_body_ratio
    - A doji or spinning-top style candle is rejected.

    Args:
        opens, highs, lows, closes: price arrays
        idx: candle index to check (default -1 = last)
        min_body_ratio: minimum body / total range
        max_wick_body_ratio: maximum (upper+lower wick) / body

    Returns:
        (passes: bool, body_ratio: float, wick_body_ratio: float)
    """
    try:
        o, h, l, c = float(opens[idx]), float(highs[idx]), float(lows[idx]), float(closes[idx])
        total_range = h - l
        if total_range <= 0:
            return False, 0.0, float('inf')
        body = abs(c - o)
        body_ratio = body / total_range
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        total_wick = upper_wick + lower_wick
        wick_body_ratio = total_wick / body if body > 0 else float('inf')
        passes = body_ratio >= min_body_ratio and wick_body_ratio <= max_wick_body_ratio
        return passes, round(body_ratio, 3), round(wick_body_ratio, 3)
    except Exception:
        return False, 0.0, float('inf')


def check_retest_confirmation(opens, highs, lows, closes, level, direction,
                               tolerance_pct=0.003, lookback=5):
    """
    Check whether price broke a level and then retested it before continuing.

    Logic:
    - direction="UP": price must have closed above `level`, then pulled back
      close to it (within tolerance), then closed above it again.
    - direction="DOWN": mirror image.

    Args:
        opens, highs, lows, closes: price arrays (most recent bar = closes[-1])
        level: the Fibonacci or structure level being tested
        direction: "UP" or "DOWN"
        tolerance_pct: how close to the level counts as a retest (0.3% default)
        lookback: how many bars back to look for the retest sequence

    Returns:
        (confirmed: bool, retest_idx: int or None)
    """
    if len(closes) < lookback + 3:
        return False, None

    window = closes[-(lookback + 3):]
    highs_w = highs[-(lookback + 3):]
    lows_w = lows[-(lookback + 3):]
    tol = level * tolerance_pct

    if direction == "UP":
        # Find first bar that closed above level
        broke_idx = None
        for i, c in enumerate(window):
            if c > level:
                broke_idx = i
                break
        if broke_idx is None or broke_idx >= len(window) - 2:
            return False, None
        # After break, look for a bar that came back near the level
        for j in range(broke_idx + 1, len(window) - 1):
            if lows_w[j] <= level + tol:
                # Then next bar should close above level
                if window[j + 1] > level:
                    return True, -(len(window) - j)
    else:  # DOWN
        broke_idx = None
        for i, c in enumerate(window):
            if c < level:
                broke_idx = i
                break
        if broke_idx is None or broke_idx >= len(window) - 2:
            return False, None
        for j in range(broke_idx + 1, len(window) - 1):
            if highs_w[j] >= level - tol:
                if window[j + 1] < level:
                    return True, -(len(window) - j)

    return False, None


def _classify_fib_signal(
    closes, opens, highs, lows,
    impulse, fib_lvls, market_state, trend_dir,
    has_vol_spike, vol_ratio,
    higher_tf_trend=None,
):
    """
    Internal classifier: given all context, return signal string + confidence.

    Returns:
        (signal, confidence, reason_parts)
    """
    signal = "NO_TRADE"
    confidence = 0
    reasons = []

    if impulse is None:
        return "INVALID", 0, ["No valid impulse leg found"]

    direction = impulse["direction"]
    current_close = closes[-1]

    # Identify the key Fibonacci levels for this impulse
    fib_382 = fib_lvls.get("0.382", 0)
    fib_500 = fib_lvls.get("0.500", 0)
    fib_618 = fib_lvls.get("0.618", 0)
    fib_786 = fib_lvls.get("0.786", 0)
    fib_top = fib_lvls.get("0.0", 0)    # impulse end (0% retracement)
    fib_bot = fib_lvls.get("1.0", 0)    # impulse start (100% retracement)

    # ── Candle quality ────────────────────────────────────────────────
    cq_ok, body_ratio, wick_body_ratio = check_candle_quality(opens, highs, lows, closes)
    if cq_ok:
        confidence += 15
        reasons.append(f"Strong candle (body={body_ratio:.0%})")
    else:
        reasons.append(f"Weak candle (body={body_ratio:.0%})")

    # ── Volume confirmation ───────────────────────────────────────────
    if has_vol_spike:
        confidence += 15
        reasons.append(f"Volume spike x{vol_ratio:.1f}")
    else:
        reasons.append("No volume spike")

    # ── Trend alignment ──────────────────────────────────────────────
    effective_trend = higher_tf_trend if higher_tf_trend else trend_dir
    if effective_trend == direction:
        confidence += 20
        reasons.append(f"Trend aligned ({effective_trend})")
    elif effective_trend and effective_trend != direction:
        confidence -= 10
        reasons.append(f"Counter-trend ({effective_trend} vs {direction})")
    else:
        reasons.append("Trend unclear")

    # ── Market state context ─────────────────────────────────────────
    if market_state == "STRONG_TREND":
        # In strong trend, continuation setups are better
        if effective_trend == direction:
            confidence += 15
            reasons.append("Strong trend supports continuation")
        else:
            confidence -= 15
            reasons.append("Strong trend against setup direction")
    elif market_state == "RANGE":
        # In range, fake-breakout setups are more important
        confidence += 5
        reasons.append("Range market: fake-breakout setups preferred")
    elif market_state == "PULLBACK":
        confidence += 10
        reasons.append("Pullback market: retracement setup possible")

    # ── Price vs. Fibonacci zone ─────────────────────────────────────
    in_golden_zone = fib_382 >= current_close >= fib_618 if direction == "UP" \
        else fib_382 <= current_close <= fib_618

    if direction == "UP":
        # Bullish: price should be retracing into Fibonacci zone after upward impulse
        if fib_618 <= current_close <= fib_382:
            confidence += 20
            reasons.append(f"Price in golden Fib zone (38.2–61.8%)")
        elif fib_786 <= current_close < fib_618:
            confidence += 8
            reasons.append("Price near 78.6% — deep retracement")
        elif current_close > fib_top:
            # Price broke above the impulse high — potential continuation or fake breakout
            if not cq_ok:
                signal = "BULLISH_FAKE_BREAKOUT"
                confidence += 5
                reasons.append("Break above high w/ weak candle → fake breakout risk")
            elif has_vol_spike:
                signal = "LONG_CONTINUATION"
                confidence += 20
                reasons.append("Clean break above high w/ volume → continuation")
            else:
                signal = "NO_TRADE"
                reasons.append("Break above high but no volume confirmation")
        elif current_close < fib_bot:
            # Price broke below impulse low — structure broken
            signal = "INVALID"
            reasons.append("Price below impulse low — structure invalid")
    else:
        # Bearish: price should be recovering into Fibonacci zone after downward impulse.
        # For a DOWN impulse, fibonacci_levels() returns:
        #   0.0  = swing_high (top of impulse, highest price)
        #   1.0  = swing_low  (bottom of impulse, lowest price)
        # so fib_382 > fib_618 in absolute terms.
        fib_zone_low  = min(fib_382, fib_618)
        fib_zone_high = max(fib_382, fib_618)
        in_bearish_golden_zone = fib_zone_low <= current_close <= fib_zone_high
        if in_bearish_golden_zone:
            confidence += 20
            reasons.append("Price in golden Fib zone (38.2–61.8%)")
        elif current_close < fib_top:
            # fib_top is the impulse low for DOWN direction (lowest point)
            if not cq_ok:
                signal = "BEARISH_FAKE_BREAKOUT"
                confidence += 5
                reasons.append("Break below low w/ weak candle → fake breakout risk")
            elif has_vol_spike:
                signal = "SHORT_CONTINUATION"
                confidence += 20
                reasons.append("Clean break below low w/ volume → continuation")
            else:
                signal = "NO_TRADE"
                reasons.append("Break below low but no volume confirmation")
        elif current_close > fib_bot:
            signal = "INVALID"
            reasons.append("Price above impulse high — structure invalid for SHORT")

    # ── Liquidity sweep check ─────────────────────────────────────────
    sweep_dir, sweep_level = detect_liquidity_sweep(highs, lows, closes)
    if sweep_dir == "UP" and direction == "UP":
        signal = "BULLISH_FAKE_BREAKOUT"
        confidence += 20
        reasons.append(f"Liquidity sweep below {sweep_level:.4f} → bullish reversal")
    elif sweep_dir == "DOWN" and direction == "DOWN":
        signal = "BEARISH_FAKE_BREAKOUT"
        confidence += 20
        reasons.append(f"Liquidity sweep above {sweep_level:.4f} → bearish reversal")

    # ── Assign default signal if still NO_TRADE and in zone ──────────
    if signal == "NO_TRADE" and in_golden_zone:
        if direction == "UP":
            signal = "LONG_CONTINUATION"
        else:
            signal = "SHORT_CONTINUATION"

    # Cap and floor confidence
    confidence = max(0, min(100, confidence))

    return signal, confidence, reasons


def analyze_fib_breakout_fakeout(klines, higher_tf_klines=None):
    """
    Main signal-only analysis for Fibonacci breakout / fake-breakout setups.

    Integrates:
    - Pivot-based swing detection (no random max/min)
    - Impulse leg identification
    - Fibonacci level calculation
    - Candle quality filter
    - Volume confirmation via detect_volume_spike()
    - Trend filter via check_ema_trend_alignment()
    - Market state via detect_market_state()
    - Liquidity sweep via detect_liquidity_sweep()
    - Optional retest confirmation
    - Optional higher-timeframe context

    Args:
        klines:          List of klines [[time, open, high, low, close, volume, ...], ...]
        higher_tf_klines: Optional list of higher-timeframe klines for HTF context

    Returns:
        dict with keys:
            signal          : "LONG_CONTINUATION" | "SHORT_CONTINUATION" |
                              "BULLISH_FAKE_BREAKOUT" | "BEARISH_FAKE_BREAKOUT" |
                              "INVALID" | "NO_TRADE"
            confidence      : int 0-100
            reason          : human-readable explanation string
            entry_zone      : [low, high] or None
            invalidation    : price level or None
            tp_zone         : [tp1, tp2] or None
            fib_levels      : dict of Fibonacci levels
            market_state    : str
            trend_alignment : "UP" | "DOWN" | None
    """
    result = {
        "signal": "NO_TRADE",
        "confidence": 0,
        "reason": "Insufficient data",
        "entry_zone": None,
        "invalidation": None,
        "tp_zone": None,
        "fib_levels": {},
        "market_state": "UNKNOWN",
        "trend_alignment": None,
    }

    if not klines or len(klines) < 50:
        return result

    try:
        opens  = [float(k[1]) for k in klines]
        highs  = [float(k[2]) for k in klines]
        lows   = [float(k[3]) for k in klines]
        closes = [float(k[4]) for k in klines]
    except Exception as e:
        result["reason"] = f"Kline parse error: {e}"
        return result

    # ── Market state ──────────────────────────────────────────────────
    market_state = detect_market_state(closes, highs, lows)
    result["market_state"] = market_state

    # ── Trend alignment (lower TF) ────────────────────────────────────
    trend_dir = check_ema_trend_alignment(closes)
    result["trend_alignment"] = trend_dir

    # ── Higher-timeframe trend ────────────────────────────────────────
    higher_tf_trend = None
    if higher_tf_klines and len(higher_tf_klines) >= 50:
        try:
            htf_closes = [float(k[4]) for k in higher_tf_klines]
            higher_tf_trend = check_ema_trend_alignment(htf_closes)
        except Exception:
            pass

    # ── Volume spike ──────────────────────────────────────────────────
    has_vol_spike, vol_ratio = detect_volume_spike(klines)

    # ── Impulse leg detection ─────────────────────────────────────────
    impulse = detect_impulse_leg(highs, lows, closes)
    if impulse is None:
        result["reason"] = "No valid impulse leg detected"
        result["signal"] = "NO_TRADE"
        return result

    direction = impulse["direction"]
    swing_high = impulse["end_price"] if direction == "UP" else impulse["start_price"]
    swing_low  = impulse["start_price"] if direction == "UP" else impulse["end_price"]

    # ── Fibonacci levels ──────────────────────────────────────────────
    fib_lvls = fibonacci_levels(swing_high, swing_low)
    result["fib_levels"] = {k: round(v, 6) for k, v in fib_lvls.items()}

    # ── Retest confirmation (optional quality boost) ──────────────────
    key_level = fib_lvls.get("0.618") if direction == "UP" else fib_lvls.get("0.382")
    retest_confirmed, _ = check_retest_confirmation(
        opens, highs, lows, closes, key_level, direction
    )

    # ── Classify signal ───────────────────────────────────────────────
    signal, confidence, reason_parts = _classify_fib_signal(
        closes, opens, highs, lows,
        impulse, fib_lvls, market_state, trend_dir,
        has_vol_spike, vol_ratio,
        higher_tf_trend=higher_tf_trend,
    )

    if retest_confirmed:
        confidence = min(100, confidence + 15)
        reason_parts.append("Retest of key level confirmed")

    # ── Build entry / invalidation / TP zones ─────────────────────────
    current_close = closes[-1]
    atr_vals = atr_like(highs, lows, closes)
    atr_val  = atr_vals[-1] if atr_vals else 0

    if signal in ("LONG_CONTINUATION", "BULLISH_FAKE_BREAKOUT"):
        entry_zone   = [round(fib_lvls.get("0.618", current_close), 6),
                        round(fib_lvls.get("0.500", current_close), 6)]
        invalidation = round(swing_low - atr_val * 0.5, 6)
        tp1          = round(swing_high, 6)
        tp2          = round(swing_high + (swing_high - swing_low) * 0.382, 6)
        tp_zone      = [tp1, tp2]
    elif signal in ("SHORT_CONTINUATION", "BEARISH_FAKE_BREAKOUT"):
        entry_zone   = [round(fib_lvls.get("0.500", current_close), 6),
                        round(fib_lvls.get("0.382", current_close), 6)]
        invalidation = round(swing_high + atr_val * 0.5, 6)
        tp1          = round(swing_low, 6)
        tp2          = round(swing_low - (swing_high - swing_low) * 0.382, 6)
        tp_zone      = [tp1, tp2]
    else:
        entry_zone   = None
        invalidation = None
        tp_zone      = None

    result.update({
        "signal":         signal,
        "confidence":     confidence,
        "reason":         " | ".join(reason_parts),
        "entry_zone":     entry_zone,
        "invalidation":   invalidation,
        "tp_zone":        tp_zone,
        "trend_alignment": trend_dir,
        "htf_trend":      higher_tf_trend,
        "impulse":        {
            "direction":    direction,
            "swing_high":   round(swing_high, 6),
            "swing_low":    round(swing_low, 6),
            "move_pct":     impulse["move_pct"],
        },
        "volume_ratio":   round(vol_ratio, 2),
        "retest_confirmed": retest_confirmed,
    })
    return result

# ===================== VWAP & VOLUME HELPERS =====================

def calculate_vwap(klines):
    """
    Calculate VWAP (Volume Weighted Average Price)
    
    Args:
        klines: List of klines [[time, open, high, low, close, volume, ...], ...]
    
    Returns:
        float: VWAP value or None if insufficient data
    """
    if len(klines) < 2:
        return None
    
    try:
        total_volume = 0.0
        total_pv = 0.0  # price * volume
        
        for k in klines:
            high = float(k[2])
            low = float(k[3])
            close = float(k[4])
            volume = float(k[5])
            
            # Typical price: (high + low + close) / 3
            typical_price = (high + low + close) / 3.0
            pv = typical_price * volume
            
            total_pv += pv
            total_volume += volume
        
        if total_volume > 0:
            return total_pv / total_volume
        return None
    except:
        return None

def detect_volume_spike(klines, spike_threshold=1.5):
    """
    Detect if current volume is significantly higher than average (volume spike)
    
    Args:
        klines: List of klines
        spike_threshold: Multiplier to consider a spike (default 1.5x)
    
    Returns:
        (has_spike, volume_ratio): bool and float ratio
    """
    if len(klines) < 10:
        return False, 1.0
    
    try:
        volumes = [float(k[5]) for k in klines]
        
        # Current volume
        current_vol = volumes[-1]
        
        # Average volume of previous bars (exclude current)
        avg_vol = sum(volumes[-10:-1]) / 9.0
        
        if avg_vol > 0:
            vol_ratio = current_vol / avg_vol
            has_spike = vol_ratio >= spike_threshold
            return has_spike, vol_ratio
        
        return False, 1.0
    except:
        return False, 1.0

def check_ema_trend_alignment(closes, period1=50, period2=200):
    """
    Check if EMA50 and EMA200 are aligned in same direction (trend filter)
    
    Args:
        closes: List of close prices
        period1: First EMA period (default 50)
        period2: Second EMA period (default 200)
    
    Returns:
        ("UP", "DOWN", or None): Aligned trend direction or None if not aligned
    """
    if len(closes) < period2 + 5:
        return None
    
    try:
        ema_short = ema(closes, period1)
        ema_long = ema(closes, period2)
        
        # Both EMAs sloping up = uptrend
        if ema_short[-1] > ema_long[-1] and ema_short[-1] > ema_short[-3]:
            return "UP"
        
        # Both EMAs sloping down = downtrend
        if ema_short[-1] < ema_long[-1] and ema_short[-1] < ema_short[-3]:
            return "DOWN"
        
        # Not aligned or unclear
        return None
    except:
        return None

# ===================== MARKET STATE ANALYZER =====================

def detect_market_state(closes, highs, lows):
    ema20 = ema(closes,20)
    ema50 = ema(closes,50)
    atrv = atr_like(highs,lows,closes)[-1]
    if len(ema20)<5 or len(ema50)<5: return "UNKNOWN"
    diff_ratio = abs(ema20[-1]-ema50[-1]) / (atrv or 1e-9)
    # Strong trend: EMA'lar açık ve yön net
    if diff_ratio > 1.5:
        return "STRONG_TREND"
    # Pullback: trend sonrası EMA yakınlaşması
    elif 0.6 < diff_ratio <= 1.5 and ((closes[-1] < ema20[-1] and closes[-2] > ema20[-2]) or (closes[-1] > ema20[-1] and closes[-2] < ema20[-2])):
        return "PULLBACK"
    # Breakout: ATR spike
    elif atrv > np.mean(atr_like(highs,lows,closes)[-20:]) * 1.5:
        return "BREAKOUT"
    # Range: düşük ATR ve EMA sıkışması
    elif diff_ratio < 0.5:
        return "RANGE"
    else:
        return "NORMAL"



# ===================== C.E.S.T. HELPERS =====================

def detect_double_bottom(highs, lows, closes, ma50_values, lookback=10, tolerance=0.015):
    """
    Detect Double Bottom formation with MA touch requirement
    
    Args:
        highs, lows, closes: price arrays
        ma50_values: 50 MA values
        lookback: how many bars to look back for pattern
        tolerance: price tolerance for considering two bottoms similar (1.5%)
    
    Returns:
        (found, bottom1_idx, bottom2_idx, touches_ma)
    """
    if len(lows) < lookback + 2:
        return False, None, None, False
    
    # Find local minima in recent bars (potential bottoms)
    bottoms = []
    for i in range(len(lows) - lookback, len(lows) - 1):
        # Check if this is a local low
        is_local_low = True
        for j in range(max(0, i-2), min(len(lows), i+3)):
            if j != i and lows[j] < lows[i]:
                is_local_low = False
                break
        if is_local_low:
            bottoms.append(i)
    
    # Need at least 2 bottoms
    if len(bottoms) < 2:
        return False, None, None, False
    
    # Check the last two bottoms
    bottom2_idx = bottoms[-1]
    bottom1_idx = bottoms[-2]
    
    bottom1_price = lows[bottom1_idx]
    bottom2_price = lows[bottom2_idx]
    
    # Check if bottoms are similar in price (within tolerance)
    price_diff = abs(bottom1_price - bottom2_price) / max(abs(bottom1_price), abs(bottom2_price), 1e-12)
    if price_diff > tolerance:
        return False, None, None, False
    
    # Check if at least one bottom touches MA50
    # Touch means: low/high/close/open is within small distance of MA
    touch_tolerance = 0.005  # 0.5% distance to consider a "touch"
    
    touches_ma = False
    for idx in [bottom1_idx, bottom2_idx]:
        ma50 = ma50_values[idx]
        # Check if any part of the candle touched MA50
        if (abs(lows[idx] - ma50) / max(abs(ma50), 1e-12) < touch_tolerance or
            abs(highs[idx] - ma50) / max(abs(ma50), 1e-12) < touch_tolerance or
            abs(closes[idx] - ma50) / max(abs(ma50), 1e-12) < touch_tolerance):
            touches_ma = True
            break
    
    return True, bottom1_idx, bottom2_idx, touches_ma

def detect_double_top(highs, lows, closes, ma50_values, lookback=10, tolerance=0.015):
    """
    Detect Double Top formation with MA touch requirement
    
    Args:
        highs, lows, closes: price arrays
        ma50_values: 50 MA values
        lookback: how many bars to look back for pattern
        tolerance: price tolerance for considering two tops similar (1.5%)
    
    Returns:
        (found, top1_idx, top2_idx, touches_ma)
    """
    if len(highs) < lookback + 2:
        return False, None, None, False
    
    # Find local maxima in recent bars (potential tops)
    tops = []
    for i in range(len(highs) - lookback, len(highs) - 1):
        # Check if this is a local high
        is_local_high = True
        for j in range(max(0, i-2), min(len(highs), i+3)):
            if j != i and highs[j] > highs[i]:
                is_local_high = False
                break
        if is_local_high:
            tops.append(i)
    
    # Need at least 2 tops
    if len(tops) < 2:
        return False, None, None, False
    
    # Check the last two tops
    top2_idx = tops[-1]
    top1_idx = tops[-2]
    
    top1_price = highs[top1_idx]
    top2_price = highs[top2_idx]
    
    # Check if tops are similar in price (within tolerance)
    price_diff = abs(top1_price - top2_price) / max(abs(top1_price), abs(top2_price), 1e-12)
    if price_diff > tolerance:
        return False, None, None, False
    
    # Check if at least one top touches MA50
    touch_tolerance = 0.005  # 0.5% distance to consider a "touch"
    
    touches_ma = False
    for idx in [top1_idx, top2_idx]:
        ma50 = ma50_values[idx]
        # Check if any part of the candle touched MA50
        if (abs(lows[idx] - ma50) / max(abs(ma50), 1e-12) < touch_tolerance or
            abs(highs[idx] - ma50) / max(abs(ma50), 1e-12) < touch_tolerance or
            abs(closes[idx] - ma50) / max(abs(ma50), 1e-12) < touch_tolerance):
            touches_ma = True
            break
    
    return True, top1_idx, top2_idx, touches_ma

# ===================== NEW STRATEGIES HELPERS =====================

def get_session_range(klines, start_hour_utc, end_hour_utc):
    """
    Get high and low of a specific session range from klines.
    
    Args:
        klines: List of kline data [[time, open, high, low, close, ...], ...]
        start_hour_utc: Session start hour in UTC
        end_hour_utc: Session end hour in UTC
    
    Returns:
        (range_high, range_low) or (None, None) if not enough data
    """
    if len(klines) < 2:
        return None, None
    
    # Get recent candles within the time window
    session_candles = []
    for k in klines[-30:]:  # Check last 30 candles (30 hours)
        candle_time = datetime.fromtimestamp(float(k[0]) / 1000, tz=timezone.utc)
        candle_hour = candle_time.hour
        
        # Check if candle is in session
        if start_hour_utc <= end_hour_utc:
            in_session = start_hour_utc <= candle_hour < end_hour_utc
        else:
            in_session = candle_hour >= start_hour_utc or candle_hour < end_hour_utc
        
        if in_session:
            session_candles.append(k)
    
    if len(session_candles) < 1:
        return None, None
    
    # Get high and low of session
    highs = [float(k[2]) for k in session_candles]
    lows = [float(k[3]) for k in session_candles]
    
    return max(highs), min(lows)

def detect_liquidity_sweep(highs, lows, closes, lookback=10):
    """
    Detect liquidity sweep pattern:
    - Price briefly breaks above previous high or below previous low
    - Then reverses direction (fake breakout)
    
    Returns:
        ("UP", sweep_level) for bullish sweep (broke below then reversed up)
        ("DOWN", sweep_level) for bearish sweep (broke above then reversed down)
        (None, None) if no sweep detected
    """
    if len(closes) < lookback + 2:
        return None, None
    
    # Get recent swing high and low
    recent_high = max(highs[-(lookback+1):-1])
    recent_low = min(lows[-(lookback+1):-1])
    
    current_high = highs[-1]
    current_low = lows[-1]
    current_close = closes[-1]
    prev_close = closes[-2]
    
    # Bullish sweep: broke below recent low but closed back above
    if current_low < recent_low and current_close > recent_low:
        return "UP", recent_low
    
    # Bearish sweep: broke above recent high but closed back below
    if current_high > recent_high and current_close < recent_high:
        return "DOWN", recent_high
    
    return None, None

def detect_breaker_block(highs, lows, closes, direction, lookback=20):
    """
    Detect breaker block: a previous support that became resistance (or vice versa).
    
    Args:
        direction: "UP" or "DOWN" - the intended trade direction
        lookback: how many bars to look back
    
    Returns:
        (found, breaker_level) - True and price level if breaker block found
    """
    if len(closes) < lookback + 5:
        return False, None
    
    # For UP direction: look for old resistance that was broken and is now support
    if direction == "UP":
        # Find a previous high that was broken
        for i in range(len(highs) - lookback, len(highs) - 3):
            level = highs[i]
            
            # Check if this level was broken upward
            broken = False
            for j in range(i + 1, len(closes)):
                if closes[j] > level:
                    broken = True
                    break
            
            if broken:
                # Check if price is now near this level (within 1%)
                current_price = closes[-1]
                distance = abs(current_price - level) / max(level, 1e-12)
                if distance < 0.01 and current_price >= level * 0.995:
                    return True, level
    
    # For DOWN direction: look for old support that was broken and is now resistance
    else:
        # Find a previous low that was broken
        for i in range(len(lows) - lookback, len(lows) - 3):
            level = lows[i]
            
            # Check if this level was broken downward
            broken = False
            for j in range(i + 1, len(closes)):
                if closes[j] < level:
                    broken = True
                    break
            
            if broken:
                # Check if price is now near this level (within 1%)
                current_price = closes[-1]
                distance = abs(current_price - level) / max(level, 1e-12)
                if distance < 0.01 and current_price <= level * 1.005:
                    return True, level
    
    return False, None

def detect_ict_power_of_3(highs, lows, closes, opens):
    """
    Detect ICT Power of 3 pattern:
    1. Accumulation - price consolidates in narrow range
    2. Manipulation - fake breakout (liquidity grab)
    3. Distribution - real move in opposite direction
    
    Returns:
        ("UP", manipulation_level) for bullish setup
        ("DOWN", manipulation_level) for bearish setup
        (None, None) if no pattern
    """
    if len(closes) < 15:
        return None, None
    
    # Phase 1: Check for accumulation (narrow range in bars -10 to -5)
    accumulation_highs = highs[-10:-5]
    accumulation_lows = lows[-10:-5]
    accumulation_range = max(accumulation_highs) - min(accumulation_lows)
    avg_price = sum(closes[-10:-5]) / 5
    
    # Range should be tight (< 1% of price)
    if accumulation_range / max(avg_price, 1e-12) > 0.01:
        return None, None
    
    # Phase 2: Check for manipulation (spike in bars -5 to -2)
    manipulation_high = max(highs[-5:-1])
    manipulation_low = min(lows[-5:-1])
    
    # Phase 3: Check for distribution (current bar shows reversal)
    current_close = closes[-1]
    prev_close = closes[-2]
    
    # Bullish P3: fake breakdown followed by rally
    if manipulation_low < min(accumulation_lows):
        # Check if current price is back above accumulation range
        if current_close > max(accumulation_highs):
            return "UP", manipulation_low
    
    # Bearish P3: fake breakout followed by drop
    if manipulation_high > max(accumulation_highs):
        # Check if current price is back below accumulation range
        if current_close < min(accumulation_lows):
            return "DOWN", manipulation_high
    
    return None, None


# ===================== RE-ENTRY STRATEGY HELPERS =====================

def detect_4h_trend(closes_4h):
    """
    Detect 4H trend direction for re-entry strategy.
    
    Returns:
        "UP" for bullish, "DOWN" for bearish, None for unclear trend
    """
    if len(closes_4h) < 20:
        return None
    
    # Use EMA20 and price action
    ema20_4h = ema(closes_4h, 20)
    
    # Check if price is consistently above/below EMA20
    recent_closes = closes_4h[-5:]
    recent_ema = ema20_4h[-5:]
    
    above_count = sum(1 for i in range(len(recent_closes)) if recent_closes[i] > recent_ema[i])
    below_count = sum(1 for i in range(len(recent_closes)) if recent_closes[i] < recent_ema[i])
    
    # Clear uptrend: most recent closes above EMA20
    if above_count >= 4:
        return "UP"
    # Clear downtrend: most recent closes below EMA20
    elif below_count >= 4:
        return "DOWN"
    else:
        return None

def detect_5m_reentry(klines_5m, zone_high, zone_low, trend_direction):
    """
    Detect re-entry pattern on 5m timeframe.
    
    Args:
        klines_5m: 5-minute klines
        zone_high: 4H zone high (from last completed 4H candle)
        zone_low: 4H zone low (from last completed 4H candle)
        trend_direction: "UP" or "DOWN" from 4H analysis
    
    Returns:
        ("UP", entry_price, sl_price) or ("DOWN", entry_price, sl_price) or (None, None, None)
    """
    if len(klines_5m) < 10:
        return None, None, None
    
    closes = [float(k[4]) for k in klines_5m]
    highs = [float(k[2]) for k in klines_5m]
    lows = [float(k[3]) for k in klines_5m]
    opens = [float(k[1]) for k in klines_5m]
    
    # Check last 5 candles for the pattern
    for i in range(len(closes) - 5, len(closes) - 1):
        if i < 0:
            continue
        
        # Pattern: Break out of zone, then re-enter
        prev_close = closes[i - 1] if i > 0 else closes[i]
        curr_close = closes[i]
        curr_high = highs[i]
        curr_low = lows[i]
        curr_open = opens[i]
        
        # Check for body size (strong candle requirement)
        body_size = abs(curr_close - curr_open)
        candle_range = curr_high - curr_low
        
        # Body should be at least 60% of the range for "strong" candle
        if candle_range > 0 and body_size / candle_range < 0.6:
            continue
        
        # LONG setup (4H bullish, looking at lower zone)
        if trend_direction == "UP":
            # Check if we broke below zone_low with strong body close
            broke_below = curr_close < zone_low and curr_open > zone_low
            
            if broke_below:
                # Now check if next candle re-enters zone
                for j in range(i + 1, min(i + 4, len(closes))):
                    reenter_close = closes[j]
                    reenter_open = opens[j]
                    reenter_body = abs(reenter_close - reenter_open)
                    reenter_range = highs[j] - lows[j]
                    
                    # Strong bullish candle closing back inside zone
                    if (reenter_close > zone_low and reenter_close < zone_high and
                        reenter_close > reenter_open and
                        reenter_range > 0 and reenter_body / reenter_range >= 0.6):
                        
                        # Stop loss below the swing low
                        sl = lows[i] - (zone_high - zone_low) * 0.1  # 10% buffer
                        return "UP", reenter_close, sl
        
        # SHORT setup (4H bearish, looking at upper zone)
        elif trend_direction == "DOWN":
            # Check if we broke above zone_high with strong body close
            broke_above = curr_close > zone_high and curr_open < zone_high
            
            if broke_above:
                # Now check if next candle re-enters zone
                for j in range(i + 1, min(i + 4, len(closes))):
                    reenter_close = closes[j]
                    reenter_open = opens[j]
                    reenter_body = abs(reenter_close - reenter_open)
                    reenter_range = highs[j] - lows[j]
                    
                    # Strong bearish candle closing back inside zone
                    if (reenter_close < zone_high and reenter_close > zone_low and
                        reenter_close < reenter_open and
                        reenter_range > 0 and reenter_body / reenter_range >= 0.6):
                        
                        # Stop loss above the swing high
                        sl = highs[i] + (zone_high - zone_low) * 0.1  # 10% buffer
                        return "DOWN", reenter_close, sl
    
    return None, None, None


# ===================== MSS (Market Structure Shift) HELPERS =====================

def detect_mss(highs, lows, closes, lookback=20):
    """
    Detect Market Structure Shift (MSS) - a clear break of market structure.
    
    MSS is when price breaks the most recent swing high (for bullish) or swing low (for bearish)
    indicating a potential trend change or continuation.
    
    Returns:
        ("UP", break_level) for bullish MSS
        ("DOWN", break_level) for bearish MSS
        (None, None) if no MSS
    """
    if len(closes) < lookback + 5:
        return None, None
    
    # Find recent swing highs and lows
    swing_highs = []
    swing_lows = []
    
    for i in range(len(highs) - lookback, len(highs) - 2):
        # Swing high: higher than surrounding bars
        if i > 1 and i < len(highs) - 2:
            if highs[i] > highs[i-1] and highs[i] > highs[i-2] and highs[i] > highs[i+1]:
                swing_highs.append((i, highs[i]))
            
            # Swing low: lower than surrounding bars
            if lows[i] < lows[i-1] and lows[i] < lows[i-2] and lows[i] < lows[i+1]:
                swing_lows.append((i, lows[i]))
    
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return None, None
    
    # Get most recent swing levels
    last_swing_high = swing_highs[-1][1]
    last_swing_low = swing_lows[-1][1]
    
    current_close = closes[-1]
    prev_close = closes[-2]
    
    # Bullish MSS: price breaks above the last swing high
    if prev_close <= last_swing_high and current_close > last_swing_high:
        return "UP", last_swing_high
    
    # Bearish MSS: price breaks below the last swing low
    if prev_close >= last_swing_low and current_close < last_swing_low:
        return "DOWN", last_swing_low
    
    return None, None

def detect_order_block(highs, lows, closes, opens, direction, lookback=20):
    """
    Detect Order Block (OB) - institutional supply/demand zone.
    
    An order block is the last opposing candle before a strong move.
    For bullish OB: last bearish candle before bullish move
    For bearish OB: last bullish candle before bearish move
    
    Returns:
        (found, ob_high, ob_low) - True and OB levels if found
    """
    if len(closes) < lookback + 5:
        return False, None, None
    
    # Look for strong moves (multiple consecutive candles in same direction)
    for i in range(len(closes) - lookback, len(closes) - 5):
        if direction == "UP":
            # Find a sequence of bullish candles
            bullish_count = 0
            for j in range(i, min(i + 5, len(closes))):
                if closes[j] > opens[j]:
                    bullish_count += 1
            
            # If we have 3+ bullish candles, look for last bearish candle before them
            if bullish_count >= 3:
                for k in range(i - 1, max(0, i - 5), -1):
                    if closes[k] < opens[k]:  # Bearish candle
                        # This is the order block
                        ob_high = highs[k]
                        ob_low = lows[k]
                        
                        # Check if current price is near this OB (retest)
                        current_price = closes[-1]
                        if ob_low <= current_price <= ob_high * 1.02:  # Within 2% above OB
                            return True, ob_high, ob_low
        
        elif direction == "DOWN":
            # Find a sequence of bearish candles
            bearish_count = 0
            for j in range(i, min(i + 5, len(closes))):
                if closes[j] < opens[j]:
                    bearish_count += 1
            
            # If we have 3+ bearish candles, look for last bullish candle before them
            if bearish_count >= 3:
                for k in range(i - 1, max(0, i - 5), -1):
                    if closes[k] > opens[k]:  # Bullish candle
                        # This is the order block
                        ob_high = highs[k]
                        ob_low = lows[k]
                        
                        # Check if current price is near this OB (retest)
                        current_price = closes[-1]
                        if ob_high >= current_price >= ob_low * 0.98:  # Within 2% below OB
                            return True, ob_high, ob_low
    
    return False, None, None



def scan_symbol(sym, bar_i):
    """
    Fibonacci Retracement strategy scanner — LONG only.

    Runs analyze_fib_breakout_fakeout() on the symbol's 15m klines and returns
    a LONG signal when a LONG_CONTINUATION or BULLISH_FAKE_BREAKOUT is detected.
    Only runs for symbols in the TOP_VOLUME_SYMBOLS list (top 25 by volume).
    """
    sigs = []
    try:
        # Only scan top-volume futures symbols to limit API calls
        if not TOP_VOLUME_SYMBOLS or sym not in TOP_VOLUME_SYMBOLS:
            return sigs

        # Respect enable/disable flag
        if not PARAM.get("ENABLE_FIB", True):
            return sigs

        # Skip if LONG limit already reached
        if STATE.get("fib_long_blocked", False):
            return sigs

        # Fetch 15m klines
        klines = futures_get_klines(sym, "15m", 100)
        if not klines or len(klines) < 50:
            return sigs

        # Run Fibonacci analysis
        result = analyze_fib_breakout_fakeout(klines)
        signal = result.get("signal", "NO_TRADE")

        # Only LONG signals
        if signal not in ("LONG_CONTINUATION", "BULLISH_FAKE_BREAKOUT"):
            return sigs

        confidence = float(result.get("confidence", 0))
        entry_zone = result.get("entry_zone")
        tp_zone = result.get("tp_zone")
        invalidation = result.get("invalidation")

        if not entry_zone or len(entry_zone) < 2:
            return sigs

        entry = (float(entry_zone[0]) + float(entry_zone[1])) / 2
        tp = float(tp_zone[0]) if tp_zone and len(tp_zone) > 0 else 0.0
        sl = float(invalidation) if invalidation else 0.0

        sig = {
            "symbol":       sym,
            "dir":          "UP",
            "power":        confidence,
            "kind":         "FIBONACCI_RETRACEMENT",
            "tag":          "📐 FIB LONG",
            "entry":        entry,
            "tp":           tp,
            "sl":           sl,
            "market_state": result.get("market_state", ""),
            "born_bar":     bar_i,
        }
        sigs.append(sig)
        log(f"[FIB SIGNAL] {sym} LONG confidence={confidence:.0f} signal={signal}")
    except Exception as e:
        log(f"[FIB SCAN ERR] {sym}: {e}")
    return sigs

def run_parallel(symbols,bar_i):
    # FIB scanner disabled: keep the hook inert while preserving the rest of the loop.
    return []
    out=[]
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs=[ex.submit(scan_symbol,s,bar_i) for s in symbols]
        for f in as_completed(futs):
            try: 
                sigs=f.result()
            except Exception as e:
                # Log exception instead of silently ignoring - this was hiding strategy errors
                log(f"[STRATEGY SCAN ERR] {e}")
                log(f"[STRATEGY SCAN TRACE] {traceback.format_exc()}")
                sigs=[]
            if sigs: out.extend(sigs)
    return out

# ===================== RL ENRICH / SIM ENGINE =====================

AI_SIGNALS    = safe_load(AI_SIGNALS_FILE,[])
AI_ANALYSIS   = safe_load(AI_ANALYSIS_FILE,[])
AI_RL         = safe_load(AI_RL_FILE,[])
REAL_CLOSED   = safe_load(REAL_CLOSED_FILE,[])
BALANCE_HISTORY = safe_load(BALANCE_HISTORY_FILE,[])
HOURLY_STATS  = safe_load(HOURLY_STATS_FILE,{})

def enrich_with_ai_context(pos):
    best=None
    for s in reversed(AI_SIGNALS):
        if s.get("symbol")!=pos.get("symbol"): continue
        e_sig=s.get("entry"); e_pos=pos.get("entry")
        if not e_sig or not e_pos: continue
        if abs(e_sig-e_pos)/max(e_sig,1e-12) < 0.002:
            best=s; break
    if best:
        for k in ("rsi","atr","chg24h","born_bar","tier","power","early","kind","tag","market_state"):
            if k in best: pos[k]=best.get(k)
    return pos



def _unlock_trend_for(sym, delay_unlock=False):
    if delay_unlock:
        TREND_LOCK_TIME[sym]=now_ts_s()
        log(f"[TRENDLOCK DELAY CLEAR] {sym} (6h cooldown started)")
        return
    TREND_LOCK.pop(sym,None); TREND_LOCK_TIME.pop(sym,None)
    log(f"[TRENDLOCK CLEAR] {sym}")



def check_and_log_real_closed_trades():
    """
    Check for closed real positions and log them with strategy information.
    This runs periodically to track which strategies resulted in closed trades.
    Throttled to run max once per minute to avoid excessive API calls.
    """
    global REAL_CLOSED, REAL_POSITIONS_TRACKER, LAST_REAL_CLOSE_CHECK
    
    # Throttle: only check once every 2 minutes
    now = now_ts_s()
    if now - LAST_REAL_CLOSE_CHECK < 120:
        return
    LAST_REAL_CLOSE_CHECK = now
    
    try:
        # Get current positions from Binance
        acc = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
        current_positions = {}
        
        for p in acc:
            amt = float(p["positionAmt"])
            if amt != 0:  # Position is still open
                sym = p["symbol"]
                current_positions[sym] = {
                    "symbol": sym,
                    "amount": amt,
                    "entry_price": float(p["entryPrice"]),
                    "unrealized_pnl": float(p["unRealizedProfit"])
                }
        
        # Check if any tracked positions have closed
        closed_symbols = []
        for sym, pos_info in REAL_POSITIONS_TRACKER.items():
            if sym not in current_positions:
                # Position has closed
                closed_symbols.append(sym)
                
                # Try to get the last trade to find exit price
                exit_price = None
                pnl = None
                try:
                    trades = _signed_request("GET", "/fapi/v3/userTrades", {
                        "symbol": sym,
                        "limit": 10,
                        "timestamp": now_ts_ms()
                    })
                    # Find the closing trade (most recent opposite direction trade)
                    for trade in reversed(trades):
                        if trade["symbol"] == sym:
                            exit_price = float(trade["price"])
                            break
                except:
                    pass
                
                # Calculate PnL percentage if we have exit price
                entry_price = safe_float(pos_info.get("entry_price", 0))
                direction = pos_info.get("direction")
                if exit_price and entry_price > 0:
                    # Use safe_float to prevent ALL type errors (exit_price already needs conversion)
                    exit_price = safe_float(exit_price)
                    if direction == "UP":
                        pnl_pct = ((exit_price / entry_price) - 1) * 100
                    else:  # SHORT
                        pnl_pct = ((entry_price - exit_price) / entry_price) * 100
                else:
                    pnl_pct = None
                
                # Log the closed trade with strategy information
                closed_trade = {
                    "symbol": sym,
                    "direction": direction,
                    "strategy": pos_info.get("kind", "UNKNOWN"),
                    "tag": pos_info.get("tag", ""),
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl_pct": pnl_pct,
                    "power": pos_info.get("power"),
                    "open_time": pos_info.get("open_time"),
                    "close_time": now_local_iso(),
                    "tp_target": pos_info.get("tp_target"),
                    "market_state": pos_info.get("market_state", ""),
                    "conditions": pos_info.get("conditions", {}),  # 📊 Include strategy condition parameters
                    "max_profit": pos_info.get("max_profit", 0.0),  # Include maximum profit reached
                    "max_loss": pos_info.get("max_loss", 0.0)  # Include maximum loss (minimum unrealized PnL)
                }
                
                REAL_CLOSED.append(closed_trade)
                safe_save(REAL_CLOSED_FILE, REAL_CLOSED)
                
                # Update hourly performance statistics
                update_hourly_stats_from_closed_trade(closed_trade)
                
                pnl_str = f"{pnl_pct:.2f}" if pnl_pct is not None else "N/A"
                exit_str = f"{exit_price}" if exit_price is not None else "N/A"
                max_profit_str = f"{pos_info.get('max_profit', 0.0):.2f}"
                max_loss_str = f"{pos_info.get('max_loss', 0.0):.2f}"
                log(f"[REAL CLOSED] {sym} {direction} Strategy:{pos_info.get('kind', 'UNKNOWN')} "
                    f"PnL:{pnl_str}% Exit:{exit_str} MaxProfit:${max_profit_str} MaxLoss:${max_loss_str}")
        
        # Remove closed positions from tracker
        for sym in closed_symbols:
            REAL_POSITIONS_TRACKER.pop(sym, None)
        
        # Save tracker after removing closed positions
        if closed_symbols:
            save_positions_tracker()
            
    except Exception as e:
        log(f"[CHECK REAL CLOSED ERR] {e}")

def update_max_profit_tracking():
    """
    Update max profit and max loss tracking for all open positions.
    Tracks the maximum profit and maximum loss (minimum unrealized PnL) reached by each unclosed trade.
    Returns the average of all max profits.
    Throttled to run max once per 30 seconds to avoid rate limiting.
    """
    global REAL_POSITIONS_TRACKER, LAST_MAX_PROFIT_UPDATE
    
    # Throttle: only check every 120 seconds
    now = now_ts_s()
    if now - LAST_MAX_PROFIT_UPDATE < 120:
        # Return last known average from STATE if available
        return STATE.get("avg_max_profit", 0.0)
    
    LAST_MAX_PROFIT_UPDATE = now
    
    try:
        # Get current positions from Binance
        acc = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
        if not acc:
            # Return cached value on API error
            return STATE.get("avg_max_profit", 0.0)
        
        total_max_profit = 0.0
        total_max_loss = 0.0
        position_count = 0
        
        for p in acc:
            amt = float(p["positionAmt"])
            if amt == 0:
                continue
            
            sym = p["symbol"]
            if sym not in REAL_POSITIONS_TRACKER:
                continue
            
            # Get position info
            pos_info = REAL_POSITIONS_TRACKER[sym]
            
            # Get current unrealized profit
            unrealized_pnl = float(p.get("unRealizedProfit", 0))
            
            # Update max profit if current profit is higher
            current_max_profit = pos_info.get("max_profit", 0.0)
            if unrealized_pnl > current_max_profit:
                REAL_POSITIONS_TRACKER[sym]["max_profit"] = unrealized_pnl
                current_max_profit = unrealized_pnl
            
            # Update max loss if current loss is deeper (more negative)
            current_max_loss = pos_info.get("max_loss", 0.0)
            if unrealized_pnl < current_max_loss:
                REAL_POSITIONS_TRACKER[sym]["max_loss"] = unrealized_pnl
                current_max_loss = unrealized_pnl
            
            # Add to total for average calculation
            total_max_profit += current_max_profit
            total_max_loss += current_max_loss
            position_count += 1
        
        # Calculate average max profit and max loss
        avg_max_profit = total_max_profit / position_count if position_count > 0 else 0.0
        avg_max_loss = total_max_loss / position_count if position_count > 0 else 0.0
        
        # Store in STATE for persistence
        STATE["avg_max_profit"] = avg_max_profit
        STATE["avg_max_loss"] = avg_max_loss
        
        # Log the averages if there are open positions
        if position_count > 0:
            log(f"[MAX PROFIT/LOSS] Open positions: {position_count}, Avg max profit: ${avg_max_profit:.2f}, Avg max loss: ${avg_max_loss:.2f}")
        
        return avg_max_profit
        
    except Exception as e:
        log(f"[UPDATE MAX PROFIT ERR] {e}")
        # Return cached value on exception
        return STATE.get("avg_max_profit", 0.0)

# ===================== CRASH-BOUNCE ALERTS (SIGNAL ONLY) =====================
CRASH_BOUNCE_STATE_FILE = os.path.join(DATA_DIR, "crash_bounce_state.json")
CRASH_BOUNCE_SCAN_SECONDS = 180
CRASH_DATA_FALLBACK_ENABLED = 1  # WS/cache -> REST -> Binance daily archive
CRASH_BOUNCE_TOP_LOSERS = 45
CRASH_BOUNCE_DROP_PCT = 12.0
CRASH_BOUNCE_FILTER_VERSION = "five_day_entry_v2_only"
CRASH_V2_SIGNAL_TTL_SECONDS = 280
# Real BUY orders are intentionally stricter than delayed V2/Telegram research.
CRASH_LIVE_ENTRY_TTL_SECONDS = 120
CRASH_BOUNCE_COOLDOWN_SECONDS = 24 * 3600
CRASH_BOUNCE_TP_PCT = Decimal("0.01")
CRASH_BOUNCE_ENTRY_BUFFER = Decimal("0.003")
CRASH_BOUNCE_ONLY_TELEGRAM = True
CRASH_BOUNCE_RESEARCH_DIR = os.path.join(DATA_DIR, "crash_research")
CRASH_BOUNCE_CANDLES_FILE = os.path.join(DATA_DIR, "crash_bounce_ws_candles.json")
CRASH_BOUNCE_MARKET_FILE = os.path.join(DATA_DIR, "crash_bounce_market_cache.json")
CRASH_BOUNCE_REST_STATE_FILE = os.path.join(DATA_DIR, "crash_bounce_rest_cooldown.json")
_crash_cooldown_until = 0.0
_crash_next_request = 0.0
_crash_weight_window = -1
_crash_weight_used = 0
_crash_ip_weight_limit = 2400
_crash_backoff = 0
_TG_COMMAND_CONTEXT = threading.local()
_CRASH_STATE_LOCK = threading.RLock()
_CRASH_ACTIVE_STATE = None
# Temporary operator pause. Shared market cache and order management stay active.
_CRASH_PAPER_PAUSED = os.getenv("CRASH_BOUNCE_PAPER_PAUSED", "1") == "1"
# Bounded trade-event queue: never block the WebSocket receiver on REST/bootstrap
# or disk persistence. A full queue is flagged as a tracking gap, not a TP.
_CRASH_TRADE_BUFFER = deque(maxlen=50000)
_CRASH_TRADE_BUFFER_LOCK = threading.Lock()
_CRASH_TRADE_BUFFER_OVERFLOW = False


def crash_bounce_plan(klines, last_price, tick_size, now_ms):
    """4h CLOSED-candle low + 0.3%; levels only, never an order/fill."""
    closed = [r for r in klines if len(r) > 6 and int(r[6]) < now_ms]
    # Permit up to two genuinely missing CLOSED candles in the 4h window,
    # without manufacturing an OHLCV bar or moving the 4h reference window.
    # Latest observed close must still be fresh (<30 minutes).
    closed.sort(key=lambda r: int(r[0]))
    if len(closed) < 14:
        return None
    last = closed[-1]
    if not 0 <= now_ms - int(last[6]) <= 30 * 60 * 1000:
        return None
    step = 15 * 60 * 1000
    last_open = int(last[0])
    recent = {int(r[0]):r for r in closed
              if last_open-15*step <= int(r[0]) <= last_open
              and (last_open-int(r[0])) % step == 0}
    if len(recent) < 14:
        return None
    lows = [Decimal(str(r[3])) for r in recent.values()]
    price, tick = Decimal(str(last_price)), Decimal(str(tick_size))
    if any(not x.is_finite() or x <= 0 for x in lows + [price, tick]):
        return None
    # Include a currently observed lower price without using an unfinished
    # candle's high/low as confirmed support.
    low = min(min(lows), price)
    entry = ((low * (1 + CRASH_BOUNCE_ENTRY_BUFFER) / tick)
             .to_integral_value(rounding="ROUND_CEILING") * tick)
    tp = ((entry * (1 + CRASH_BOUNCE_TP_PCT) / tick)
          .to_integral_value(rounding="ROUND_CEILING") * tick)
    return {"entry": format(entry, "f"), "tp": format(tp, "f"),
            "reference_low": format(low, "f"), "tick_size": format(tick, "f"),
            "last_price": format(price, "f"),
            "recent_4h_observed": len(recent),
            "recent_4h_missing": 16 - len(recent),
            "confirmation": "Dip korunmalı; giriş seviyesi aşağıdan yukarı geçilmeli."}


def _crash_wait_until(until):
    while time.time() < until:
        time.sleep(min(60, until - time.time()))


def _crash_set_cooldown(until):
    global _crash_cooldown_until
    _crash_cooldown_until = max(_crash_cooldown_until, until)
    with SAVE_LOCK:
        tmp = CRASH_BOUNCE_REST_STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump({"until": _crash_cooldown_until}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, CRASH_BOUNCE_REST_STATE_FILE)
    BinanceRateLimiter.set_ban(until_ts=_crash_cooldown_until)


_CRASH_PUBLIC_LOCK = threading.RLock()


def _crash_public_get(path, params=None):
    # General research remains disabled by CRASH_RESEARCH_REST_ENABLED=0.
    with _CRASH_PUBLIC_LOCK:
        return _crash_public_get_locked(path, params)


def _crash_history_rest_get(path, params=None):
    """Isolated last-resort history gaps, not a general research REST switch."""
    if os.getenv("CRASH_HISTORY_REST_LAST_RESORT_ENABLED", "1") != "1":
        raise RuntimeError("HISTORY_BINANCE_REST_DISABLED")
    # Share account-order IP budget, public cooldown, and request pacing.
    with _CRASH_PUBLIC_LOCK:
        return _crash_public_get_locked(path, params, history_only=True)


def _crash_public_get_locked(path, params=None, history_only=False):
    global _crash_next_request, _crash_weight_window, _crash_weight_used, _crash_backoff
    if path not in ("/fapi/v1/exchangeInfo", "/fapi/v1/klines", "/api/v3/klines",
                    "/futures/data/openInterestHist", "/fapi/v1/fundingRate"):
        raise ValueError("Crash-only endpoint not allowed")
    if history_only:
        from crash_policy import supported_symbol
        p = params if isinstance(params, dict) else {}
        count, first, last = p.get("limit"), p.get("startTime"), p.get("endTime")
        if (path != "/fapi/v1/klines" or p.get("interval") != "15m"
                or not supported_symbol(p.get("symbol"))
                or type(count) is not int or not 1 <= count <= 192
                or type(first) is not int or type(last) is not int
                or first <= 0 or first % 900000 or (last + 1) % 900000
                or last - first + 1 != count * 900000):
            raise ValueError("History fallback requires bounded closed 15m gap")
    # Research can never consume the Binance IP budget intended for account
    # positions, BUY reconciliation or TP. Exchange metadata remains available
    # once a day, to keep the live V2 futures symbol universe validated.
    if (path != "/fapi/v1/exchangeInfo" and not history_only
            and os.getenv("CRASH_RESEARCH_REST_ENABLED", "1") != "1"):
        raise RuntimeError("RESEARCH_BINANCE_REST_DISABLED")
    if time.time() < _crash_cooldown_until or BinanceRateLimiter.is_banned():
        raise RuntimeError("Binance REST cooldown active")
    weight = 5
    window = int(time.time() // 60)
    if window != _crash_weight_window:
        _crash_weight_window, _crash_weight_used = window, 0
    if _crash_weight_used + weight > 120:
        _crash_wait_until((window + 1) * 60 + 1)
        _crash_weight_window, _crash_weight_used = int(time.time() // 60), 0
    _crash_wait_until(_crash_next_request)
    _crash_next_request = time.time() + 1.0
    _crash_weight_used += weight
    # Use the same budget as BinanceBroker: research is paced and cannot
    # spend the capacity reserved for live entry reconciliation and TP.
    budget = globals().get("_CRASH_IP_BUDGET")
    if budget is None:
        from crash_rest_budget import BUDGET as budget
    from crash_rest_budget import estimated_weight
    budget.reserve("research", estimated_weight(path, params))
    base = "https://api.binance.com" if path.startswith("/api/v3/") else BINANCE_FAPI
    response = requests.get(base + path, params=params, timeout=10)
    budget.observe(response.headers, response.status_code,
                   response.headers.get("Retry-After", 0))
    if response.status_code in (403, 418, 429):
        floor = 900 if response.status_code in (403, 418) else 120
        _crash_backoff = min(86400, max(floor, _crash_backoff * 2))
        try:
            retry = float(response.headers.get("Retry-After", 0))
            if not math.isfinite(retry):
                retry = 0
        except (TypeError, ValueError):
            retry = 0
        until = time.time() + max(_crash_backoff, retry) + 5
        try:
            message = response.json().get("msg", "")
            match = re.search(r"banned until (\d{10,16})", message)
            if match:
                stamp = float(match.group(1))
                until = max(until, (stamp / 1000 if stamp > 1e11 else stamp) + 5)
        except (ValueError, AttributeError, TypeError):
            pass
        log(f"[CRASH REST HTTP LIMIT] status={response.status_code}; endpoint={path}; "
            f"symbol={(params or {}).get('symbol', 'ALL')}; "
            f"used_weight_1m={response.headers.get('X-MBX-USED-WEIGHT-1M', 'bilinmiyor')}; "
            f"retry_after_sn={retry}; REST_bekleme_sn={max(0, int(until-time.time()))}; "
            f"bekleme_bitis_epoch={until:.0f}; gecmis_mum_sorgulari_bekletiliyor")
        _crash_set_cooldown(until)
        response.raise_for_status()
    response.raise_for_status()
    data = response.json()
    if path.endswith("/exchangeInfo"):
        limits = [float(r["limit"]) for r in data.get("rateLimits", [])
                  if r.get("rateLimitType") == "REQUEST_WEIGHT"
                  and r.get("interval") == "MINUTE" and r.get("intervalNum") == 1]
        if limits:
            globals()["_crash_ip_weight_limit"] = min(limits)
    try:
        used = float(response.headers.get("X-MBX-USED-WEIGHT-1M", 0))
        if used >= _crash_ip_weight_limit * 0.5:
            log(f"[CRASH REST WEIGHT GUARD] IP used weight={used}; protective pause, not a 429")
            _crash_set_cooldown((int(time.time() // 60) + 1) * 60 + 5)
    except (ValueError, TypeError):
        pass
    return data


def _crash_save_state(state):
    # Unlike the legacy safe_save helper, propagate persistence failures:
    # never send an alert unless its cooldown/pending record is durable.
    with SAVE_LOCK:
        tmp = CRASH_BOUNCE_STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, CRASH_BOUNCE_STATE_FILE)


def _crash_load_state():
    if not os.path.exists(CRASH_BOUNCE_STATE_FILE):
        return {"symbols": {}, "history": []}
    # Fail closed on corrupt state so a restart cannot repeat every alert.
    with open(CRASH_BOUNCE_STATE_FILE, encoding="utf-8") as handle:
        state = json.load(handle)
    if not isinstance(state, dict) or not isinstance(state.get("symbols"), dict):
        raise ValueError("Invalid crash-bounce state")
    state.setdefault("history", [])
    for record in state["history"]:
        if "tracking_status" not in record:
            record["tracking_status"] = "LEGACY_UNKNOWN"
    state.setdefault("report", {"last_success_at":time.time()-86400})
    return state



def _crash_telegram_receipt(message):
    """Return Telegram API acceptance metadata; never persist a bot token."""
    attempt_at = time.time()
    if not BOT_TOKEN or not CHAT_ID:
        return {"ok":False, "attempt_at":attempt_at, "error":"MISSING_TELEGRAM_CREDENTIALS"}
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            data={"chat_id":CHAT_ID, "text":message}, timeout=10)
        payload = response.json()
        if response.ok and payload.get("ok") and isinstance(payload.get("result"), dict):
            message_id = payload["result"].get("message_id")
            if not isinstance(message_id, int):
                return {"ok":False, "attempt_at":attempt_at, "error":"MISSING_MESSAGE_ID"}
            return {"ok":True, "attempt_at":attempt_at, "accepted_at":time.time(),
                    "message_id":message_id}
        return {"ok":False, "attempt_at":attempt_at,
                "error":f"HTTP_{response.status_code}: " + str(payload.get("description", ""))[:100]}
    except requests.exceptions.Timeout:
        # It may have reached Telegram. Do not retry blindly and duplicate alerts.
        return {"ok":False, "attempt_at":attempt_at, "error":"TIMEOUT_DELIVERY_UNKNOWN",
                "ambiguous":True}
    except Exception as error:
        return {"ok":False, "attempt_at":attempt_at, "error":type(error).__name__}


def _crash_send_pending(state, now):
    """Dispatch qualified live candidates; Telegram delivery is informational."""
    from crash_policy import supported_symbol
    # Dispatch fresh qualified candidates independently of notification delivery.
    # Persist the one-shot marker before enqueue; never replay an old BUY.
    executor = globals().get('_CRASH_NIGHT')
    if executor is not None:
        from crash_failure_shadow import entry_block_reason
        for record in state["history"]:
            if (not supported_symbol(record.get("symbol")) or
                    record.get("v2_delivery_phase") != "CANDIDATE" or
                    record.get("v2_status") != "STRONG_V2" or record.get("v2_sent") or
                    record.get("v2_live_dispatched") or
                    record.get("tracking_status") not in ("WAIT_ENTRY", "OPEN") or
                    not 0 <= now - record["created_at"] <= CRASH_LIVE_ENTRY_TTL_SECONDS or
                    entry_block_reason(record) is not None):
                continue
            record["v2_live_dispatched"] = True
            _crash_save_state(state)
            executor.submit(dict(record), record["created_at"])
    for record in state["history"]:
        if (not supported_symbol(record.get("symbol")) or
                record.get("v2_delivery_phase") != "CANDIDATE" or
                record.get("v2_status") != "STRONG_V2" or record.get("v2_sent")):
            continue
        if record.get("v2_delivery_status") in ("EXPIRED_NOT_SENT", "UNKNOWN_DELIVERY"):
            continue
        age = now - record["created_at"]
        if age > CRASH_V2_SIGNAL_TTL_SECONDS or record.get("tracking_status") not in ("WAIT_ENTRY", "OPEN"):
            record["v2_delivery_status"] = "EXPIRED_NOT_SENT"
            _crash_save_state(state)
            continue
        if now - record.get("v2_last_attempt_at", -1e9) < 20:
            continue
        from crash_derivatives import empty_snapshot, format_shadow
        if 'derivatives_shadow' not in record:
            record['derivatives_shadow'] = empty_snapshot(record)
        shadow_message = format_shadow(record['derivatives_shadow'])
        d = record["v2_features"]
        strength = d.get("strength_score") or {}
        score_message = "📊 Kademeli güç puanı: veri yok\n"
        if strength.get("score") is not None:
            components = strength.get("components", {})
            def show(key, label):
                item = components.get(key, {})
                current = item.get("points")
                value = f"{current:.1f}" if current is not None else "veri yok"
                return f"{label} {value}/{item.get('max_points', 0):.0f}"
            score_message = (
                f"📊 GÜÇ PUANI: {strength['score']:.1f}/100 "
                f"(veri kapsamı %{strength['coverage_pct']:.0f})\n"
                + show("dip_stability", "Dip") + " | "
                + show("rsi_momentum", "RSI") + "\n"
                + show("volume_confirmation", "Hacim") + " | "
                + show("ema25_improvement", "EMA25") + "\n"
                + show("atr_tp_capacity", "ATR") + " | "
                + show("selling_slowdown", "Düşüş hızı") + " | "
                + show("btc_context", "BTC") + "\n"
            )
        from crash_context import format_context
        from crash_failure_shadow import format_warning
        context_message = format_context(d.get("five_day_context"))
        failure_shadow_message = format_warning(record.get("failure_shadow"))
        archive_count = d.get('data_sources', {}).get('BINANCE_ARCHIVE', 0)
        bybit_count = d.get('data_sources', {}).get('BYBIT_LINEAR', 0)
        coinbase_count = d.get('data_sources', {}).get('COINBASE_SPOT', 0)
        okx_count = d.get('data_sources', {}).get('OKX_SWAP', 0)
        source_message = f'Veri: Binance günlük arşivinden {archive_count} mum tamamlandı.\n' if archive_count else ''
        if bybit_count:
            source_message += (f'⚠️ Eksik {bybit_count} mum Bybit USDT Futures ile tamamlandı; '
                               'fiyat/hacim borsaya göre farklı olabilir.\n')
        if coinbase_count:
            source_message += (f'⚠️ Eksik {coinbase_count} mum Coinbase SPOT USD ile tamamlandı; '
                               'vadeli işlem fiyatı/hacmi farklıdır.\n')
        if okx_count:
            source_message += (f'⚠️ Eksik {okx_count} mum OKX USDT-SWAP ile tamamlandı; '
                               'borsalar arası fiyat/hacim farkı olabilir.\n')
        message = (f"✅ CRASH BOUNCE V2 | LONG ADAYI | {record['symbol']}\n"
                   f"24h düşüş: %{record['change_24h']:.2f}\n"
                   f"4h dipten toparlanma: %{d['recovery_4h_pct']:.2f}\n"
                   f"RSI14 (15m): {d['rsi14']:.2f}\n"
                   f"5 günlük veri: {d['candles']}/480 kapalı mum\n"
                   + (f"⚠️ {480-d['candles']} mum eksik: tahmini mum eklenmedi; "
                      "göstergeler gerçek mumlardan hesaplandı.\n"
                      if d['candles'] < 480 else "")
                   + f"{source_message}"
                   f"5 günlük değişim: %{d['return_5d_pct']:+.2f}\n"
                   f"{score_message}"
                   f"{context_message}"
                   f"{failure_shadow_message}"
                   f"{shadow_message}"
                   "Puan bilgi amaçlı; TP olasılığı değildir.\n"
                   f"Giriş seviyesi: {record['entry']} | anlık: {record.get('last_price')}\n"
                   f"TP +%1 (brüt): {record['tp']}\n"
                   "Giriş henüz gerçekleşmedi; WebSocket ile sanal izleme. Gerçek emir yok.")
        record["v2_last_attempt_at"] = now
        record["v2_telegram_attempts"] = record.get("v2_telegram_attempts", 0) + 1
        record["v2_delivery_status"] = "ATTEMPTING"
        _crash_save_state(state)
        if globals().get('_CRASH_NIGHT') is not None and _CRASH_NIGHT.enabled.is_set():
            from crash_failure_shadow import entry_block_reason, position_fraction
            block_reason = entry_block_reason(record)
            if block_reason:
                if block_reason in ('NEW_LOWS_4H_BLOCKED', 'NEW_LOWS_4H_MISSING'):
                    from crash_failure_shadow import new_lows_4h_count
                    count = new_lows_4h_count(record)
                    detail = (f'Son 4 saatte {count} yeni dip (sınır ≥4)' if count is not None
                              else '4 saatlik yeni dip sayısı eksik')
                    message = message.replace('Gerçek emir yok.',
                        f'{detail}: otomatik GTC alış emri GÖNDERİLMEZ.')
                else:
                    message = message.replace('Gerçek emir yok.',
                        '4 risk kriteri veya eksik risk verisi: otomatik GTC alış emri GÖNDERİLMEZ.')
            else:
                fraction = position_fraction(record)
                size_label = '%30' if fraction == 0.3 else '%50' if fraction == 0.5 else '%100'
                if age > CRASH_LIVE_ENTRY_TTL_SECONDS:
                    message = message.replace('Gerçek emir yok.',
                        '⚠️ Adayın 120 saniyelik güvenli alış süresi doldu. '
                        'Bu sinyal için otomatik emir GÖNDERİLMEYECEK; yalnız sanal takip.')
                else:
                    message = message.replace('Gerçek emir yok.',
                        f'Otomatik GTC limit için risk bazlı tutar: {size_label}. '
                        'Yalnız aday 120 saniyeden genç kalır ve Binance güvenlik '
                        'kontrolleri geçerse alış DENENİR; sonuç ayrı mesajla bildirilir.')
        if record.get("v2_live_dispatched"):
            message = message.replace("Giriş henüz gerçekleşmedi; WebSocket ile sanal izleme.",
                                      "WebSocket ile sanal izleme; gerçek emir sonucu ayrıdır.")
            message = message.replace("Gerçek emir yok.",
                                      "Otomatik emir adayının sonucu ayrı bildirilir.")
        receipt = _crash_telegram_receipt(message)
        monitor = globals().get('_CRASH_HEALTH')
        if monitor:
            if receipt.get('ok'):
                monitor.update(last_signal_at=receipt['accepted_at'],
                               last_signal_symbol=record['symbol'], delivery_error='yok')
            else:
                monitor.update(delivery_error=receipt.get('error', 'UNKNOWN'))
        record["v2_telegram_last_error"] = receipt.get("error")
        record["v2_telegram_response_at"] = time.time()
        if receipt["ok"]:
            record["v2_sent"] = True
            record["v2_delivery_status"] = "SENT"
            record["v2_telegram_sent_at"] = receipt["accepted_at"]
            record["v2_telegram_message_id"] = receipt["message_id"]
            try:
                if globals().get('_CRASH_SHADOW') is not None:
                    _CRASH_SHADOW.submit(record)
            except Exception as error:
                log(f'[CRASH DERIVATIVES QUEUE ERR] {type(error).__name__}')
            try:
                if globals().get('_CRASH_AI') is not None:
                    _CRASH_AI.submit(record)
            except Exception as error:
                log(f'[CRASH AI QUEUE ERR] {type(error).__name__}; V2 continues')
        else:
            record["v2_delivery_status"] = ("UNKNOWN_DELIVERY" if receipt.get("ambiguous")
                                           else "SEND_FAILED_RETRY")
        latest = state["symbols"].get(record["symbol"])
        if latest and latest.get("signal_id") == record.get("signal_id"):
            latest.update(record)
        _crash_save_state(state)
        _crash_append_data({"type":"telegram_delivery", "observed_at":time.time(),
                            "signal_id":record["signal_id"],"symbol":record["symbol"],
                            "status":record["v2_delivery_status"],
                            "attempt":record["v2_telegram_attempts"],
                            "message_id":record.get("v2_telegram_message_id"),
                            "error":record.get("v2_telegram_last_error")},time.time())


def _crash_v2_validate_entry(record, now):
    from crash_v2 import assess_entry
    path = os.path.join(CRASH_BOUNCE_RESEARCH_DIR, "history_cache", record["symbol"] + ".json")
    rows = []
    try:
        with open(path, encoding="utf-8") as handle:
            rows = json.load(handle)
    except (OSError, ValueError, TypeError):
        pass
    try:
        ws_rows = _CRASH_WS_CACHE.candles(record["symbol"])
        result = assess_entry(rows, ws_rows, now, btc_change_24h=record.get("btc_change_24h"))
        from crash_data_sources import valid_rows, source_counts
        end = int(now*1000)//900000*900000
        selected = valid_rows(rows, end-480*900000, end)
        for t, candle in valid_rows(ws_rows, end-480*900000, end).items():
            prev = selected.get(t)
            if (prev is None or len(candle)<=12 or candle[12] not in ('BYBIT_LINEAR','COINBASE_SPOT','OKX_SWAP')
                    or (len(prev)>12 and prev[12] in ('BYBIT_LINEAR','COINBASE_SPOT','OKX_SWAP'))):
                selected[t] = candle
        result['data_sources'] = source_counts(list(selected.values()))
        return result
    except (ValueError, TypeError, OverflowError, AttributeError) as error:
        log(f"[CRASH V2 HISTORY ERR] {record['symbol']}: {type(error).__name__}")
        return {"status":"MISSING_5D_HISTORY", "qualified":False, "candles":0}



def _crash_v2_assess_candidate(record, now, allow_rest=False):
    """Compute STRICT V2 from 480 candles as of initial candidate, not entry."""
    as_of = record["created_at"]
    result = _crash_v2_validate_entry(record, as_of)
    if result.get("status") == "MISSING_5D_HISTORY" and allow_rest:
        # One asynchronous owner writes the cache; never duplicate its REST work.
        _crash_queue_history(record, 'signal', as_of)
        log(f"[CRASH V2 HISTORY WAIT] {record['symbol']}: 5 gunluk veri kuyrukta; "
            "tek isci; indirmeler arasi en az 180 sn; 1-2 eksige tolerans; aday sure siniri korunuyor")
    return result


def _crash_review_candidate(state, record, now, allow_rest=False):
    from crash_policy import supported_symbol
    if record.get("v2_status") != "PENDING_5D_HISTORY":
        return
    if not supported_symbol(record.get("symbol")):
        record.update(v2_status="FILTERED_V2", v2_delivery_status="FILTERED_NOT_SENT",
                      v2_reason="NON_ASCII_OR_INVALID_SYMBOL", tracking_status="V2_FILTERED",
                      finished_at=now)
    elif now-record["created_at"] > CRASH_V2_SIGNAL_TTL_SECONDS:
        last_features = record.get("v2_features") or {}
        log(f"[CRASH V2 EXPIRED] {record['symbol']}; "
            f"age_s={now-record['created_at']:.0f}; "
            f"candles={last_features.get('candles', 'unknown')}/480; "
            f"missing_reason={last_features.get('missing_reason', 'unknown')}; "
            "no Telegram; no BUY")
        record.update(v2_status="MISSING_5D_HISTORY",v2_delivery_status="EXPIRED_NOT_SENT",
                      v2_reason="HISTORY_NOT_READY_IN_TIME",tracking_status="V2_FILTERED",
                      finished_at=now)
    else:
        result = _crash_v2_assess_candidate(record, now, allow_rest)
        record["v2_features"] = result
        if result.get("strength_score") is not None:
            record["strength_score"] = result["strength_score"]
        if result["status"] == "MISSING_5D_HISTORY":
            return
        record["v2_status"] = result["status"]
        # The risk columns are observational for ALL evaluated candidates.
        # Previously FILTERED_V2 skipped this calculation entirely, leaving
        # three '?' in Sheets even with sufficient real closed 15m history.
        # This does not make a filtered candidate tradeable or send Telegram.
        if isinstance(result.get("strength_score"), dict):
            try:
                from crash_failure_shadow import assess
                record["failure_shadow"] = assess(record, state["history"])
            except Exception as error:
                log(f"[CRASH FAILURE SHADOW ERR] {record['symbol']}: {type(error).__name__}")
        if not result["qualified"]:
            record.update(tracking_status="V2_FILTERED", finished_at=now,
                          v2_reason=result["status"], v2_delivery_status="FILTERED_NOT_SENT")
            log(f"[CRASH V2 FILTERED] {record['symbol']}; "
                f"candles={result.get('candles')}/480; "
                f"rsi={result.get('rsi14')}; "
                f"recovery={result.get('recovery_4h_pct')}; "
                "risk_research_only=1; no Telegram; no BUY")
    latest = state["symbols"].get(record["symbol"])
    if latest and latest.get("signal_id") == record.get("signal_id"):
        latest.update(record)
    _crash_save_state(state)
    _crash_append_data({"type":"v2_candidate_decision","observed_at":now,
                        "signal_id":record["signal_id"],"symbol":record["symbol"],
                        "v2_status":record["v2_status"],
                        "five_day_context":(record.get("v2_features") or {}).get("five_day_context"),
                        "new_lows_4h_gate":(record.get("failure_shadow") or {}).get("new_lows_4h_gate"),
                        "delivery_status":record.get("v2_delivery_status")},now)


def _crash_review_pending_v2(state, now):
    for record in state["history"]:
        if (record.get("v2_delivery_phase") == "CANDIDATE"
                and record.get("v2_status") == "PENDING_5D_HISTORY"):
            _crash_review_candidate(state, record, now)


def _crash_reassess_expired_history(state, now):
    """Recover only historical V2/risk labels after the candidate has expired.

    No status or delivery transition to STRONG_V2 and no executor calls.
    Strictly original-time cached closed candles, independently of live BUY.
    """
    from crash_history_reassessment import reassess_expired
    changed = reassess_expired(state, now, _crash_v2_validate_entry, log)
    if changed:
        _crash_save_state(state)


def _crash_signal_score(features):
    """Signal-time condition score, never a delivery gate or win probability."""
    def number(key, low=None, high=None):
        value = features.get(key)
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value)
                or (low is not None and value < low)
                or (high is not None and value > high)):
            return None
        return value
    rsi = number("rsi14_wilder", 0, 100)
    slope = number("ema25_slope_pct")
    ema = number("ema25", 0)
    rsi_ok = rsi is not None and rsi < 25
    slope_ok = slope is not None and slope < 0
    return dict(score=50 * (int(rsi_ok) + int(slope_ok)),
                rsi14=rsi, ema25=ema, ema25_slope_pct=slope,
                rsi_pass=rsi_ok, ema25_slope_pass=slope_ok,
                complete=rsi is not None and slope is not None)


def _crash_score_text(features):
    result = _crash_signal_score(features)
    rsi = f"{result['rsi14']:.2f}" if result['rsi14'] is not None else "veri yok"
    ema = f"{result['ema25']:.8g}" if result['ema25'] is not None else "veri yok"
    slope = f"%{result['ema25_slope_pct']:+.4f}" if result['ema25_slope_pct'] is not None else "veri yok"
    level = {100: "iki koşul uygun", 50: "bir koşul uygun", 0: "uygun koşul yok"}[result['score']]
    missing = " | eksik gösterge" if not result['complete'] else ""
    return (f"Koşul puanı: {result['score']}/100 — {level}{missing}\n"
            f"RSI14 (15m): {rsi} | <25: {'✅' if result['rsi_pass'] else '❌'}\n"
            f"EMA25 (15m): {ema}\n"
            f"EMA25 eğimi: {slope} | <0: {'✅' if result['ema25_slope_pass'] else '❌'}\n"
            "Kapalı 15m mum, sinyal anı. Puan başarı olasılığı değildir.")


def _crash_apply_filter_migration(state, now):
    """Keep confirmation removed; switch new signals to non-blocking scores."""
    if state.get("signal_filter_version") == CRASH_BOUNCE_FILTER_VERSION:
        return
    for record in state["history"]:
        record["confirmation_enabled"] = False
        confirmation = record.get("reversal_confirmation")
        if confirmation and confirmation.get("tracking_status") == "OPEN":
            confirmation.update(tracking_status="DISCONTINUED", finished_at=now,
                                discontinued_reason="confirmation_system_removed")
        if confirmation and not confirmation.get("sent"):
            confirmation.update(sent=True, delivery_status="CANCELLED_NOT_SENT")
        latest = state["symbols"].get(record.get("symbol"))
        if latest and latest.get("signal_id") == record.get("signal_id"):
            latest.update(record)
    for record in state["symbols"].values():
        record["confirmation_enabled"] = False
        record["confirmation"] = "Dip korunmalı; giriş seviyesi aşağıdan yukarı geçilmeli."
    for record in state["history"]:
        if not record.get("sent"):
            record["sent"] = True
            record["delivery_status"] = "V2_LEGACY_SUPPRESSED"
    for record in state["symbols"].values():
        if not record.get("sent"):
            record["sent"] = True
            record["delivery_status"] = "V2_LEGACY_SUPPRESSED"
    state["signal_filter_version"] = CRASH_BOUNCE_FILTER_VERSION
    # Rebuild an unsent report so it cannot advertise the removed confirmation model.
    if "report" in state:
        state["report"].pop("pending", None)
    _crash_save_state(state)


def _crash_append_data(event, now):
    """Append-only UTC daily research log; never includes credentials."""
    os.makedirs(CRASH_BOUNCE_RESEARCH_DIR, exist_ok=True)
    day = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")
    path = os.path.join(CRASH_BOUNCE_RESEARCH_DIR, day + ".jsonl")
    with SAVE_LOCK, open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _crash_features(klines, ticker, now):
    rows = [r for r in klines if int(r[6]) < int(now * 1000)][-64:]
    closes = [float(r[4]) for r in rows]
    volumes = [float(r[5]) for r in rows]
    def ema(period):
        if len(closes) < period:
            return None, None
        value = sum(closes[:period]) / period
        previous = value
        for close in closes[period:]:
            previous = value
            value += (close - value) * 2 / (period + 1)
        return value, (value / previous - 1) * 100 if previous else None
    e7, slope7 = ema(7)
    e25, slope25 = ema(25)
    rsi = None
    if len(closes) >= 15:
        changes = [b-a for a,b in zip(closes, closes[1:])]
        gain = sum(max(d, 0) for d in changes[:14]) / 14
        loss = sum(max(-d, 0) for d in changes[:14]) / 14
        for d in changes[14:]:
            gain = (gain * 13 + max(d, 0)) / 14
            loss = (loss * 13 + max(-d, 0)) / 14
        rsi = 100 - 100 / (1 + gain / loss) if loss else (100 if gain else 50)
    baseline = sum(volumes[-21:-1]) / len(volumes[-21:-1]) if len(volumes) > 1 else 0
    return {"closed_15m_ohlcv": rows, "rsi14_wilder": rsi,
            "ema7": e7, "ema25": e25, "ema7_slope_pct": slope7,
            "ema25_slope_pct": slope25,
            "volume_ratio_last_vs_previous20": volumes[-1] / baseline if baseline else None,
            "return_1h_pct": (closes[-1] / closes[-5] - 1) * 100 if len(closes) >= 5 else None,
            "ticker_24h": {k:ticker.get(k) for k in
                           ("priceChangePercent", "lastPrice", "highPrice", "lowPrice",
                            "quoteVolume", "volume", "count", "closeTime")}}


_CRASH_HISTORY_COLLECTOR = None
_CRASH_HISTORY_ERRORS = {}
_CRASH_RISK_RESEARCH = None


def _crash_live_entry_priority_active():
    """Pause optional research, not Binance BUY/TP or account WS protection.

    This is an in-process read-only guard. A queued fresh candidate retains
    its original 120-second window and is never replayed after expiration.
    """
    executor = globals().get('_CRASH_NIGHT')
    return bool(executor is not None and
                executor.live_entry_priority_active())


def _crash_risk_observe(kind, record):
    """Best-effort paper observer; never change the live transition or send orders."""
    try:
        if _CRASH_RISK_RESEARCH is not None:
            if kind == 'entry':
                payload = {k: record.get(k) for k in ('signal_id','symbol','entered_at',
                    'observed_entry_price','virtual_fill_price','strength_score')}
                payload['features'] = {'ticker_24h': (record.get('features') or {}).get('ticker_24h', {})}
            else:
                payload = {'symbol':record['symbol'], 'until':time.time()+60}
            _CRASH_RISK_RESEARCH.submit(kind, payload)
    except Exception as error:
        log(f"[CRASH RESEARCH HOOK ERR] {type(error).__name__}: {str(error)[:160]}")



def _crash_queue_history(record, phase, now):
    """Queue public research data; never block a signal on a REST download."""
    global _CRASH_HISTORY_COLLECTOR
    from crash_policy import supported_symbol
    if not supported_symbol(record.get('symbol')):
        if not record.get('history_excluded'):
            log(f"[CRASH HISTORY SKIP] symbol={record.get('symbol')!r} reason=NON_ASCII_OR_INVALID_SYMBOL")
        record['history_excluded'] = 'NON_ASCII_OR_INVALID_SYMBOL'
        return
    identity = (str(record.get('signal_id')), str(phase))
    wall = time.time()
    if wall < _CRASH_HISTORY_ERRORS.get(identity, 0):
        return
    try:
        if _CRASH_HISTORY_COLLECTOR is None:
            from crash_history import HistoryCollector
            from crash_data_sources import DataSources
            blocked = lambda: (_crash_live_entry_priority_active()
                or time.time() < _crash_cooldown_until or BinanceRateLimiter.is_banned()
                or time.time() < getattr(getattr(globals().get('_CRASH_NIGHT'), 'broker', None), 'cooldown_until', 0))
            # Only annotate the existing REST-wait log; do not change API pacing.
            def _crash_history_log(message):
                if message.startswith('[CRASH DATA REST WAIT]') and 'REST_BEKLEMESI' in message:
                    until = max(
                        _crash_cooldown_until,
                        globals().get('_rl_ban_until_ts', 0),
                        getattr(getattr(globals().get('_CRASH_NIGHT'), 'broker', None),
                                'cooldown_until', 0),
                    )
                    message += f'; REST_bekleme_sn={max(0, int(until - time.time()))}'
                log(message)

            from crash_bybit import BybitReference
            from crash_coinbase import CoinbaseReference
            bybit = BybitReference(
                os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'bybit_reference'), log)
            coinbase = CoinbaseReference(
                os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'coinbase_reference'), log)
            from crash_okx import OKXLastClosed
            # Strictly budgeted fast lane for a fresh signal's last CLOSED bar.
            urgent_bybit = BybitReference(
                os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'urgent_bybit'), log,
                min_request_gap=5, max_per_hour=36,
                per_symbol_retry=60, max_price_delta=0.005)
            urgent_okx = OKXLastClosed(log)
            urgent_binance_retry = {}
            urgent_binance_times = []

            def urgent_last(symbol, start, end, cached):
                from crash_data_sources import valid_rows, tagged
                latest = end - 900000
                anchor = end - 1800000
                known = valid_rows(cached, start, end)
                edge = known.get(anchor)
                if (edge is None or
                        len(edge)>12 and edge[12] in
                        ('BYBIT_LINEAR','COINBASE_SPOT','OKX_SWAP')):
                    return []  # Never mix venues without a Binance anchor.
                wall = time.time()
                urgent_binance_times[:] = [t for t in urgent_binance_times if wall-t < 3600]
                key = (symbol, latest)
                # Prefer keyless futures venues; use Binance REST only if
                # neither can provide a price-anchored last CLOSED candle.
                binance_only = [r for r in cached if
                                len(r) <= 12 or r[12] not in
                                ('BYBIT_LINEAR','COINBASE_SPOT','OKX_SWAP')]
                recovered = urgent_bybit.fill_missing(
                    symbol, start, end, [latest], binance_only)
                recovered = recovered or urgent_okx.fill_last(symbol, start, end, binance_only)
                if recovered:
                    return recovered
                # One bounded fallback attempt per slot; separate hourly limit.
                if (os.getenv('CRASH_HISTORY_REST_LAST_RESORT_ENABLED','1') == '1'
                        and not blocked() and len(urgent_binance_times) < 18
                        and wall >= urgent_binance_retry.get(key, 0)):
                    urgent_binance_retry[key] = wall + 90
                    urgent_binance_times.append(wall)
                    try:
                        response = _crash_history_rest_get('/fapi/v1/klines',
                            {'symbol':symbol, 'interval':'15m',
                             'startTime':latest, 'endTime':end-1, 'limit':1})
                        restored = valid_rows(response, latest, end).get(latest)
                        if restored is not None:
                            log(f'[CRASH LAST CLOSED BINANCE] {symbol}; slot={latest}')
                            return [tagged(restored, 'BINANCE_REST')]
                    except Exception as error:
                        log(f'[CRASH LAST CLOSED BINANCE WAIT] {symbol}; '
                            f'reason={type(error).__name__}')
                return []

            resolver = DataSources(os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'fallback_cache'),
                _crash_history_rest_get, blocked, _crash_history_log,
                bybit=bybit, coinbase=coinbase,
                allow_binance_rest=os.getenv("CRASH_HISTORY_REST_LAST_RESORT_ENABLED", "1") == "1")
            _CRASH_HISTORY_COLLECTOR = HistoryCollector(
                os.path.join(CRASH_BOUNCE_RESEARCH_DIR, "history_cache"),
                _crash_public_get, _crash_append_data, blocked, log,
                resolver=resolver, ws_rows=_CRASH_WS_CACHE.candles,
                on_rows=_CRASH_WS_CACHE.merge_candles,
                urgent_repair=urgent_last,
                live_entry_pending=_crash_live_entry_priority_active)
        key = phase + "_history_queued"
        if not record.get(key):
            _CRASH_HISTORY_COLLECTOR.submit(record, phase, now)
            record[key] = True
        _CRASH_HISTORY_COLLECTOR.start()
        _CRASH_HISTORY_ERRORS.pop(identity, None)
    except Exception as error:
        _CRASH_HISTORY_ERRORS[identity] = wall + 300
        # Only public research fields and a bounded error, never credentials.
        detail = str(error).replace("\n", " ")[:300]
        log(f"[CRASH HISTORY QUEUE ERR] symbol={record.get('symbol')!r} "
            f"signal_id={record.get('signal_id')!r} phase={phase!r} "
            f"as_of={now!r} error={type(error).__name__}: {detail}; retry=300s")


def _crash_entry_features(record, tickers, now):
    try:
        rows = _CRASH_WS_CACHE.candles(record['symbol'])
        ticker = next((t for t in tickers if t.get('symbol') == record['symbol']), {})
        record['entry_features'] = _crash_features(rows, ticker, now)
        record['entry_features_status'] = ('fresh' if _crash_cached_candles_valid(rows, now)
                                           else 'missing_or_stale')
        record['entry_features_at'] = now
    except Exception as error:
        record['entry_features_status'] = 'unavailable'
        log(f"[CRASH ENTRY FEATURES ERR] {type(error).__name__}")
    _crash_queue_history(record, 'entry', now)


def _crash_initialize_tracking(record):
    if "signal_id" not in record:
        record["signal_id"] = f"{record['symbol']}-{int(record['created_at'] * 1000)}"
    record.setdefault("tracking_status", "WAIT_ENTRY")
    record.setdefault("tracking_model", "sampled_limit_touch_v1")
    record.setdefault("samples", 0)
    record.setdefault("coverage_gaps", 0)
    record.setdefault("max_gap_seconds", 0)


def _crash_track_results(state, tickers, now):
    from crash_policy import TRACKING_SECONDS, POST_ENTRY_TRACKING_SECONDS, supported_symbol
    from crash_capacity_shadow import expire as expire_capacity
    for record in state["history"]:
        transition = expire_capacity(record, now)
        if transition:
            _crash_append_data({"type":"capacity_virtual_result",
                                "observed_at":now,
                                "signal_id":record.get("signal_id"),
                                "symbol":record.get("symbol"),
                                "transition":transition,
                                "paper":dict(record["capacity_virtual"])}, now)
            log(f'[CRASH CAPACITY PAPER RESULT] {record.get("symbol")}; '
                f'transition={transition}; no real order')
    prices = {}
    for ticker in tickers:
        try:
            price = float(ticker["lastPrice"])
            close_time = float(ticker.get("closeTime", now * 1000)) / 1000
            if math.isfinite(price) and price > 0 and abs(now-close_time) <= 600:
                prices[ticker["symbol"]] = price
        except (KeyError, ValueError, TypeError):
            continue
    active_samples = []
    for record in state["history"]:
        _crash_initialize_tracking(record)
        status = record["tracking_status"]
        if status == "WAIT_ENTRY" and not supported_symbol(record.get("symbol")):
            record.update(tracking_status="V2_FILTERED", v2_status="FILTERED_V2",
                          v2_reason="NON_ASCII_OR_INVALID_SYMBOL", finished_at=now)
            _crash_append_data({"type":"symbol_excluded", "observed_at":now,
                                "record":record}, now)
            continue
        if status not in ("WAIT_ENTRY", "OPEN"):
            # Continue research trajectories after TP, for alternate TP/SL tests.
            price = prices.get(record["symbol"])
            if status != "LEGACY_UNKNOWN" and price is not None and now-record["created_at"] < TRACKING_SECONDS:
                active_samples.append({"signal_id":record["signal_id"], "symbol":record["symbol"],
                                       "price":price, "status":status, "after_result":True})
            continue
        # Entry wait is 24h; an OPEN virtual trade keeps its original 150h TP window.
        since = record.get("entered_at", record["created_at"])
        deadline = (since + POST_ENTRY_TRACKING_SECONDS if status == "OPEN"
                    else record["created_at"] + TRACKING_SECONDS)
        if now >= deadline:
            record["tracking_status"] = "NO_ENTRY_OBSERVED" if status == "WAIT_ENTRY" else "TIMEOUT"
            record["finished_at"] = deadline
            record["observed_exit_price"] = record.get("last_observed_price")
            if status == "OPEN" and record.get("last_observed_price"):
                record["observed_return_pct"] = (record["last_observed_price"] / float(record["entry"]) - 1) * 100
            record["coverage_gaps"] += int(now-record.get("last_observed_at", since) > 540)
            _crash_append_data({"type":"result", "observed_at":now, "record":record}, now)
            continue
        # Live V2 never infers ordered fills from 3-minute sampled tickers.
        if record.get("tracking_model") == "ws_aggtrade_upcross_v3":
            continue
        price = prices.get(record["symbol"])
        if price is None or now <= record["created_at"]:
            continue
        previous = record.get("last_observed_at", record["created_at"])
        gap = now - previous
        if gap <= 0:
            continue
        record["max_gap_seconds"] = max(record["max_gap_seconds"], gap)
        record["coverage_gaps"] += int(gap > 540)
        record["samples"] += 1
        record["last_observed_at"] = now
        record["last_observed_price"] = price
        entry = float(record["entry"])
        upward_model = record.get("tracking_model") == "sampled_upward_cross_v2"
        prior_price = record.get("previous_watch_price", float(record.get("last_price", entry)))
        record["previous_watch_price"] = price
        if status == "WAIT_ENTRY" and upward_model and price < float(record["reference_low"]):
            record.update(tracking_status="INVALIDATED_BEFORE_ENTRY", finished_at=now,
                          invalidation_price=price)
            _crash_append_data({"type":"result", "observed_at":now, "record":record}, now)
            continue
        crossed = prior_price < entry <= price if upward_model else price <= entry
        if status == "WAIT_ENTRY" and crossed:
            if record.get("signal_filter_version") == CRASH_BOUNCE_FILTER_VERSION:
                result = _crash_v2_validate_entry(record, now)
                record["v2_features"] = result
                record["v2_status"] = result["status"]
                if not result["qualified"] or price >= float(record["tp"]):
                    record.update(tracking_status="V2_FILTERED", finished_at=now,
                                  v2_reason=("ENTRY_ABOVE_TP" if price >= float(record["tp"]) else result["status"]))
                    _crash_append_data({"type":"v2_filtered", "observed_at":now, "record":record}, now)
                    continue
            record.update(tracking_status="OPEN", entered_at=now,
                          observed_entry_price=price, virtual_fill_price=entry,
                          max_favorable_pct=0., max_adverse_pct=min(0.,(price/entry-1)*100))
            _crash_entry_features(record, tickers, now)
            # TP must be observed in a later snapshot, never at entry snapshot.
        if status == "OPEN":
            ret = (price / entry - 1) * 100
            record["max_favorable_pct"] = max(record.get("max_favorable_pct",0.), ret)
            record["max_adverse_pct"] = min(record.get("max_adverse_pct",0.), ret)
            if price >= float(record["tp"]):
                record.update(tracking_status="TP", finished_at=now,
                              tp_hours=(now-record["entered_at"])/3600,
                              observed_return_pct=(float(record["tp"])/entry-1)*100)
                _crash_append_data({"type":"result", "observed_at":now, "record":record}, now)
        active_samples.append({"signal_id":record["signal_id"], "symbol":record["symbol"],
                               "price":price, "status":record["tracking_status"]})
    if active_samples:
        _crash_append_data({"type":"tracking_samples", "observed_at":now,
                            "samples":active_samples}, now)
    for record in state["history"]:
        latest = state["symbols"].get(record["symbol"])
        if latest and latest.get("created_at") == record["created_at"]:
            latest.update(record)
    _crash_save_state(state)


def _crash_summary(records):
    counts = {key:sum(r.get("tracking_status")==key for r in records)
              for key in ("WAIT_ENTRY", "OPEN", "TP", "TIMEOUT", "NO_ENTRY_OBSERVED", "INVALIDATED_BEFORE_ENTRY", "FILTERED_OUT", "V2_FILTERED", "MISSED_SIGNAL", "LEGACY_UNKNOWN")}
    resolved = counts["TP"] + counts["TIMEOUT"]
    hours = [r["tp_hours"] for r in records if r.get("tracking_status")=="TP"]
    scored = [r["strength_score"]["score"] for r in records
              if isinstance((r.get("strength_score") or {}).get("score"), (float, int))]
    return dict(counts, signals=len(records),
                entered=counts["OPEN"]+resolved,
                observed_tp_rate_resolved_pct=100*counts["TP"]/resolved if resolved else None,
                average_tp_hours=sum(hours)/len(hours) if hours else None,
                records_with_gaps=sum(r.get("coverage_gaps",0)>0 for r in records),
                sent_candidates=sum(r.get("v2_sent") is True and
                    r.get("v2_delivery_phase")=="CANDIDATE" for r in records),
                missed_entry_above_tp=sum(r.get("v2_reason")=="ENTRY_ABOVE_TP" for r in records),
                scored_candidates=len(scored),
                mean_strength_score=round(sum(scored)/len(scored),1) if scored else None,
                score_ge75=sum(v>=75 for v in scored))


def _crash_send_report_file(path, caption):
    if not BOT_TOKEN or not CHAT_ID:
        return False
    try:
        with open(path, "rb") as handle:
            response = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendDocument",
                data={"chat_id":CHAT_ID, "caption":caption[:900]},
                files={"document":(os.path.basename(path),handle)}, timeout=60)
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            log(f"[CRASH REPORT SEND ERR] Telegram code={result.get('error_code')} reason={str(result.get('description', ''))[:180]}")
        return bool(result.get("ok"))
    except Exception as error:
        log(f"[CRASH REPORT SEND ERR] {type(error).__name__}; HTTP={getattr(getattr(error, 'response', None), 'status_code', None)}")
        return False


_CRASH_REPORT_TRANSFER = None


def _crash_report_background(action, path, period_end=None, caption=None):
    """Nonblocking daily report transport; keep the live signal scan responsive.

    One report transfer runs at a time. The worker only writes its own result
    object; the main report loop persists progress after receiving the result.
    """
    global _CRASH_REPORT_TRANSFER
    key = (action, path)
    current = _CRASH_REPORT_TRANSFER
    if current is not None:
        if current["key"] != key:
            if not current["done"]:
                return "running", None
            _CRASH_REPORT_TRANSFER = None
        elif not current["done"]:
            return "running", None
        else:
            _CRASH_REPORT_TRANSFER = None
            return (("error", current["error"]) if current["error"]
                    else ("done", current["value"]))

    job = {"key": key, "done": False, "value": None, "error": None}

    def worker():
        try:
            if action == "r2":
                from crash_report_storage import upload_private_report
                job["value"] = upload_private_report(path, period_end)
            elif action == "split":
                from crash_report_parts import report_zip_parts
                job["value"] = report_zip_parts(path)
            elif action == "telegram":
                job["value"] = _crash_send_report_file(path, caption)
            else:
                raise ValueError("UNKNOWN_REPORT_TRANSFER")
        except Exception as error:
            # Never log remote error bodies; they can contain signed URLs or
            # credentials. No live order or protective TP state is affected.
            job["error"] = type(error).__name__
        finally:
            job["done"] = True

    _CRASH_REPORT_TRANSFER = job
    threading.Thread(target=worker, name="crash-report-transfer",
                     daemon=True).start()
    return "running", None


def _crash_daily_report(state, now):
    import zipfile
    from crash_context import summarize_context
    from crash_failure_shadow import summarize as summarize_failure, export_csv as export_failure_csv
    from crash_report_schedule import prepare, success
    report = prepare(state.setdefault("report", {}), now)
    if _CRASH_REPORT_REQUEST.is_set():
        _CRASH_REPORT_REQUEST.clear()
        report.update(next_due_at=now, retry_after=0)
    pending = report.get("pending")
    if pending and not os.path.isfile(pending.get("path", "")):
        report.pop("pending", None)
        log("[CRASH REPORT] missing ZIP will be regenerated")
    if now < report["next_due_at"]:
        return
    if now < report.get("retry_after", 0):
        return
    pending = report.get("pending")
    if pending is None:
        since = report["last_success_at"]
        # Include previous entries whose labels may have matured today.
        records = [r for r in state["history"] if now-r["created_at"] <= 14*86400]
        recent = [r for r in records if now-r["created_at"] <= 7*86400]
        filtered = [r for r in recent if r.get("signal_filter_version") == CRASH_BOUNCE_FILTER_VERSION]
        daily = [r for r in filtered if r["created_at"] >= since]
        summary = _crash_summary(daily)
        rolling = _crash_summary(filtered)
        os.makedirs(CRASH_BOUNCE_RESEARCH_DIR, exist_ok=True)
        path = os.path.join(CRASH_BOUNCE_RESEARCH_DIR, f"crash_data_{int(now)}.zip")
        executor = globals().get('_CRASH_NIGHT')
        execution_orders = (executor.state.get('orders', {})
                            if executor is not None and isinstance(getattr(executor,'state',None),dict)
                            else {})
        notes = ("GÜNCEL V2: yalnız Crash Bounce çalışır, Fibonacci devre dışıdır. "
                 "7 faktörlü sürekli 0-100 güç puanı (continuous_7factor_v1); "
                 "dip, RSI yönü, hacim, EMA eğim iyileşmesi, ATR, düşüş hızı ve BTC. "
                 "Bileşenler kesirli hesaplanır; eksik veri varsa mevcut ağırlıklara "
                 "normalize edilir ve kapsam ayrı gösterilir. "
                 "Puan otomatik emir veya V2 Telegram engeli değildir, olasılık değildir. "
                 "3 dk aday taraması; tam 480 kapalı 15m mumla aday anında filtre. "
                 "Uygun aday Telegram'a giriş beklenmeden gönderilir; kabul zamanı, message_id, hata kaydedilir. "
                 "Yeni sanal giriş/TP yalnız sıralı futures aggTrade WS olaylarıyla izlenir. "
                 "ENTRY_ABOVE_TP ayrı MISSED_SIGNAL sayılır, TP sayılmaz. "
                 "Eski sampled_upward_cross_v2 kayıtları tarihsel olarak ayrı tutulur. "
                 "Günlük ZIP yalnız son 7 UTC gününün observations/*.jsonl dosyalarını içerir; eski R2 ZIP dosyaları değiştirilmez. "
                 "observations/*.jsonl içindeki history_5d olayları sinyal/ giriş anından önceki en fazla 480 kapalı 15m mumu içerir. "
                 "as_of olay zamanı, fetched_at indirme zamanıdır; complete/missing_candles eksik geçmişi gösterir. "
                 "Eski girişlere sonradan entry_features üretilmez; geçmiş mumlar indirilebilir. "
                 "Yeni sinyaller: kapalı 15m mumlarda RSI14 < 25 için 50, EMA25 eğimi < 0 için 50 puan. "
                 "Puan sinyali engellemez ve başarı olasılığı değildir. Eksik gösterge 0 puan alır ve belirtilir. "
                 "Dönüş onayı kaldırılmıştır. "
                 "Eski onaylı açıklar DISCONTINUED olarak arşivlenir; TP veya kayıp sayılmaz. "
                 "Önceki sürümde FILTERED_OUT olan kayıtlar yeniden açılmaz; eski açık ilk-model işlemleri takip edilir. "
                 "Ana özetler yalnız yeni puan sürümündeki sinyalleri içerir; eski kayıtlar ayrıca tutulur. "
                 "Yeni sampled_upward_cross_v2: önceki örnek < giriş ve yeni örnek >= giriş ise sanal giriş; "
                 "giriş öncesi dip kırılırsa INVALIDATED_BEFORE_ENTRY. Eski sampled_limit_touch_v1 kayıtları "
                 "değiştirilmez: fiyat <= giriş sanal giriş sayılır. Modelleri ayrı karşılaştırın. "
                 "daha sonraki örnek fiyat >= TP ise TP. Giriş bekleme 24h; giriş yapan sanal TP/düşüş takibi ayrıca 150h. Gerçek borsa pozisyonları bağımsız korunur. Eski TIMEOUT sonuçları yeniden açılmaz. "
                 "Gerçek emir, komisyon, kayma, funding ve kaldıraç modellenmez. "
                 "3 dakikalık örnekler arası hareketler kaçabilir; TIMEOUT TP hiç olmadı demek değildir. "
                 "TP oranı yalnız sonuçlanmış sanal girişlerden hesaplanır; açıklar ve girişsizler ayrı. "
                 "Eski kayıtlarda geçmiş sonuçlar bilinmez. UTC epoch saniye; kline zamanları milisaniye. "
                 "Yeni algoritmaları zaman bazlı eğitim/test ayrımıyla karşılaştırın; gelecek verilerini giriş özelliklerine katmayın. "
                 "Gölge TP-olmama araştırması (tp_nonclosure_shadow_v2) 4 işaret kaydeder: "
                 "zayıf yeşil mum hacmi + zayıf hacim, düşen RSI + kötüleşen EMA eğimi, "
                 "aynı coinde daha düşük seviyede tekrar ve 15dk ATR14 <%1,3. Bunlar yalnız sinyal anında bilinen verileri kullanır, "
                 "0 veya 1 risk kriterinde tam tutar ve TP %1, 2 kriterde yarım tutar ve TP %0,5, 3 kriterde %30 tutar ve TP %0,5, 4 kriterde veya eksik risk verisinde alış yoktur. "
                 "Pozisyon tutarı kaldıraç teminatı değil, emrin USDT büyüklüğüdür. "
                 "Bu politika yalnız yeni BUY için uygulanır; önceki emirlerin TP'si değiştirilmez. "
                 "V2 sinyali, sanal izleme ve mevcut TP emirleri değişmez. "
                 "failure_shadow.csv ve report.json içindeki failure_shadow_rolling'i inceleyin. "
                 "Bu koşullar tarihsel küçük örneklemden çıkarıldı ve TP olasılığı değildir. "
                 "OPEN sonuçlanmamıştır ve kayıp sayılmaz; TIMEOUT TP'ye ulaşma olasılığına dair kesin kanıt değildir.")
        with zipfile.ZipFile(path+".tmp", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("report.json", json.dumps({"schema_version":5,
                "period_start":since, "period_end":now, "daily_cohort":summary,
                "tracking_hours":24, "post_entry_tracking_hours":150, "export_days":14,
                "observation_export_days":7,
                "rolling_7d_cohort":rolling,
                "five_day_context_daily":summarize_context(daily),
                "five_day_context_rolling":summarize_context(filtered),
                "failure_shadow_daily":summarize_failure(daily, execution_orders),
                "failure_shadow_rolling":summarize_failure(filtered, execution_orders),
                "signal_filter_version":CRASH_BOUNCE_FILTER_VERSION,
                "strength_score_version":"continuous_7factor_v1",
                "strength_score_blocks_delivery":False,
                "legacy_7d_cohort":_crash_summary([r for r in recent
                    if r.get("signal_filter_version") != CRASH_BOUNCE_FILTER_VERSION]),
                "rolling_7d_by_model":{model:_crash_summary([r for r in recent
                    if r.get("tracking_model", "legacy_unknown")==model])
                    for model in sorted({r.get("tracking_model", "legacy_unknown") for r in recent})},
                "notes":notes}, ensure_ascii=False, indent=2))
            from crash_derivatives import export_csv, summarize
            archive.writestr("derivatives_shadow.csv", export_csv(records))
            archive.writestr("failure_shadow.csv", export_failure_csv(records, execution_orders))
            from crash_ai import export_csv as export_ai_csv
            archive.writestr("openai_reviews.csv", export_ai_csv(records))
            ai_market_path = os.path.join(globals().get('DATA_DIR', os.path.dirname(CRASH_BOUNCE_RESEARCH_DIR)), 'ai_top_gainers', 'top_gainers_state.json')
            if os.path.isfile(ai_market_path):
                archive.write(ai_market_path, 'ai_market/top_gainers_state.json')
            archive.writestr("derivatives_summary.json", json.dumps(summarize(records), ensure_ascii=False, indent=2))
            archive.writestr("signals_and_outcomes.json", json.dumps(records, ensure_ascii=False, indent=2))
            # Only the latest seven UTC calendar-day observation logs go into each ZIP.
            # Older R2 ZIPs remain intact; the rolling window drops one old day daily.
            for offset in range(7):
                day = datetime.fromtimestamp(now-offset*86400, tz=timezone.utc).strftime("%Y-%m-%d")
                source = os.path.join(CRASH_BOUNCE_RESEARCH_DIR, day+".jsonl")
                if os.path.exists(source):
                    archive.write(source, "observations/"+day+".jsonl")
            # Stop adding stale disabled risk_v1 snapshots to fresh daily ZIPs.
            if os.getenv("CRASH_RISK_V1_ENABLED", "0") == "1":
                risk_dir = os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'risk_v1')
                for name in ('summary.json', 'state.json'):
                    source = os.path.join(risk_dir, name)
                    if os.path.isfile(source):
                        archive.write(source, 'risk_scenarios/'+name)
            archive.writestr("README.txt", notes + "\nRisk v1 shadow test: " +
                ("ENABLED; see risk_scenarios/*.json."
                 if os.getenv("CRASH_RISK_V1_ENABLED", "0") == "1"
                 else "DISABLED; no new risk_v1 quote/strategy logs are recorded."))
        os.replace(path+".tmp",path)
        rate = rolling["observed_tp_rate_resolved_pct"]
        avg = rolling["average_tp_hours"]
        mean_score = rolling["mean_strength_score"]
        mean_score_text = f"{mean_score:.1f}" if mean_score is not None else "veri yok"
        failure_summary = summarize_failure(filtered)
        low_volume = failure_summary["groups"]["weak_volume"]
        caption = (f"📊 CRASH BOUNCE — 24h data\nYeni sinyal: {summary['signals']}\n"
                   "V2 güç puanı 0-100: 7 faktör oransal, sinyali engellemez.\n"
                   f"Puanlı aday {rolling['scored_candidates']} | Ort. güç {mean_score_text}/100 "
                   f"| ≥75 puan {rolling['score_ge75']}\n"
                   f"Son 7 gün: giriş {rolling['entered']} | TP {rolling['TP']} | zaman aşımı {rolling['TIMEOUT']}\n"
                   f"Giriş bekleyen {rolling['WAIT_ENTRY']} | açık {rolling['OPEN']} | giriş görülmeyen {rolling['NO_ENTRY_OBSERVED']}\n"
                   f"Giriş öncesi dip kırılan {rolling['INVALIDATED_BEFORE_ENTRY']}\n"
                   f"V2 Telegram kabul edilen: {rolling['sent_candidates']} | giriş/TP atlaması: {rolling['missed_entry_above_tp']}\n"
                   f"Gölge zayıf hacim: {low_volume['signals']} sinyal | TP {low_volume['tp']} "
                 f"| açık {low_volume['open_unresolved']} | timeout {low_volume['timeout']} (7g; gerçek BUY engelli)\n"
                 f"Sonuçlananlarda gözlenen TP: {f'%{rate:.1f}' if rate is not None else 'henüz yok'}\n"
                   f"Ort. TP: {f'{avg:.2f} saat' if avg is not None else 'henüz yok'} | veri boşluğu: {rolling['records_with_gaps']}\n"
                   "3dk aday taraması; sanal giriş/TP sırası WS aggTrade olaylarından. Gerçek emir değildir. ZIP: fiyatlar ve sonuçlar.")
        pending = report["pending"] = {"path":path,"caption":caption,"period_end":now}
        _crash_save_state(state)
    report["retry_after"] = now + 1800
    _crash_save_state(state)
    if not pending.get('summary_sent'):
        receipt = _crash_telegram_receipt(pending['caption'])
        pending['summary_sent'] = bool(receipt.get('ok') or receipt.get('ambiguous'))
        log(f"[CRASH REPORT SUMMARY] accepted={receipt.get('ok')} error={receipt.get('error')}")
        _crash_save_state(state)
    from crash_report_parts import REPORT_PART_LIMIT_BYTES
    from crash_report_storage import r2_configured

    # Cloud storage is opt-in. Partial credentials never change trading
    # behavior and fall back to independent Telegram ZIP parts.
    try:
        use_r2 = r2_configured()
    except ValueError:
        use_r2 = False
        log("[CRASH REPORT R2] incomplete configuration; Telegram fallback")

    if use_r2 and not pending.get("r2_failed") and not pending.get("r2_uploaded"):
        status, result = _crash_report_background(
            "r2", pending["path"], period_end=pending["period_end"])
        if status == "running":
            report["retry_after"] = now + 15
            _crash_save_state(state)
            return
        if status == "done" and isinstance(result, dict) and result.get("url"):
            pending["r2_uploaded"] = True
            pending["r2_url"] = result["url"]
            pending["r2_key"] = result["key"]
            log(f"[CRASH REPORT R2] uploaded; bytes={result['size_bytes']}; "
                "private=1; signed_url=7d")
            _crash_save_state(state)
        else:
            pending["r2_failed"] = True
            log(f"[CRASH REPORT R2 WAIT] {str(result)[:60]}; "
                "fallback=49MB Telegram ZIP parts")
            _crash_save_state(state)

    if pending.get("r2_uploaded"):
        # The original entire ZIP, rather than fragmented observations, is
        # available in a private bucket; never log the signed download URL.
        announcement = (
            pending["caption"] +
            "\n📦 Tam ZIP arşivi buluta kaydedildi.\n"
            "🔒 Özel indirme bağlantısı (7 gün geçerli):\n" +
            pending["r2_url"] +
            "\nArşiv dosyası bulutta saklanmaya devam eder.")
        receipt = _crash_telegram_receipt(announcement)
        if receipt.get("ok"):
            local_zip = pending["path"]
            success(report, now)
            report.pop("last_zip_error", None)
            _crash_save_state(state)
            # Original research records remain untouched. Remove only the
            # already-verified packaged ZIP to save scarce Render disk space.
            try:
                os.unlink(local_zip)
            except OSError:
                pass
            log("[CRASH REPORT] daily cloud link sent; private R2 ZIP stored")
        else:
            report["retry_after"] = now + 1800
            _crash_save_state(state)
            log(f"[CRASH REPORT LINK RETRY] code={receipt.get('error', 'UNKNOWN')}")
        return

    # No R2 credentials or upload failure: Telegram gets all parts. Small
    # reports retain their original single-document behavior.
    if os.path.getsize(pending["path"]) <= REPORT_PART_LIMIT_BYTES:
        if _crash_send_report_file(pending["path"], pending["caption"]):
            success(report, now)
            report.pop("last_zip_error", None)
            _crash_save_state(state)
            log("[CRASH REPORT] daily data sent")
        return

    parts = pending.get("parts")
    if not parts or not all(os.path.isfile(p) for p in parts):
        status, result = _crash_report_background("split", pending["path"])
        if status == "running":
            report["retry_after"] = now + 15
            _crash_save_state(state)
            return
        if status != "done" or not isinstance(result, list) or not result:
            report["retry_after"] = now + 1800
            _crash_save_state(state)
            log(f"[CRASH REPORT PARTS WAIT] {str(result)[:60]}; retry=30m")
            return
        pending["parts"] = parts = result
        pending.setdefault("part_index", 0)
        log(f"[CRASH REPORT PARTS READY] count={len(parts)}; "
            f"limit_bytes={REPORT_PART_LIMIT_BYTES}")
        _crash_save_state(state)
    index = int(pending.get("part_index", 0))
    if index < 0 or index >= len(parts):
        index = 0
        pending["part_index"] = 0
    partpath = parts[index]
    part_caption = (f"📦 CRASH BOUNCE günlük arşiv | Bölüm {index+1}/{len(parts)}\n"
                    f"Dosya: {os.path.basename(partpath)}\n"
                    "Tüm parçalar bağımsız ZIP; MULTIPART_README.txt açıklamasına bakın.")
    status, sent = _crash_report_background(
        "telegram", partpath, caption=part_caption)
    if status == "running":
        report["retry_after"] = now + 15
        _crash_save_state(state)
        return
    if status != "done" or not sent:
        report["retry_after"] = now + 1800
        _crash_save_state(state)
        log(f"[CRASH REPORT PART SEND WAIT] index={index+1}/{len(parts)}; retry=30m")
        return
    pending["part_index"] = index + 1
    if pending["part_index"] < len(parts):
        report["retry_after"] = now + 15
        _crash_save_state(state)
        log(f"[CRASH REPORT PART SENT] index={index+1}/{len(parts)}")
        return
    final_parts = list(parts)
    success(report, now)
    report.pop("last_zip_error", None)
    _crash_save_state(state)
    for partpath in final_parts:
        if partpath != pending["path"]:
            try:
                os.unlink(partpath)
            except OSError:
                pass
    log(f"[CRASH REPORT] all {len(parts)} Telegram ZIP parts sent")



class CrashBounceWebSocketCache:
    """One routed futures socket; delta ticker cache + closed 15m candles."""
    URL = "wss://fstream.binance.com/market/stream?streams=!ticker@arr"
    STALE_SECONDS = 120
    WATCHDOG_SECONDS = 5

    def __init__(self):
        self.lock = threading.RLock()
        self.send_lock = threading.Lock()
        self.tickers = {}
        self.rows = {}
        self.last_ws_closed = {}  # Direct x=true events during THIS connection only.
        self.wanted = set()
        self.shadow_wanted = set()  # bounded research-only kline streams
        self.trade_wanted = set()
        self._loading = False
        self.connected = False
        self.opened_at = 0.
        self.ws = None
        self.thread = None
        self.dirty = False
        self.last_warning = 0.
        self.last_ticker_at = 0.
        self.watchdog_thread = None
        self.reconnects = 0
        self.reconnect_requested = False

    def load(self):
        if not os.path.exists(CRASH_BOUNCE_CANDLES_FILE):
            return
        try:
            with open(CRASH_BOUNCE_CANDLES_FILE, encoding="utf-8") as handle:
                saved = json.load(handle)
            if not isinstance(saved, dict):
                raise ValueError("Invalid candle cache")
            self._loading = True
            try:
                for symbol, rows in saved.items():
                    if isinstance(rows, list):
                        self.merge_candles(symbol, rows)
            finally:
                self._loading = False
            self.dirty = False
        except Exception as error:
            log(f"[CRASH WS CACHE] rebuilding invalid cache: {type(error).__name__}")

    def merge_candles(self, symbol, rows):
        with self.lock:
            merged = {int(r[0]): list(r) for r in self.rows.get(symbol, [])}
            for row in rows:
                try:
                    if len(row) < 7 or int(row[6]) >= int(time.time()*1000):
                        continue
                    values = [float(row[i]) for i in (1,2,3,4)]
                    if any(not math.isfinite(v) or v <= 0 for v in values):
                        continue
                    volume = float(row[5])
                    if not math.isfinite(volume) or volume < 0:
                        continue
                    if int(row[6])-int(row[0]) != 900000-1:
                        continue
                    old = merged.get(int(row[0]))
                    if (len(row)>12 and row[12]=='BYBIT_LINEAR' and old is not None
                            and (len(old)<=12 or old[12] not in ('BYBIT_LINEAR','COINBASE_SPOT','OKX_SWAP'))):
                        continue  # Never overwrite a Binance candle with a Bybit one.
                    merged[int(row[0])] = list(row)
                except (ValueError, TypeError, IndexError):
                    continue
            # Two days of genuine closed 15m bars for paper research only.
            # The existing V2 symbols retain their original 64-bar limit.
            limit = 192 if symbol in self.shadow_wanted or (self._loading and len(rows) > 64) else 64
            self.rows[symbol] = [merged[t] for t in sorted(merged)][-limit:]
            self.dirty = True

    def candles(self, symbol):
        with self.lock:
            return [list(r) for r in self.rows.get(symbol, [])]

    def last_ws_observation(self, symbol):
        with self.lock:
            found = self.last_ws_closed.get(symbol)
            return dict(found) if found else None

    def flush(self):
        with self.lock:
            if not self.dirty:
                return
            saved = {s:[list(r) for r in rows] for s,rows in self.rows.items()}
            self.dirty = False
        try:
            _crash_write_json(CRASH_BOUNCE_CANDLES_FILE, saved)
        except Exception:
            with self.lock:
                self.dirty = True
            raise

    def on_message(self, ws, message):
        from crash_policy import supported_symbol
        if ws is not None and ws is not self.ws:
            return
        try:
            payload = json.loads(message)
            data = payload.get("data", payload) if isinstance(payload, dict) else payload
            if isinstance(data, list):
                for item in data:
                    try:
                        symbol = item["s"]
                        if int(item.get("st",1)) != 1 or not supported_symbol(symbol):
                            continue
                        price, change = float(item["c"]), float(item["P"])
                        event_time = int(item["E"])/1000
                        if not math.isfinite(price) or price<=0 or not math.isfinite(change):
                            continue
                        if abs(time.time()-event_time)>120:
                            continue
                        ticker = {"symbol":symbol, "lastPrice":item["c"],
                                  "priceChangePercent":item["P"], "closeTime":item["E"],
                                  "highPrice":item.get("h"), "lowPrice":item.get("l"),
                                  "volume":item.get("v"), "quoteVolume":item.get("q"),
                                  "count":item.get("n"), "source":"BINANCE_FUTURES_WS"}
                        with self.lock:
                            old = self.tickers.get(symbol)
                            if old is None or event_time >= old["event_time"]:
                                self.tickers[symbol] = {"ticker":ticker, "event_time":event_time,
                                                        "received_at":time.time()}
                                self.last_ticker_at = time.time()
                    except (KeyError,ValueError,TypeError,AttributeError):
                        continue
            elif isinstance(data, dict) and data.get("e") == "aggTrade":
                symbol = data.get("s","")
                if symbol.endswith("USDT"):
                    event_at = int(data["T"])/1000.0
                    # Do not replay stale prints after reconnect.
                    if 0 <= time.time()-event_at <= 5:
                        _crash_enqueue_trade(symbol, float(data["p"]), event_at, int(data["a"]))
            elif isinstance(data, dict) and data.get("e") == "kline":
                k = data["k"]
                if k.get("i") != "15m" or k.get("x") is not True:
                    return
                symbol = data["s"]
                if int(data.get("st",1))!=1 or not supported_symbol(symbol):
                    return
                row = [k["t"],k["o"],k["h"],k["l"],k["c"],k["v"],k["T"],
                       k.get("q"),k.get("n",0),k.get("V"),k.get("Q"),"0"]
                self.merge_candles(symbol, [row])
                with self.lock:
                    self.last_ws_closed[symbol] = {'open_ms': int(k['t']), 'received_at': time.time()}
                # Read-only shadow feed. Pass ONLY this actual closed WS event;
                # never forward REST, archive, or alternate-venue cache rows.
                feed = globals().get("_CRASH_DAY_TRADER_WS_FEED")
                if feed is not None:
                    try:
                        feed.submit(symbol, row)
                    except Exception as error:
                        if time.time()-self.last_warning>60:
                            self.last_warning=time.time()
                            log(f"[DAY TRADER WS FEED ERR] {type(error).__name__}")
            elif isinstance(data, dict) and "code" in data:
                log(f"[CRASH WS SERVER ERR] code={data['code']}")
        except (ValueError,TypeError,KeyError,AttributeError):
            if time.time()-self.last_warning>60:
                self.last_warning=time.time()
                log("[CRASH WS] invalid event ignored")

    def snapshot(self, now):
        with self.lock:
            if not self.connected or now-self.opened_at<20:
                return []
            return [dict(r["ticker"]) for r in self.tickers.values()
                    if 0<=now-r["event_time"]<=120 and now-r["received_at"]<=120]

    def _send(self, method, symbols, suffix="@kline_15m"):
        if not symbols:
            return
        with self.send_lock:
            with self.lock:
                ws, connected = self.ws, self.connected
            if not ws or not connected:
                return
            try:
                ws.send(json.dumps({"method":method,
                    "params":[s.lower()+suffix for s in sorted(symbols)],
                    "id":str(time.time_ns())}))
            except Exception:
                ws.close()

    def reconcile(self, symbols, trade_symbols=None, research_symbols=None):
        from crash_policy import supported_symbol
        base = {s for s in symbols if supported_symbol(s)}
        trades = set(trade_symbols or ())
        if len(base)>100 or len(trades)>100:
            raise ValueError("Too many crash websocket subscriptions")
        with self.lock:
            if research_symbols is not None:
                research = {s for s in research_symbols if supported_symbol(s)}
                # 36 existing scalp slots + 50 structure monitor slots.
                if len(research) > 86:
                    raise ValueError("Too many shadow research subscriptions")
                self.shadow_wanted = research
            wanted = base | self.shadow_wanted
            old, self.wanted = self.wanted, wanted
            old_trades, self.trade_wanted = self.trade_wanted, trades
        # Existing single WebSocket: NO REST, no extra socket or real orders.
        self._send("UNSUBSCRIBE", old-wanted)
        self._send("SUBSCRIBE", wanted-old)
        self._send("UNSUBSCRIBE", old_trades-trades, "@aggTrade")
        self._send("SUBSCRIBE", trades-old_trades, "@aggTrade")

    def on_open(self, ws):
        with self.lock:
            self.connected=True
            self.ws=ws
            self.opened_at=time.time()
            self.last_ticker_at=0.
            self.reconnect_requested=False
            self.tickers={}  # Never carry pre-disconnect prices into a new session.
            self.last_ws_closed={}  # Old cache rows are NOT proof of a new WS event.
            wanted=set(self.wanted)
            trade_wanted=set(self.trade_wanted)
        self._send("SUBSCRIBE", wanted)
        self._send("SUBSCRIBE", trade_wanted, "@aggTrade")
        log("[CRASH WS OPEN] futures ticker + trade streams connected")

    def on_close(self, ws, code, message):
        with self.lock:
            if ws is not self.ws:
                return
            self.connected=False
            self.tickers={}
        log(f"[CRASH WS CLOSED] code={code} reason={str(message)[:160]}; reconnecting with backoff")

    def on_error(self, ws, error):
        log(f"[CRASH WS ERR] {type(error).__name__}: {str(error)[:200]}")

    def health(self, now=None):
        now = time.time() if now is None else now
        with self.lock:
            age = max(0., now-(self.last_ticker_at or self.opened_at)) if self.opened_at else None
            return {"connected":self.connected, "ticker_age_seconds":age,
                    "ticker_count":len(self.tickers), "reconnects":self.reconnects,
                    "kline_subscriptions":len(self.wanted), "trade_subscriptions":len(self.trade_wanted)}

    def watchdog_step(self):
        now = time.time()
        with self.lock:
            age = now-(self.last_ticker_at or self.opened_at)
            if not self.connected or self.reconnect_requested or age <= self.STALE_SECONDS:
                return
            ws = self.ws
            self.reconnect_requested = True
            self.connected = False
            self.tickers = {}
        log(f"[CRASH WS STALE] no fresh ticker for {age:.1f}s; closing socket to reconnect")
        if ws is not None:
            try:
                ws.close(timeout=5)
            except Exception as error:
                log(f"[CRASH WS CLOSE ERR] {type(error).__name__}: {str(error)[:160]}")

    def _watchdog(self):
        while True:
            try:
                self.watchdog_step()
            except Exception as error:
                log(f"[CRASH WS WATCHDOG ERR] {type(error).__name__}: {str(error)[:160]}")
            time.sleep(self.WATCHDOG_SECONDS)

    def _run(self):
        import random
        delay=5
        while True:
            started=time.time()
            try:
                self.reconnects += 1
                log(f"[CRASH WS CONNECT] attempt={self.reconnects}")
                self.ws = _websocket_lib.WebSocketApp(self.URL, on_open=self.on_open,
                    on_message=self.on_message, on_close=self.on_close, on_error=self.on_error)
                # websocket-client automatically replies to server PING frames.
                self.ws.run_forever(ping_interval=60, ping_timeout=20)
            except Exception as error:
                log(f"[CRASH WS CONNECT ERR] {type(error).__name__}: {str(error)[:200]}")
            finally:
                with self.lock:
                    self.connected=False
                    self.tickers={}
            if time.time()-started>300:
                delay=5
            wait = min(60,delay)+random.uniform(0,3)
            log(f"[CRASH WS RETRY] in {wait:.1f}s attempt={self.reconnects}")
            time.sleep(wait)
            delay=min(60,delay*2)

    def start(self):
        if not self.watchdog_thread or not self.watchdog_thread.is_alive():
            self.watchdog_thread=threading.Thread(target=self._watchdog, name="crash-ws-watchdog", daemon=True)
            self.watchdog_thread.start()
        if self.thread and self.thread.is_alive():
            return
        self.load()
        self.thread=threading.Thread(target=self._run,name="crash-futures-ws",daemon=True)
        self.thread.start()



def _crash_enqueue_trade(symbol, price, observed_at, trade_id):
    global _CRASH_TRADE_BUFFER_OVERFLOW
    if _CRASH_PAPER_PAUSED:
        return
    with _CRASH_TRADE_BUFFER_LOCK:
        if len(_CRASH_TRADE_BUFFER) == _CRASH_TRADE_BUFFER.maxlen:
            _CRASH_TRADE_BUFFER.clear()
            _CRASH_TRADE_BUFFER_OVERFLOW = True
        _CRASH_TRADE_BUFFER.append((symbol, price, observed_at, trade_id))


def _crash_trade_consumer():
    """Consume WS prints in arrival order without ever blocking socket reception."""
    global _CRASH_TRADE_BUFFER_OVERFLOW
    while True:
        with _CRASH_TRADE_BUFFER_LOCK:
            event = _CRASH_TRADE_BUFFER.popleft() if _CRASH_TRADE_BUFFER else None
            overflow = _CRASH_TRADE_BUFFER_OVERFLOW
            if event is not None:
                _CRASH_TRADE_BUFFER_OVERFLOW = False
        if event is None:
            time.sleep(0.02)
            continue
        try:
            _crash_ws_track_trade(*event, force_gap=overflow)
        except Exception as error:
            log(f"[CRASH TRADE CONSUMER ERR] {type(error).__name__}: {str(error)[:200]}")



def _crash_capacity_virtual_skip(record, reason, planned, target_usdt, tp_pct):
    """Record a capacity-rejected candidate in the EXISTING Crash V2 state.

    Invoked only when live preflight refused a new BUY at a capacity gate;
    it never retries or modifies any real order.
    """
    from crash_capacity_shadow import attach
    with _CRASH_STATE_LOCK:
        state = _CRASH_ACTIVE_STATE
        if state is None:
            log('[CRASH CAPACITY PAPER] state unavailable')
            return
        original = next((r for r in state.get('history', ())
                         if r.get('signal_id') == record.get('signal_id')), None)
        if original is None:
            log('[CRASH CAPACITY PAPER] original V2 record not found')
            return
        stamp = time.time()
        if not attach(original, reason, planned, target_usdt, tp_pct, stamp):
            log(f'[CRASH CAPACITY PAPER] {record.get("symbol")}; ignored duplicate/expired')
            return
        latest = state.get('symbols', {}).get(original.get('symbol'))
        if latest and latest.get('signal_id') == original.get('signal_id'):
            latest.update(original)
        _crash_save_state(state)
        shadow = original['capacity_virtual']
        _crash_append_data({'type': 'capacity_virtual_created',
                            'observed_at': stamp, 'signal_id': original.get('signal_id'),
                            'symbol': original['symbol'], 'reason': reason,
                            'target_usdt': str(target_usdt), 'risk_tp_pct': str(tp_pct),
                            'entry': shadow['entry'], 'tp': shadow['tp'],
                            'tracking_status': shadow['tracking_status']}, stamp)
        log(f'[CRASH CAPACITY PAPER] {original["symbol"]}; reason={reason}; '
            f'entry={shadow["entry"]}; tp={shadow["tp"]}; '
            f'status={shadow["tracking_status"]}; no real BUY')


def _crash_ws_track_trade(symbol, price, observed_at, trade_id, force_gap=False):
    """Advance existing V2 and capacity-only paper tracking independently."""
    with _CRASH_STATE_LOCK:
        state = _CRASH_ACTIVE_STATE
        if state is None:
            return
        from crash_live_v2 import advance_trade
        from crash_capacity_shadow import advance as advance_paper
        changed, paper_changed = [], []
        for record in state["history"]:
            if record.get("symbol") != symbol:
                continue
            primary = (record.get("tracking_model") == "ws_aggtrade_upcross_v3"
                       and record.get("v2_status") == "STRONG_V2"
                       and record.get("tracking_status") in ("WAIT_ENTRY", "OPEN"))
            shadow = record.get("capacity_virtual")
            paper = (isinstance(shadow, dict)
                     and shadow.get("tracking_status") in ("WAIT_ENTRY", "OPEN"))
            if not primary and not paper:
                continue
            transition = None
            paper_transition = None
            if primary:
                if force_gap:
                    record["ws_last_event_at"] = observed_at - 60
                    record["coverage_gaps"] = record.get("coverage_gaps", 0) + 1
                transition = advance_trade(record, price, observed_at, trade_id)
                if transition:
                    changed.append((record, transition))
            if paper:
                paper_transition = advance_paper(record, price, observed_at,
                                                 trade_id, force_gap=force_gap)
                if paper_transition:
                    paper_changed.append((record, paper_transition))
            if transition or paper_transition:
                latest = state["symbols"].get(symbol)
                if latest and latest.get("signal_id") == record.get("signal_id"):
                    latest.update(record)
        if changed or paper_changed:
            _crash_save_state(state)
            for record, transition in changed:
                if transition == 'OPEN':
                    _crash_risk_observe('entry', record)
                _crash_append_data({"type":"ws_trade_transition",
                                    "observed_at":observed_at,
                                    "transition":transition,"record":record}, observed_at)
            for record, transition in paper_changed:
                shadow = record['capacity_virtual']
                _crash_append_data({"type":"capacity_virtual_transition",
                                    "observed_at":observed_at,
                                    "signal_id":record.get("signal_id"),
                                    "symbol":symbol,"transition":transition,
                                    "paper":dict(shadow)}, observed_at)
                log(f'[CRASH CAPACITY PAPER RESULT] {symbol}; '
                    f'reason={shadow.get("reason")}; transition={transition}; '
                    f'max_drawdown_pct={shadow.get("max_adverse_pct", 0):.3f}')


_CRASH_WS_CACHE = CrashBounceWebSocketCache()
_LLM_AUTO_PAPER_UNIVERSE = (0.0, ())  # immutable, first 25 of actual Crash ranking
_CRASH_DAY_TRADER_WS_FEED = None  # Separate WS-only research feed, never orders.
_crash_seed_retry = {}
_crash_seed_attempts = []
_crash_seed_errors = {}


def _crash_write_json(path, data):
    with SAVE_LOCK:
        tmp=path+".tmp"
        with open(tmp,"w",encoding="utf-8") as handle:
            json.dump(data,handle,ensure_ascii=False,allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp,path)


def _crash_cached_candles_valid(rows, now):
    # Closed and timestamp-aligned to the last observed candle, with at most
    # two absent 15m slots. Do not fill gaps with fabricated price/volume.
    try:
        closed = sorted((r for r in rows if len(r) >= 7 and int(r[6]) < now*1000),
                        key=lambda r: int(r[0]))
        if len(closed) < 14:
            return False
        last = closed[-1]
        if not 0 <= now*1000-int(last[6]) <= 1800000:
            return False
        last_open = int(last[0])
        timestamps = {int(r[0]) for r in closed
                      if last_open-15*900000 <= int(r[0]) <= last_open
                      and (last_open-int(r[0])) % 900000 == 0}
        return len(timestamps) >= 14
    except (TypeError, ValueError, IndexError, OverflowError):
        return False


def _crash_data_wait_detail(symbol, rows, now, last_price, tick_size):
    from crash_data_diagnostics import candle_diagnostic
    detail = candle_diagnostic(rows, now, last_price, tick_size)
    until = max(globals().get('_crash_cooldown_until', 0),
                globals().get('_rl_ban_until_ts', 0),
                getattr(getattr(globals().get('_CRASH_NIGHT'), 'broker', None),
                        'cooldown_until', 0))
    if globals().get('CRASH_DATA_FALLBACK_ENABLED', 0):
        collector = globals().get('_CRASH_HISTORY_COLLECTOR')
        return (detail + f'; REST_bekleme_sn={max(0,int(until-now))}; '
                f'veri_yenileme=WS_KAYIT_REST_ARSIV_KUYRUGU; '
                f'kuyruk={len(collector.jobs) if collector else 0}; '
                f'indirme_aralik_bekleme_sn={max(0,int(collector.next_download-now)) if collector else 0}; '
                'bugunun_arsivi_ertesi_gun_yayinlanir')
    attempts = [t for t in globals().get('_crash_seed_attempts', []) if now-t < 3600]
    retry = globals().get('_crash_seed_retry', {}).get(symbol, 0)
    if now < until or BinanceRateLimiter.is_banned():
        wait = 'REST_BEKLEMESI'
        seconds = max(0, int(until-now))
    elif now < retry:
        wait, seconds = 'COIN_TEKRAR_BEKLEMESI', int(retry-now)
    elif len(attempts) >= 24:
        wait, seconds = 'SAATLIK_24_DENEME_SINIRI', max(0, int(min(attempts)+3600-now))
    else:
        wait, seconds = 'AKTIF_BEKLEME_YOK', 0
    return (detail + f'; veri_yenileme={wait}; kalan_sn={seconds}; '
            f'son_saat_deneme={len(attempts)}/24; '
            f'son_indirme_hatasi={globals().get("_crash_seed_errors", {}).get(symbol, "yok")}')


def _crash_get_candles(symbol):
    now=time.time()
    rows=_CRASH_WS_CACHE.candles(symbol)
    if _crash_cached_candles_valid(rows,now):
        return rows
    if globals().get('CRASH_DATA_FALLBACK_ENABLED', 0):
        from crash_data_sources import valid_rows
        path = os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'history_cache', symbol+'.json')
        try:
            with open(path, encoding='utf-8') as handle:
                saved = json.load(handle)
        except (OSError, ValueError):
            saved = []
        end = int(now*1000)//900000*900000
        merged = valid_rows(saved, end-480*900000, end)
        for t, candle in valid_rows(rows, end-480*900000, end).items():
            previous = merged.get(t)
            if (previous is None or len(candle)<=12 or candle[12] not in ('BYBIT_LINEAR','COINBASE_SPOT','OKX_SWAP')
                    or (len(previous)>12 and previous[12]=='BYBIT_LINEAR')):
                merged[t] = candle
        rows = [merged[t] for t in sorted(merged)][-64:]
        if _crash_cached_candles_valid(rows, now):
            _CRASH_WS_CACHE.merge_candles(symbol, rows)
            return rows
        _crash_queue_history({'symbol':symbol, 'signal_id':'warmup:'+symbol}, 'warmup', now)
        log(f'[CRASH DATA QUEUED] {symbol}; WS/cache eksik; arsiv -> Bybit/Coinbase -> Binance REST son care')
        return rows
    if now<_crash_cooldown_until or BinanceRateLimiter.is_banned():
        return rows
    if now<_crash_seed_retry.get(symbol,0):
        return rows
    _crash_seed_attempts[:]=[t for t in _crash_seed_attempts if now-t<3600]
    if len(_crash_seed_attempts)>=24:
        return rows
    _crash_seed_retry[symbol]=now+1800
    _crash_seed_attempts.append(now)
    try:
        seed=_crash_public_get("/fapi/v1/klines",{"symbol":symbol,"interval":"15m","limit":64})
        _CRASH_WS_CACHE.merge_candles(symbol,seed)
        _crash_seed_errors.pop(symbol, None)
        log(f"[CRASH WS SEED] {symbol}: historical candles cached")
    except Exception as error:
        status = getattr(getattr(error, 'response', None), 'status_code', None)
        _crash_seed_errors[symbol] = f'{type(error).__name__},HTTP={status}'
        log(f"[CRASH WS SEED DEFERRED] {symbol}: {_crash_data_wait_detail(symbol, rows, time.time(), '1', '1')}")
    return _CRASH_WS_CACHE.candles(symbol)


def _crash_load_market_cache():
    from crash_policy import supported_symbol
    if not os.path.exists(CRASH_BOUNCE_MARKET_FILE):
        return {},0
    try:
        with open(CRASH_BOUNCE_MARKET_FILE,encoding="utf-8") as handle:
            saved=json.load(handle)
        market=saved["market"]; at=float(saved["updated_at"])
        if not isinstance(market,dict) or time.time()-at>7*86400:
            return {},0
        market = {s:t for s,t in market.items() if supported_symbol(s)}
        for symbol,tick in market.items():
            if not symbol.endswith("USDT") or not Decimal(str(tick)).is_finite() or Decimal(str(tick))<=0:
                raise ValueError("Invalid market cache")
        return market,at
    except Exception:
        log("[CRASH WS MARKET CACHE] invalid/stale metadata; awaiting refresh")
        return {},0



def _crash_structure_onboard():
    """Metadata only; no network, unknown ages stay unknown in the monitor."""
    try:
        with open(CRASH_BOUNCE_MARKET_FILE, encoding='utf-8') as handle:
            return json.load(handle).get('onboard_dates', {})
    except (OSError, ValueError):
        return {}


def _crash_structure_queue(symbol, now, source='structure'):
    """Shared low-priority research warmup, capped at three queued symbols.

    Both StructureAgent and paper-scalp observers may propose missing history.
    Real Crash signal/entry jobs always go first; the existing collector owns
    all archive/REST pacing, cooldown and fallback decisions.
    """
    if source not in ('structure', 'scalp'):
        raise ValueError('INVALID_RESEARCH_WARMUP_SOURCE')
    prefixes = ('structure-warmup:', 'scalp-warmup:')
    with _CRASH_STATE_LOCK:
        collector = globals().get('_CRASH_HISTORY_COLLECTOR')
        if collector is not None:
            with collector.lock:
                jobs = list(collector.jobs.values())
                def research(job):
                    return (job.get('phase') == 'warmup' and
                            str(job.get('signal_id', '')).startswith(prefixes))
                if (sum(research(j) for j in jobs) >= 3
                        or any(j.get('symbol') == symbol and
                               j.get('phase') == 'warmup' for j in jobs)
                        or any(not research(j) and j.get('retry_after', 0) <= now
                               for j in jobs)):
                    return False
        _crash_queue_history({'symbol':symbol,
                              'signal_id':source+'-warmup:'+symbol},
                             'warmup', now)
        return True


def run_crash_bounce_alerts(state, market, now=None, tickers=None, candles_get=None):
    import os  # self-contained for isolated Crash V2 regression harness
    from crash_policy import supported_symbol, TRACKING_SECONDS, prune_active_state
    now = time.time() if now is None else now
    # Expire both paper signals and their active symbol pointers. Real exchange
    # orders are owned by the independent NightExecutor state and untouched.
    if prune_active_state(state, now):
        _crash_save_state(state)
    tickers = _CRASH_WS_CACHE.snapshot(now) if tickers is None else tickers
    candles_get = _crash_get_candles if candles_get is None else candles_get
    if not isinstance(tickers, list):
        raise ValueError("Invalid futures ticker response")
    _crash_apply_filter_migration(state, now)
    _crash_track_results(state, tickers, now)
    _crash_review_pending_v2(state, now)
    _crash_reassess_expired_history(state, now)
    _crash_send_pending(state, now)
    if not tickers:
        log(f"[CRASH WS WAIT] disconnected/warming/no fresh futures ticker data; {_CRASH_WS_CACHE.health(now)}")
        return
    scan_metrics = dict(candles_ok=0, candles_wait=0, candles_partial=0,
                        candidates=0, scan_errors=0)
    # Rank the trading futures universe before applying threshold/cooldown.
    # Do not replace a cooldown coin with a coin outside the configured rank cap.
    ranked = []
    for ticker in tickers:
        if (not isinstance(ticker, dict) or ticker.get("symbol") not in market
                or not supported_symbol(ticker.get("symbol"))):
            continue
        try:
            change = float(ticker["priceChangePercent"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(change):
            ranked.append((change, ticker["symbol"], ticker))
    ranked.sort(key=lambda item: (item[0], item[1]))
    top = ranked[:CRASH_BOUNCE_TOP_LOSERS]
    global _LLM_AUTO_PAPER_UNIVERSE
    _LLM_AUTO_PAPER_UNIVERSE = (now, tuple(sym for _, sym, _ in top[:25]))
    scan_metrics["top_losers"] = CRASH_BOUNCE_TOP_LOSERS
    scan_metrics["ranked_top"] = len(top)
    scan_metrics["threshold_pass"] = sum(change <= -CRASH_BOUNCE_DROP_PCT for change, _, _ in top)
    # Keep entry candidates <24h and unresolved virtual OPEN trades through TP/timeout
    # and after they leave the configured top losers / recover above the -12% threshold.
    from crash_policy import is_active_candidate
    watching = {sym for sym, rec in state["symbols"].items()
                if is_active_candidate(rec, now) and sym in market
                and supported_symbol(sym)}
    selected = list(top)
    selected_symbols = {sym for _, sym, _ in top}
    selected.extend((change, sym, ticker) for change, sym, ticker in ranked
                    if sym in watching and sym not in selected_symbols)
    trade_watching = {r["symbol"] for r in state["history"] if
                      (r.get("tracking_model")=="ws_aggtrade_upcross_v3"
                       and r.get("v2_status")=="STRONG_V2"
                       and r.get("tracking_status") in ("WAIT_ENTRY","OPEN"))
                      or (isinstance(r.get("capacity_virtual"), dict)
                          and r["capacity_virtual"].get("tracking_status") in ("WAIT_ENTRY","OPEN"))}
    # Shadow uses different 24h top-GAINER rank bands, leaving the V2 loser
    # selection and order-watching streams completely unchanged.
    research_symbols = set()
    if os.getenv("SCALP_SHADOW_ENABLED", "1") == "1":
        try:
            from scalp_shadow_week import gainer_groups, open_shadow_symbols
            groups = gainer_groups(tickers, market)
            research_symbols = set(groups["PULLBACK"] + groups["BREAK_BOUNCE"])
            research_symbols.update(open_shadow_symbols(DATA_DIR, now, max_extra=16))
        except Exception as error:
            log(f"[SCALP SHADOW SUBS] skipped: {type(error).__name__}")
    if os.getenv("STRUCTURE_MONITOR_ENABLED", "1") == "1":
        try:
            from structure_agent_monitor import universe
            research_symbols.update(t['symbol'] for t in universe(
                tickers, market, _crash_structure_onboard(), now))
        except Exception as error:
            log(f"[STRUCTURE MONITOR SUBS] skipped: {type(error).__name__}")
    _CRASH_WS_CACHE.reconcile([symbol for change,symbol,ticker in selected][:100],
                              trade_watching, research_symbols=research_symbols)
    _crash_append_data({"type":"scan", "observed_at":now,
        "configuration":{"drop_pct":12,"top_losers":CRASH_BOUNCE_TOP_LOSERS,"scan_seconds":180,"tp_pct":1, "revision_min_drop_pct":2,"watch_hours":150,"tracking_model":"ws_aggtrade_upcross_v3",
                         "signal_filter_version":CRASH_BOUNCE_FILTER_VERSION,"rsi14_lt":25,"ema25_slope_lt":0,"indicators_block_signals":True,"condition_points":0,"v2_only":True,"v2_min_rsi":20,"v2_min_recovery_pct":1,"v2_history_candles":480,
                         "strength_score_version":"continuous_7factor_v1",
                         "strength_score_blocks_signals":False},
        "top20":[{"rank":i+1, "ticker":t,
                   "threshold_pass":c <= -CRASH_BOUNCE_DROP_PCT,
                   "previous_signal_entry":state["symbols"].get(sym,{}).get("entry")}
                  for i,(c,sym,t) in enumerate(top)],
        "market_context":[t for t in tickers if t.get("symbol") in ("BTCUSDT","ETHUSDT")]}, now)
    for rank, (change, symbol, ticker) in enumerate(selected, 1):
        try:
            if not math.isfinite(change):
                continue
            previous = state["symbols"].get(symbol)
            if change > -CRASH_BOUNCE_DROP_PCT and symbol not in watching:
                continue
            # Never overwrite an unacknowledged delivery with another level.
            if previous and not previous.get("sent", False):
                continue
            # Malformed legacy records cannot safely establish a duplicate floor.
            if previous and "entry" not in previous:
                continue
            klines = candles_get(symbol)
            plan = crash_bounce_plan(klines, ticker["lastPrice"], market[symbol], int(now * 1000))
            if plan is None:
                scan_metrics["candles_wait"] += 1
                log(f"[CRASH BOUNCE WAIT] {symbol}: {_crash_data_wait_detail(symbol, klines, now, ticker['lastPrice'], market[symbol])}")
                continue
            scan_metrics["candles_ok"] += 1
            if plan.get("recent_4h_missing", 0):
                scan_metrics["candles_partial"] += 1
                log(f'[CRASH CANDLE TOLERANCE] {symbol}; 4h='
                    f'{plan["recent_4h_observed"]}/16; 1-2 eksik gerçek mum kabul edildi')
            if previous and Decimal(plan["entry"]) > Decimal(str(previous["entry"])) * Decimal("0.98"):
                continue
            features = _crash_features(klines, ticker, now)
            condition_score = _crash_signal_score(features)
            btc_24h = next((t.get("priceChangePercent") for t in tickers
                            if t.get("symbol") == "BTCUSDT"), None)
            from zoneinfo import ZoneInfo
            from datetime import datetime as _crash_datetime
            day = _crash_datetime.fromtimestamp(now, ZoneInfo("Europe/Paris")).date().isoformat()
            number = 1 + sum(1 for r in state["history"] if r.get("symbol") == symbol
                             and r.get("signal_day", _crash_datetime.fromtimestamp(
                                 r["created_at"], ZoneInfo("Europe/Paris")).date().isoformat()) == day)
            record = dict(plan, symbol=symbol, change_24h=change,
                          created_at=now, sent=True, delivery_status="V2_CANDIDATE_CREATED",
                          v2_sent=False, v2_status="PENDING_5D_HISTORY",
                          v2_delivery_phase="CANDIDATE",
                          v2_delivery_status="WAIT_V2", schema_version=9,
                          btc_change_24h=btc_24h,
                          confirmation_enabled=False,
                          condition_score=condition_score,
                          signal_filter_version=CRASH_BOUNCE_FILTER_VERSION, loser_rank=rank if symbol in selected_symbols else None,
                          price_source="BINANCE_FUTURES_WS", signal_day=day,
                          daily_signal_number=number,
                          previous_signal_id=previous.get("signal_id") if previous else None,
                          previous_entry=previous.get("entry") if previous else None,
                          tracking_model="ws_aggtrade_upcross_v3",
                          previous_watch_price=float(ticker["lastPrice"]),
                          features=features)
            _crash_initialize_tracking(record)
            state["symbols"][symbol] = record
            state["history"].append(dict(record))
            state["history"] = [r for r in state["history"]
                                if is_active_candidate(r, now)]
            _crash_save_state(state)
            _crash_append_data({"type":"signal", "observed_at":now, "record":record}, now)
            scan_metrics["candidates"] += 1
            log(f"[CRASH BOUNCE] {symbol} entry={plan['entry']} tp={plan['tp']}")
            _crash_queue_history(record, 'signal', now)
            stored = state["history"][-1]
            stored.update(record)
            _crash_review_candidate(state, stored, now, allow_rest=True)
            # Restore the live trade stream for THIS candidate before checking
            # subsequent losers: long REST scans must not defer this subscription.
            if stored.get("v2_status") == "STRONG_V2":
                trade_watching.add(symbol)
                _CRASH_WS_CACHE.reconcile(
                    [s for _,s,_ in selected][:100], trade_watching)
            _crash_send_pending(state, time.time())
            _crash_save_state(state)
        except Exception as error:
            scan_metrics["scan_errors"] += 1
            log(f"[CRASH BOUNCE ERR] {symbol}: {error}")
            if BinanceRateLimiter.is_banned():
                break
    # New candidates are eligible for live trade events right away.
    trade_watching = {r["symbol"] for r in state["history"] if
                      (r.get("tracking_model")=="ws_aggtrade_upcross_v3"
                       and r.get("v2_status")=="STRONG_V2"
                       and r.get("tracking_status") in ("WAIT_ENTRY","OPEN"))
                      or (isinstance(r.get("capacity_virtual"), dict)
                          and r["capacity_virtual"].get("tracking_status") in ("WAIT_ENTRY","OPEN"))}
    _CRASH_WS_CACHE.reconcile([symbol for change,symbol,ticker in selected][:100],
                              trade_watching)

    monitor = globals().get('_CRASH_HEALTH')
    if monitor:
        monitor.update(scan_completed_at=time.time(), **scan_metrics)
    log(f"[CRASH SCAN COMPLETE] {scan_metrics}")


_CRASH_SHADOW = None
_CRASH_AI = None
_CRASH_DAILY_PROFIT_PAPER = None  # Read-only, isolated; NEVER controls live orders.
_CRASH_REPORT_REQUEST = threading.Event()


def _crash_control_action(action):
    if action.startswith('paper_'):
        # All commands affect only the isolated, read-only paper watcher.
        if os.getenv("DAILY_PROFIT_PAPER_ENABLED", "0") != "1":
            return '⚠️ SANAL günlük kâr izleyicisi Render ayarlarında kapalı.'
        from daily_profit_lock_paper import control as _profit_paper_control
        return _profit_paper_control(action)
    if action == 'report':
        _CRASH_REPORT_REQUEST.set()
        return '✅ Günlük rapor sıraya alındı; özet ve ZIP ayrı gönderilecek.'
    if _CRASH_NIGHT is None:
        return 'Otomatik giriş KAPALI; işlem modülü hazır değil. /rapor kullanılabilir.'
    return _CRASH_NIGHT.request_control(action)


def _crash_start_shadow():
    global _CRASH_SHADOW
    if os.getenv("CRASH_RESEARCH_REST_ENABLED", "1") != "1":
        log("[CRASH DERIVATIVES] PAUSED | nonessential Binance REST disabled; V2 and TP unaffected")
        return
    from crash_derivatives import ShadowCollector
    def blocked():
        broker = getattr(globals().get('_CRASH_NIGHT'), 'broker', None)
        return (time.time() < _crash_cooldown_until or BinanceRateLimiter.is_banned()
                or time.time() < getattr(broker, 'cooldown_until', 0))
    def cached(symbol):
        path = os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'history_cache', symbol+'.json')
        try:
            with open(path, encoding='utf-8') as f:
                rows = json.load(f)
        except (OSError, ValueError):
            rows = []
        return rows + _CRASH_WS_CACHE.candles(symbol)
    _CRASH_SHADOW = ShadowCollector(os.path.join(CRASH_BOUNCE_RESEARCH_DIR,'derivatives'),
        _crash_public_get, blocked, cached, log)
    _CRASH_SHADOW.start()


def _crash_drain_shadow(state):
    import queue
    from crash_derivatives import format_shadow
    if _CRASH_SHADOW is None:
        return
    while True:
        try:
            result = _CRASH_SHADOW.results.get_nowait()
        except queue.Empty:
            break
        record = next((r for r in state['history'] if r.get('signal_id') == result['signal_id']), None)
        if record is None:
            continue
        record['derivatives_shadow'] = result
        try:
            if globals().get('_CRASH_AI') is not None:
                _CRASH_AI.update_derivatives(result)
        except Exception as error:
            log(f'[CRASH AI DATA ERR] {type(error).__name__}')
        _crash_append_data({'type':'derivatives_shadow', **result}, time.time())
        _crash_save_state(state)
        receipt = _crash_telegram_receipt(f"🔬 GÖLGE ANALİZ | {result['symbol']}\nSinyal: {result['signal_id']}\n"+format_shadow(result))
        result['telegram_delivery'] = {k:receipt.get(k) for k in ('ok','error','ambiguous','message_id')}
        _crash_save_state(state)


def _crash_start_ai():
    global _CRASH_AI
    from crash_ai import Analyst
    _CRASH_AI = Analyst(os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'openai'), log)
    _CRASH_AI.start()


def _crash_drain_ai(state):
    import queue
    from crash_ai import format_review
    analyst = globals().get('_CRASH_AI')
    if analyst is None:
        return
    while True:
        try:
            result = analyst.results.get_nowait()
        except queue.Empty:
            break
        record = next((r for r in state['history'] if r.get('signal_id') == result['signal_id']), None)
        if record is None or record.get('ai_review'):
            continue
        # Save before Telegram. Restart cannot trigger duplicate paid evaluation/message.
        record['ai_review'] = result
        _crash_append_data({'type': 'openai_review', **result}, time.time())
        _crash_save_state(state)
        receipt = _crash_telegram_receipt(format_review(result))
        result['telegram_delivery'] = {k: receipt.get(k) for k in ('ok','error','ambiguous','message_id')}
        _crash_save_state(state)



def _crash_one_time_fresh_start(directory, broker, report, *, expected_mount='/data', require_mount=True):
    """Recover the old migration halt once after successful Binance verification.

    An unsuccessful attempt remains read-only and can be retried on the next
    restart after the account is fixed. A completed reset is recorded in state,
    so future deploys cannot clear history or re-arm it again.
    """
    import fcntl
    import json as _json
    import os as _os
    from decimal import Decimal as _Decimal
    from pathlib import Path as _Path
    from shutil import copyfileobj as _copyfileobj
    from datetime import datetime as _datetime, timezone as _timezone
    from crash_manual_tp import tp_coverage

    root = _Path(expected_mount).resolve()
    target_dir = _Path(directory).resolve()
    if (require_mount and not _os.path.ismount(expected_mount)) or not target_dir.is_relative_to(root):
        report('[CRASH ONCE RESET] SKIP: persistent /data not confirmed')
        return False
    path = target_dir / 'crash_night_state.json'
    if not path.is_file():
        report('[CRASH ONCE RESET] SKIP: prior executor state not found')
        return False
    lock_path = _Path(str(path) + '.lock')
    attempt_path = target_dir / '.crash_once_reset_attempt_20261103'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report('[CRASH ONCE RESET] SKIP: executor lock is active')
            return False
        try:
            state = _json.loads(path.read_text(encoding='utf-8'))
            if (not isinstance(state, dict) or
                    not isinstance(state.get('orders'), dict) or
                    not isinstance(state.get('outbox'), list)):
                raise ValueError('INVALID_EXISTING_STATE')
            if state.get('one_time_fresh_start_20261103'):
                return False
            if state.get('halt') != 'STATE_HISTORY_UNVERIFIED':
                return False
            # The prior run may have failed because an exchange BUY was pending.
            # The attempt marker is diagnostic, not a permanent failure latch.
            # Successful migration alone records the permanent completion flag.
            if not attempt_path.exists():
                with attempt_path.open('x', encoding='utf-8') as marker:
                    marker.write('Binance read-only recovery audit started\n')
                    marker.flush()
                    _os.fsync(marker.fileno())
            else:
                report('[CRASH ONCE RESET] RETRY: previous Binance audit did not pass')

            def positive_decimal(value):
                result = _Decimal(str(value))
                if not result.is_finite():
                    raise ValueError('INVALID_BINANCE_NUMBER')
                return result

            def snapshot():
                positions = broker.positions()
                ordinary = broker.open_entry_orders()
                algo = broker.request('GET', '/fapi/v1/openAlgoOrders')
                if any(not isinstance(items, list) or
                       any(not isinstance(item, dict) for item in items)
                       for items in (positions, ordinary, algo)):
                    raise ValueError('INVALID_ACCOUNT_SNAPSHOT')
                active = {}
                for item in positions:
                    amount = positive_decimal(item.get('positionAmt'))
                    if amount == 0:
                        continue
                    symbol = item.get('symbol')
                    side = item.get('positionSide', 'BOTH')
                    if not symbol or side not in ('LONG', 'BOTH') or amount < 0:
                        raise ValueError('OPEN_SHORT_OR_UNKNOWN_POSITION')
                    if (symbol, side) in active:
                        raise ValueError('DUPLICATE_POSITION')
                    active[(symbol, side)] = item
                all_orders = ordinary + algo
                active_symbols = {symbol for symbol, _ in active}
                for order in all_orders:
                    symbol = order.get('symbol')
                    side = order.get('positionSide', 'BOTH')
                    if not symbol or order.get('side') == 'BUY':
                        raise ValueError('OPEN_BUY_ORDER: ' + str(symbol)[:22])
                    reduced_sell = (order.get('side') == 'SELL' and
                        (side == 'LONG' or order.get('reduceOnly') in (True, 'true') or
                         order.get('closePosition') in (True, 'true')))
                    if not reduced_sell:
                        raise ValueError('UNSAFE_PENDING_ORDER: ' + str(symbol)[:22])
                    if symbol in active_symbols and (symbol, side) not in active:
                        raise ValueError('POSITION_SIDE_MISMATCH')
                for (symbol, side), pos in active.items():
                    amount = positive_decimal(pos['positionAmt'])
                    entry = positive_decimal(pos['entryPrice'])
                    if amount <= 0 or entry <= 0:
                        raise ValueError('INVALID_OPEN_POSITION')
                    entries = [o for o in all_orders if o.get('symbol') == symbol]
                    if tp_coverage(entries, symbol, entry, amount, side) != 'full':
                        raise ValueError('OPEN_POSITION_TP_MISSING: ' + symbol[:22])
                keys = tuple(sorted((symbol, side,
                       str(positive_decimal(pos['positionAmt'])),
                       str(positive_decimal(pos['entryPrice'])))
                       for (symbol, side), pos in active.items()))
                order_fields = ('symbol','side','positionSide','clientOrderId',
                    'algoId','status','algoStatus','type','orderType','origQty',
                    'executedQty','quantity','price','stopPrice','triggerPrice',
                    'reduceOnly','closePosition')
                order_keys = tuple(sorted(tuple(str(o.get(k,'')) for k in order_fields)
                                          for o in all_orders))
                return keys, order_keys

            first = snapshot()
            second = snapshot()
            if first != second:
                raise ValueError('ACCOUNT_CHANGED_DURING_AUDIT')
            stamp = _datetime.now(_timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            backup = target_dir / ('crash_night_state.json.pre_once_' + stamp)
            with path.open('rb') as source, backup.open('xb') as dest:
                _copyfileobj(source, dest)
                dest.flush()
                _os.fsync(dest.fileno())
            state['orders'] = {}
            state['outbox'] = []
            state.pop('daily_counter_override', None)
            state.pop('manual_tp', None)
            state.pop('manual_tp_notices', None)
            state.pop('unverified_day', None)
            state['halt'] = None
            state['paused'] = False
            state['one_time_fresh_start_20261103'] = {
                'completed_at_utc': stamp, 'backup': backup.name,
                'verified_open_positions': len(first[0])}
            tmp = target_dir / 'crash_night_state.json.once_tmp'
            with tmp.open('x', encoding='utf-8') as dest:
                _json.dump(state, dest, ensure_ascii=False, allow_nan=False)
                dest.flush()
                _os.fsync(dest.fileno())
            _os.replace(tmp, path)
            dfd = _os.open(str(target_dir), _os.O_RDONLY)
            try:
                _os.fsync(dfd)
            finally:
                _os.close(dfd)
            report('[CRASH ONCE RESET] SUCCESS: previous halt cleared; '
                   'auto entries enabled; old orders backed up; '
                   'Binance active longs verified=' + str(len(first[0])))
            return True
        except Exception as exc:
            # No raw exchange messages, tokens, URLs or signed request data in logs.
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            report('[CRASH ONCE RESET] DENIED: ' + detail[:80])
            return False


def _crash_start_services():
    """Python controls startup defaults; configured-chat commands can toggle new entries."""
    global _CRASH_HEALTH, _CRASH_NIGHT, _CRASH_CONTROL, _CRASH_DAILY_PROFIT_PAPER
    from crash_heartbeat import Heartbeat
    _CRASH_NIGHT = None
    _CRASH_CONTROL = None
    _CRASH_DAILY_PROFIT_PAPER = None
    auto_flag = globals().get('AUTO_TRADING_ENABLED', 0)
    repair_flag = globals().get('MANUAL_TP_REPAIR_ENABLED', 0)
    if auto_flag not in (0, 1) or repair_flag not in (0, 1):
        raise ValueError('TRADE_FLAGS_MUST_BE_ZERO_OR_ONE')
    configured_directory = os.getenv('CRASH_NIGHT_STATE_DIR', '').strip()
    directory = os.path.abspath(configured_directory or os.path.join(DATA_DIR, 'night_execution'))
    trading_status = 'KAPALI (ema.py AUTO_TRADING_ENABLED=0)'
    prior = directory and os.path.exists(os.path.join(directory, 'crash_night_state.json'))
    if auto_flag or repair_flag or prior or (globals().get('BINANCE_KEY') and globals().get('BINANCE_SECRET')):
        try:
            from crash_night import BinanceBroker, NightExecutor, day
            broker = BinanceBroker(BINANCE_KEY, BINANCE_SECRET)
            once_recovery = globals().get('_crash_one_time_fresh_start')
            if callable(once_recovery):
                once_recovery(directory, broker, log)
            executor = NightExecutor(directory, broker,
                _crash_telegram_receipt, log, enabled=bool(auto_flag),
                max_daily=globals().get('AUTO_MAX_DAILY_ENTRIES', 20), manual_tp=bool(repair_flag))
            # Tests and isolated startup contexts may omit the paper handler.
            # Never interrupt real executor startup if optional research is unavailable.
            paper_callback = globals().get('_crash_capacity_virtual_skip')
            if callable(paper_callback):
                executor.capacity_virtual_callback = paper_callback
            executor.alert(f'ℹ️ PYTHON İŞLEM AYARLARI\nOtomatik girişler (Python varsayılanı): {"AÇIK" if auto_flag else "KAPALI"}\n'
                f'Elle açılan long için TP kontrolü/denemesi: {"AÇIK" if repair_flag else "KAPALI"}\n'
                f'24 saat | {executor.position_usdt} USDT pozisyon | 10x | aynı anda en fazla {executor.max_symbols} sembol\n'
                f'Günlük en fazla {executor.max_daily} giriş denemesi. TP +%1; SL yok. Telegram: /otomatik_ac ve /otomatik_kapat.')
            _CRASH_NIGHT = executor
            # Re-arm real entries on every process start when the Python operator flag is ON.
            # Clear only the persisted manual pause; never clear halt, profit-close locks,
            # position/order records or exchange reconciliation safeguards.
            if auto_flag:
                executor.state['paused'] = False
                executor.save()
                executor.armed_at = time.time()
                executor.enabled.set()
            log(f'[CRASH AUTO STARTUP] configured={bool(auto_flag)}; '
                f'paused={executor.state.get("paused")}; enabled={executor.enabled.is_set()}; '
                f'halt={executor.state.get("halt") or "none"}; '
                f'profit_blocked={executor.profit_lock.entries_blocked()}')
            from crash_failure_shadow import NEW_LOWS_4H_BLOCK_COUNT, NEW_LOWS_4H_GATE_VERSION
            log(f"[CRASH DIP ENTRY GATE] version={NEW_LOWS_4H_GATE_VERSION}; "
                f"new_lows_4h>={NEW_LOWS_4H_BLOCK_COUNT} blocked; missing blocked; automatic BUY only")
            executor.public_rest_blocked = lambda: time.time() < _crash_cooldown_until or BinanceRateLimiter.is_banned()
            executor.start()
            # Old duplicate paper monitor retired. The independent
            # daily_profit_lock_paper watcher starts in main(), uses only
            # GET endpoints, and owns the Telegram paper-only settings.
        except Exception as error:
            reasons = {
                'MISSING_BINANCE_CREDENTIALS': 'Binance API anahtarı veya secret boş',
                'INVALID_EXECUTOR_STATE': 'İşlem kayıt dosyası geçersiz',
                'EXECUTOR_STATE_MISSING': 'Önceki işlem kayıt dosyası eksik',
            }
            code = str(error) if str(error) in reasons else type(error).__name__
            reason = reasons.get(code, 'Başlangıç başarısız; veri klasörü erişimini ve kayıt dosyasını kontrol edin')
            trading_status = f'BAŞLATILAMADI | {code}: {reason}'
            log(f'[CRASH NIGHT START ERR] {code}: {reason}')
    if globals().get('BOT_TOKEN') and globals().get('CHAT_ID'):
        try:
            from crash_telegram_control import TelegramControl
            token, chat = globals().get('BOT_TOKEN'), globals().get('CHAT_ID')
            if not token or not chat:
                raise ValueError('TELEGRAM_COUNTER_CREDENTIALS_MISSING')
            _CRASH_CONTROL = TelegramControl(directory, token, chat, os.getenv('TELEGRAM_OWNER_ID'),
                _crash_control_action, _crash_telegram_receipt, log, counter_only=True, require_owner=False, allow_toggle=True)
            _CRASH_CONTROL.start()
        except Exception as error:
            code = str(error) if str(error) in ('TELEGRAM_OWNER_ID_REQUIRED_FOR_GROUP', 'TELEGRAM_COUNTER_CREDENTIALS_MISSING') else type(error).__name__
            log(f'[CRASH COUNTER CONTROL ERR] {code}')
    def health():
        result = dict(_CRASH_WS_CACHE.health(time.time()))
        result['trading'] = _CRASH_NIGHT.summary() if _CRASH_NIGHT else trading_status
        # Read only the persisted live %1 target; never substitute the paper target.
        profit = (_CRASH_NIGHT.state.get('profit_lock_live') or {}) if _CRASH_NIGHT else {}
        result['profit_target_usdt'] = profit.get('target')
        result['profit_reference_usdt'] = profit.get('reference')
        result['profit_phase'] = profit.get('phase', 'NOT_INITIALIZED')
        result['profit_error'] = profit.get('monitor_error')
        result['profit_lock_blocked'] = bool(_CRASH_NIGHT and _CRASH_NIGHT.profit_lock.entries_blocked()) if _CRASH_NIGHT and getattr(_CRASH_NIGHT, 'profit_lock', None) else None
        result['profit_one_off'] = profit.get('one_off_target')
        ai = globals().get('_CRASH_AI')
        result['trading'] += ' | OpenAI: ' + ('AÇIK (yalnız analiz)' if ai and ai.enabled else 'KAPALI/anahtar yok')
        result['trading'] += f' | Manuel TP: {"AÇIK" if _CRASH_NIGHT and _CRASH_NIGHT.manual_tp_enabled else "KAPALI"} | kontrol: Telegram aç/kapat; ema.py başlangıç ayarı | Telegram: {_CRASH_CONTROL.status() if _CRASH_CONTROL else "kapalı/ayarsız"}'
        return result
    def load_health():
        from crash_rest_budget import BUDGET
        return dict(_CRASH_WS_CACHE.health(time.time()),
                    top_losers=CRASH_BOUNCE_TOP_LOSERS, budget=BUDGET.hourly_stats())
    _CRASH_HEALTH = Heartbeat(DATA_DIR, _crash_telegram_receipt, health, log,
                              load_health=load_health)
    _CRASH_HEALTH.start()
    log(f"[CRASH SCAN CONFIG] top_losers={globals().get('CRASH_BOUNCE_TOP_LOSERS')} | hourly Telegram load report enabled")


def _crash_bounce_worker():
    global _CRASH_ACTIVE_STATE, _CRASH_RISK_RESEARCH
    from crash_policy import supported_symbol, prune_active_state, TRACKING_SECONDS
    # Operator disabled risk_v1 shadow strategy on 2026-11-12 to prevent
    # large raw quote JSONL files. Other Crash services, real orders and
    # independent API2 paper tests continue unchanged.
    _CRASH_RISK_RESEARCH = None
    if _CRASH_PAPER_PAUSED:
        log("[CRASH V2 PAPER] PAUSED | scan, signal and virtual tracking off | shared feeds active")
    if not _CRASH_PAPER_PAUSED and os.getenv("CRASH_RISK_V1_ENABLED", "0") == "1":
        try:
            from crash_risk_research import RiskResearch
            import websocket
            _CRASH_RISK_RESEARCH = RiskResearch(
                os.path.join(CRASH_BOUNCE_RESEARCH_DIR, 'risk_v1'), websocket, log)
            _CRASH_RISK_RESEARCH.start()
            log('[CRASH RESEARCH] risk_v1 paper research enabled')
        except Exception as error:
            log(f'[CRASH RESEARCH START ERR] {type(error).__name__}: {str(error)[:200]}')
    else:
        log('[CRASH RESEARCH] risk_v1 DISABLED; no shadow quote JSONL recording')
    state = None
    market, refreshed = _crash_load_market_cache()
    next_metadata = refreshed + 86400 if market else 0
    next_scan = 0
    threading.Thread(target=_crash_trade_consumer,
                     name="crash-trade-consumer",daemon=True).start()
    _CRASH_WS_CACHE.start()
    # Bull Bounce: separate public 5m feed; no broker, no live trading changes.
    if os.getenv("BULL_BOUNCE_PAPER_ENABLED", "1") == "1":
        try:
            from bull_bounce import Observer
            Observer(DATA_DIR, _CRASH_WS_CACHE.snapshot, lambda: dict(market), log).start()
        except Exception as error:
            log("[BULL BOUNCE START ERR] " + type(error).__name__)
    # Independent paper-only LLM-Auto-Trader adaptation, same ticker/candles.
    if os.getenv("LLM_AUTO_PAPER_ENABLED", "1") == "1":
        try:
            from llm_auto_paper import PaperAgent
            PaperAgent(DATA_DIR, lambda: _LLM_AUTO_PAPER_UNIVERSE,
                       _CRASH_WS_CACHE.snapshot, _CRASH_WS_CACHE.candles,
                       _crash_telegram_receipt, log).start()
            log("[LLM AUTO PAPER] ACTIVE | same top 25 | Gemini | NO REAL ORDERS")
        except Exception as error:
            log("[LLM AUTO PAPER START ERR] " + type(error).__name__)
    sheets_publisher = None
    try:
        from crash_sheets_dashboard import DashboardPublisher
        # Existing in-memory, closed 15m WS candles. No REST, no new subscriptions.
        sheets_publisher = DashboardPublisher(DATA_DIR, log, _crash_v2_validate_entry,
                                               _CRASH_WS_CACHE.candles)
    except Exception as error:
        log(f'[CRASH SHEETS SETUP SKIPPED] {type(error).__name__}')
    candle_audit = None
    try:
        from crash_candle_trace import CandleAudit
        candle_audit = CandleAudit(CRASH_BOUNCE_RESEARCH_DIR, log)
    except Exception as error:
        log(f'[CRASH 15M AUDIT SETUP SKIPPED] {type(error).__name__}')
    # Prospective 7-day scalp research: existing CLOSED WS candles only,
    # independent paper outcomes, no REST/orders/new WS subscriptions.
    scalp_shadow = None
    if os.getenv("SCALP_SHADOW_ENABLED", "1") == "1":
        try:
            from scalp_shadow_week import ShadowWeek
            scalp_shadow = ShadowWeek(
                DATA_DIR, log,
                queue_history=lambda symbol, at: _crash_structure_queue(
                    symbol, at, source='scalp'))
            log("[SCALP SHADOW] paper monitor ready; no REST, no trades")
        except Exception as error:
            log(f"[SCALP SHADOW SETUP] skipped: {type(error).__name__}")
    structure_monitor = None
    if os.getenv("STRUCTURE_MONITOR_ENABLED", "1") == "1":
        try:
            from structure_agent_monitor import StructureMonitor
            structure_monitor = StructureMonitor(DATA_DIR, log, _crash_structure_queue)
            # Refresh old metadata once to learn contract ages. The existing
            # metadata gate, cooldown and IP budget remain in force.
            if market and not _crash_structure_onboard():
                next_metadata = 0
            log('[STRUCTURE MONITOR] ready; mode=MONITOR_ONLY; execution=OFF')
        except Exception as error:
            log(f'[STRUCTURE MONITOR SETUP] skipped: {type(error).__name__}')
    try:
        if not _CRASH_PAPER_PAUSED:
            _crash_start_shadow()
    except Exception as error:
        log(f'[CRASH DERIVATIVES START ERR] {type(error).__name__}; V2 continues')
    try:
        if not _CRASH_PAPER_PAUSED:
            _crash_start_ai()
    except Exception as error:
        log(f'[CRASH AI START ERR] {type(error).__name__}; V2 continues')
    # Operator requested AI Top Gainers completely disabled: no worker,
    # no BTC hourly/daily reports, no additional Binance REST load.
    # Historical AI Top Gainers files remain untouched.
    log('[TOP GAINERS] OFF | kullanici istegi; CRASH V2 etkilenmez')
    while True:
        try:
            if state is None:
                state = _crash_load_state()
                with _CRASH_STATE_LOCK:
                    _CRASH_ACTIVE_STATE = None if _CRASH_PAPER_PAUSED else state
                if not _CRASH_PAPER_PAUSED:
                    _crash_apply_filter_migration(state, time.time())
                    state.setdefault("report", {"last_success_at":time.time()-86400})
                    _crash_save_state(state)
            if not _CRASH_PAPER_PAUSED:
                # Old candidates must not keep appearing in snapshots or spawn
                # download work after restarts; this is distinct from real orders.
                with _CRASH_STATE_LOCK:
                    expired = prune_active_state(state, time.time())
                    if expired:
                        _crash_save_state(state)
                        log(f"[CRASH RETENTION] expired={expired}; horizon=24h; exchange_orders_untouched")
                try:
                    _crash_drain_shadow(state)
                    try:
                        _crash_drain_ai(state)
                    except Exception as error:
                        log(f'[CRASH AI DELIVERY ERR] {type(error).__name__}; V2 continues')
                    _crash_daily_report(state, time.time())
                except Exception as error:
                    log(f"[CRASH REPORT ERR] {type(error).__name__}: {error}")
            # Ten-day research-disk sweep is isolated from scanning/trading and
            # never removes live broker state or an undelivered pending report.
            try:
                from crash_disk_retention import cleanup_if_due
                cleanup_if_due(DATA_DIR, time.time(),
                               pending=(state.get("report") or {}).get("pending"), log=log)
            except Exception as error:
                log(f"[CRASH DISK RETENTION ERR] {type(error).__name__}")
            now = time.time()
            # Recover queued downloads after restart; retain original event cutoffs.
            for historical in (() if _CRASH_PAPER_PAUSED else state['history']):
                if (globals().get('_CRASH_SHADOW') is not None and historical.get('v2_sent')
                        and (historical.get('derivatives_shadow') or {}).get('status') == 'PENDING'
                        and now-historical['created_at'] < 86400):
                    try:
                        _CRASH_SHADOW.submit(historical)
                    except Exception as error:
                        log(f'[CRASH DERIVATIVES QUEUE ERR] {type(error).__name__}')
                if historical.get('v2_status') == 'STRONG_V2' and historical.get('tracking_status') == 'WAIT_ENTRY':
                    _crash_risk_observe('watch', historical)
                if 0 <= now - historical['created_at'] < TRACKING_SECONDS:
                    _crash_queue_history(historical, 'signal', historical['created_at'])
                    if historical.get('entered_at'):
                        _crash_queue_history(historical, 'entry', historical['entered_at'])
            if now >= next_metadata:
                next_metadata = now + 3600
                if now >= _crash_cooldown_until and not BinanceRateLimiter.is_banned():
                    try:
                        info = _crash_public_get("/fapi/v1/exchangeInfo")
                        updated = {
                            s["symbol"]: next(f["tickSize"] for f in s["filters"]
                                              if f["filterType"] == "PRICE_FILTER")
                            for s in info["symbols"]
                            if supported_symbol(s.get("symbol"))
                            and s.get("quoteAsset") == "USDT"
                            and s.get("contractType") == "PERPETUAL"
                            and s.get("status") == "TRADING"
                        }
                        if not updated:
                            raise ValueError("Empty futures metadata")
                        onboard_dates = {s['symbol']:s.get('onboardDate')
                                         for s in info['symbols'] if s.get('symbol') in updated}
                        _crash_write_json(CRASH_BOUNCE_MARKET_FILE, {
                            "market":updated,"updated_at":now,"onboard_dates":onboard_dates})
                        market, refreshed = updated, now
                        next_metadata = now + 86400
                    except Exception as error:
                        log(f"[CRASH WS METADATA DEFERRED] {type(error).__name__}")
            if market and now-refreshed>7*86400:
                market = {}
            if _CRASH_PAPER_PAUSED:
                if now >= next_scan:
                    next_scan = now + CRASH_BOUNCE_SCAN_SECONDS
                    _CRASH_WS_CACHE.flush()
            elif now >= next_scan:
                next_scan = now + CRASH_BOUNCE_SCAN_SECONDS
                with _CRASH_STATE_LOCK:
                    if market:
                        run_crash_bounce_alerts(state, market)
                    else:
                        _crash_track_results(state, [], now)
                        log("[CRASH WS WAIT] awaiting validated USDT perpetual metadata")
                    _CRASH_WS_CACHE.flush()
            else:
                with _CRASH_STATE_LOCK:
                    _crash_review_pending_v2(state, now)
                    _crash_reassess_expired_history(state, now)
                    _crash_send_pending(state, now)
        except Exception as error:
            log(f"[CRASH BOUNCE LOOP ERR] {error}")
            next_scan = max(next_scan, time.time()+60)
        # Sheets publishing is read-only, asynchronous, 5-minute and fail-open.
        # It never requests Binance data or modifies execution/trading state.
        if sheets_publisher is not None and state is not None:
            try:
                with _CRASH_STATE_LOCK:
                    sheets_publisher.tick(state, _CRASH_WS_CACHE.snapshot(time.time()),
                                          _CRASH_NIGHT, _CRASH_WS_CACHE.health(time.time()))
            except Exception as error:
                log(f'[CRASH SHEETS SCHEDULE SKIPPED] {type(error).__name__}')
        # Read-only five-minute candle audit; disk I/O runs on its own thread.
        if candle_audit is not None:
            try:
                candle_audit.tick(_CRASH_WS_CACHE.snapshot(time.time()), _CRASH_WS_CACHE)
            except Exception as error:
                log(f'[CRASH 15M AUDIT SCHEDULE ERROR] {type(error).__name__}')
        # Never hold the trading lock or stall the 3-minute V2 scan.
        if scalp_shadow is not None:
            try:
                scalp_shadow.tick(_CRASH_WS_CACHE.snapshot(time.time()),
                                  _CRASH_WS_CACHE.candles, market)
            except Exception as error:
                log(f"[SCALP SHADOW SCHEDULE] skipped: {type(error).__name__}")
        if structure_monitor is not None:
            try:
                structure_monitor.tick(_CRASH_WS_CACHE.snapshot(time.time()),
                                       _CRASH_WS_CACHE.candles, dict(market),
                                       _crash_structure_onboard())
            except Exception as error:
                log(f'[STRUCTURE MONITOR SCHEDULE] skipped: {type(error).__name__}')
        time.sleep(max(1,min(15,next_scan-time.time())))


def start_crash_bounce_alerts():
    threading.Thread(target=_crash_bounce_worker,
                     name="crash-bounce-alerts", daemon=True).start()



# ===================== TELEGRAM HELPERS =====================

def tg_send(t, source=None):
    if CRASH_BOUNCE_ONLY_TELEGRAM and source not in ("CRASH_BOUNCE", "BTC_ST15", "BYBIT_ST25") and not getattr(_TG_COMMAND_CONTEXT, "active", False):
        return False
    if not BOT_TOKEN or not CHAT_ID: return False
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            data={"chat_id":CHAT_ID,"text":t},
            timeout=10
        )
        response.raise_for_status()
        return bool(response.json().get("ok"))
    except Exception:
        return False

def tg_send_file(p, cap):
    if CRASH_BOUNCE_ONLY_TELEGRAM and not getattr(_TG_COMMAND_CONTEXT, "active", False):
        return False
    if not BOT_TOKEN or not CHAT_ID or not os.path.exists(p): return
    try:
        with open(p,"rb") as f:
            requests.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendDocument",
                data={"chat_id":CHAT_ID,"caption":cap},
                files={"document":(os.path.basename(p),f)},
                timeout=30
            )
    except: pass

# ===================== BINANCE CORE & HELPERS =====================

def now_ts_ms(): return int(datetime.now(timezone.utc).timestamp()*1000)
def now_ts_s():  return int(datetime.now(timezone.utc).timestamp())

def parse_iso_to_timestamp(iso_str):
    """Parse ISO 8601 datetime string to Unix timestamp"""
    try:
        dt = datetime.fromisoformat(iso_str.replace('Z', '+00:00'))
        return int(dt.timestamp())
    except (ValueError, AttributeError, TypeError):
        return 0

def _signed_request(m,path,payload):
    q="&".join([f"{k}={payload[k]}" for k in payload])
    sig=hmac.new(BINANCE_SECRET.encode(),q.encode(),hashlib.sha256).hexdigest()
    headers={"X-MBX-APIKEY":BINANCE_KEY}
    url=BINANCE_FAPI+path+"?"+q+"&signature="+sig
    if m=="POST":
        r = requests.post(url,headers=headers,timeout=10)
    elif m=="DELETE":
        r = requests.delete(url,headers=headers,timeout=10)
    else:
        r = requests.get(url,headers=headers,timeout=10)
    if r.status_code!=200:
        raise RuntimeError(f"Binance {r.status_code}: {r.text}")
    return r.json()

def cancel_all_algo_orders(sym):
    """
    Cancel all open algo orders (TAKE_PROFIT_MARKET, STOP_MARKET, etc.) for a symbol.
    This is necessary before closing positions to avoid error -4130.
    
    Returns:
        dict: {"success": bool, "cancelled": int, "failed": int}
    """
    result = {"success": False, "cancelled": 0, "failed": 0}
    
    try:
        # Get all open orders for the symbol
        payload = {
            "symbol": sym,
            "timestamp": now_ts_ms()
        }
        open_orders = _signed_request("GET", "/fapi/v1/openOrders", payload)
        
        # Cancel each algo order
        for order in open_orders:
            order_type = order.get("type")
            # Cancel stop loss and take profit orders
            if order_type in ALGO_ORDER_TYPES:
                try:
                    cancel_payload = {
                        "symbol": sym,
                        "orderId": order["orderId"],
                        "timestamp": now_ts_ms()
                    }
                    _signed_request("DELETE", "/fapi/v1/order", cancel_payload)
                    result["cancelled"] += 1
                except Exception as cancel_err:
                    result["failed"] += 1
                    log(f"[CANCEL ORDER WARN] {sym} orderId={order['orderId']} {cancel_err}")
        
        # Query and cancel algo orders placed via /fapi/v1/algoOrder endpoint
        # These are not returned by /fapi/v1/openOrders and must be queried separately
        try:
            algo_payload = {
                "symbol": sym,
                "timestamp": now_ts_ms()
            }
            open_algo_orders = _signed_request("GET", "/fapi/v1/openAlgoOrders", algo_payload)
            
            # Cancel each algo order using the algo order endpoint
            for algo_order in open_algo_orders:
                try:
                    cancel_algo_payload = {
                        "symbol": sym,
                        "algoId": algo_order["algoId"],
                        "timestamp": now_ts_ms()
                    }
                    _signed_request("DELETE", "/fapi/v1/algoOrder", cancel_algo_payload)
                    result["cancelled"] += 1
                except Exception as cancel_err:
                    result["failed"] += 1
                    log(f"[CANCEL ALGO ORDER WARN] {sym} algoId={algo_order.get('algoId', 'unknown')} {cancel_err}")
        except Exception as algo_err:
            # Graceful degradation if algo order API is unavailable or returns error
            # This ensures regular orders are still cancelled even if algo API fails
            log(f"[CANCEL ALGO ORDERS WARN] {sym} Failed to query/cancel algo orders: {algo_err}")
        
        if result["cancelled"] > 0:
            log(f"[CANCEL ORDERS] {sym} cancelled {result['cancelled']} algo order(s)")
        
        if result["failed"] > 0:
            log(f"[CANCEL ORDERS] {sym} failed to cancel {result['failed']} order(s)")
        
        result["success"] = True
        return result
    except Exception as e:
        log(f"[CANCEL ORDERS ERR] {sym} {e}")
        return result

def get_symbol_filters(sym):
    if sym in PRECISION_CACHE:
        return PRECISION_CACHE[sym]
    try:
        info=requests.get(BINANCE_FAPI+"/fapi/v1/exchangeInfo",timeout=10).json()
        s=next((x for x in info["symbols"] if x["symbol"]==sym),None)
        lot=next((f for f in s["filters"] if f["filterType"]=="LOT_SIZE"),{})
        pricef=next((f for f in s["filters"] if f["filterType"]=="PRICE_FILTER"),{})
        PRECISION_CACHE[sym]={
            "stepSize":float(lot.get("stepSize","0.001")),
            "minQty":float(lot.get("minQty","0.001")),
            "tickSize":float(pricef.get("tickSize","0.01")),
            "minPrice":float(pricef.get("minPrice","0.00000001")),
            "maxPrice":float(pricef.get("maxPrice","100000000"))
        }
    except Exception as e:
        log(f"[PREC WARN]{sym}{e} - Using fallback precision values")
        # Note: stepSize (quantity precision) and tickSize (price precision) intentionally differ
        # stepSize=0.001 allows small BTC quantities, tickSize=0.0001 for finer price precision
        PRECISION_CACHE[sym]={"stepSize":0.001,"minQty":0.001,"tickSize":0.0001,"minPrice":0.00000001,"maxPrice":99999999}
    return PRECISION_CACHE[sym]

def _decimals_from_tick(tick_str):
    try:
        d=Decimal(str(tick_str))
        return max(0,-d.as_tuple().exponent)
    except:
        s=str(tick_str)
        if "." in s: return len(s.split(".")[1])
        return 0

def round_to_tick(sym, price_float):
    f=get_symbol_filters(sym)
    t=Decimal(str(f["tickSize"]))
    p=Decimal(str(price_float))
    if t<=0: return float(p)
    q=(p/t).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    out=(q*t)
    return float(out)

def format_price_by_tick(sym, price_float):
    f=get_symbol_filters(sym)
    dec=_decimals_from_tick(str(f["tickSize"]))
    p_dec=Decimal(str(price_float)).quantize(Decimal(f"1e-{dec}"), rounding=ROUND_HALF_UP)
    if p_dec==Decimal("-0"): p_dec=Decimal("0")
    return f"{float(p_dec):.{dec}f}"

def futures_get_price(sym):
    try:
        r=requests.get(BINANCE_FAPI+"/fapi/v1/ticker/price",
                       params={"symbol":sym},timeout=5)
        if r.status_code!=200:
            log(f"[GET PRICE HTTP] {sym} {r.status_code} {r.text}")
            return None
        j=r.json()
        if "price" not in j:
            log(f"[GET PRICE BAD JSON] {sym} {j}")
            return None
        px=float(j["price"])
        return px if px>0 else None
    except Exception as e:
        log(f"[GET PRICE ERR] {sym} {e}")
        return None

def futures_get_mark_price(sym):
    """Get mark price from Binance Futures premiumIndex endpoint"""
    try:
        r=requests.get(BINANCE_FAPI+"/fapi/v1/premiumIndex",
                       params={"symbol":sym},timeout=5).json()
        return float(r["markPrice"])
    except:
        return None

def futures_get_klines(sym,it,lim):
    try:
        r=requests.get(BINANCE_FAPI+"/fapi/v1/klines",
                       params={"symbol":sym,"interval":it,"limit":lim},
                       timeout=10).json()
        if r and int(r[-1][6])>now_ts_ms():
            r=r[:-1]
        return r
    except:
        return []

# ===================== POWER/TIER (Bilgi amaçlı) =====================

def calc_power(e_now,e_prev,e_prev2,atr_v,price,rsi_val):
    diff=abs(e_now-e_prev)/(atr_v*0.6) if atr_v>0 else 0
    base=55+diff*20+((rsi_val-50)/50)*15+(atr_v/price)*200
    return min(100,max(0,base))

def tier_from_power(p):
    if 65<=p<75: return "REAL","🟩"
    if p>=75: return "ULTRA","🟦"
    if p>=60: return "NORMAL","🟨"
    return None,""

# ===================== GUARDS / HEARTBEAT / REPORT =====================

STATE_DEFAULT={
    "bar_index":0, "last_report":0, "auto_trade_active":False,
    "last_api_check":0, "long_blocked":False, "short_blocked":False,
    "cest_long_blocked":False, "cest_short_blocked":False,
    "bb_long_blocked":False, "bb_short_blocked":False,
    "stoch_rsi_long_blocked":False, "stoch_rsi_short_blocked":False,
    "fib_long_blocked":False, "fib_short_blocked":False,
    "tg_update_offset":0,
    "initial_margin_balance":0.0, "last_profit_check_ts":0,
    "last_hourly_margin_log":0,
    "avg_max_profit":0.0,  # Average of max profits from open positions
    "last_virtual_json_send": 0,  # Timestamp of last virtual trades JSON Telegram send
    "last_pre_signal_context_send": 0,  # Timestamp of last pre-signal context JSON Telegram send
    "last_pre_signal_scan_ts": 0,
    "last_pre_signal_scan_time": "",
    "last_pre_signal_symbol_count": 0,
    "last_pre_signal_error": "NONE",
    "last_pre_signal_total_futures_count": 0,
    "last_pre_signal_after_volume_filter": 0,
    "last_pre_signal_filtered_count": 0,
    "last_pre_signal_24h_volume_qualified": 0,
    "last_pre_signal_projected_volume_qualified": 0,
    "last_pre_signal_generated_count": 0,
    "last_pre_signal_sheet_analyzed_count": 0,
    "last_pre_signal_sheet_visible_symbols": 0,
    "last_pre_signal_sheet_hidden_by_volume": 0,
    "last_pre_signal_healthy_count": 0,
    "last_pre_signal_caution_count": 0,
    "last_pre_signal_high_risk_count": 0,
    "last_pre_signal_warning_ratio": 0.0,
    "last_pre_signal_avg_warning_score": 0.0,
    "last_pre_signal_top_warning_reason": "NONE",
    "last_pre_signal_top_warning_reason_count": 0,
    "last_pre_signal_scan_volume_threshold": PRE_SIGNAL_MIN_24H_QUOTE_VOLUME,
    "last_pre_signal_scan_projected_volume_threshold": PRE_SIGNAL_MIN_PROJECTED_24H_VOLUME,
    "last_pre_signal_sheet_volume_threshold": PRE_SIGNAL_SHEET_MIN_24H_QUOTE_VOLUME,
    "last_pre_signal_sheet_projected_volume_threshold": PRE_SIGNAL_SHEET_MIN_PROJECTED_24H_VOLUME,
    "last_pre_signal_daily_report_date": "",
    "last_pump_watch_report_ts": 0,
    "last_pre_signal_performance_report_date": "",
}
PARAM_DEFAULT={
    "SCALP_TP_PCT":0.006, "SCALP_SL_PCT":0.20, "TRADE_SIZE_USDT":750.0,
    # Per-strategy limits: Each strategy limited to DEFAULT_STRATEGY_POSITION_LIMIT buy/sell independently
    "MAX_MACD_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_MACD_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # MACD strategy limits
    "MAX_FVG_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_FVG_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # FVG strategy limits
    "MAX_EMA_PULLBACK_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_EMA_PULLBACK_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # EMA Pullback strategy limits
    "MAX_CEST_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_CEST_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # CEST strategy limits
    "MAX_ORB_FVG_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_ORB_FVG_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # ORB+FVG strategy limits
    "MAX_NY_REVERSAL_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_NY_REVERSAL_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # NY Reversal strategy limits
    "MAX_ICT_POWER_OF_3_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_ICT_POWER_OF_3_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # ICT Power of 3 strategy limits
    "MAX_FVG_BREAKER_BLOCK_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_FVG_BREAKER_BLOCK_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # FVG Breaker Block strategy limits
    "MAX_REENTRY_4H_5M_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_REENTRY_4H_5M_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # Re-entry strategy limits
    "MAX_FVG_MSS_ENTRY_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_FVG_MSS_ENTRY_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # FVG MSS strategy limits
    "MAX_BB_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_BB_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # Bollinger Bands strategy limits
    "MAX_STOCH_RSI_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_STOCH_RSI_SELL":DEFAULT_STRATEGY_POSITION_LIMIT,  # Stochastic RSI strategy limits
    "MAX_FIB_BUY":DEFAULT_STRATEGY_POSITION_LIMIT, "MAX_FIB_SELL":0,  # Fibonacci retracement: max 3 long, 0 short (LONG only)
    "ANGLE_MIN":0.00002, "FAST_EMA_PERIOD":3, "SLOW_EMA_PERIOD":7,
    "ATR_SPIKE_RATIO":0.03, "SCALP_APPROVE_BARS":0,
    "PROFIT_TARGET_USD":2000.0,
    "MIN_POWER_THRESHOLD":DEFAULT_MIN_POWER_THRESHOLD,  # Minimum power score to execute trades (power scale: ~50-100, higher = stronger signal)
    # Hourly performance analysis thresholds
    "HOURLY_MIN_TRADES": 20,  # Minimum trades to consider an hour for blocking
    "HOURLY_MIN_WIN_RATE": 40.0,  # Minimum win rate % (below this = block)
    "HOURLY_MIN_AVG_PNL": -0.5,  # Minimum average PnL % (below this = block)
    "ENABLE_STOP_LOSS": False  # Stop loss order placement (disabled)
}
PARAM=safe_load(PARAM_FILE,PARAM_DEFAULT)
if not isinstance(PARAM,dict): PARAM=PARAM_DEFAULT
STATE=safe_load(STATE_FILE,STATE_DEFAULT)
for k,v in STATE_DEFAULT.items(): STATE.setdefault(k,v)

# Load positions tracker from file (restores strategy tracking after restart)
REAL_POSITIONS_TRACKER.update(safe_load(POSITIONS_TRACKER_FILE, {}))

# ===================== HOURLY PERFORMANCE TRACKING =====================

def initialize_hourly_stats():
    """Initialize hourly statistics structure"""
    global HOURLY_STATS
    
    if not HOURLY_STATS:
        HOURLY_STATS = {
            "start_date": None,  # Start date for 2-week data collection
            "analysis_active": False,  # Whether to use hourly filtering
            "blocked_hours": [],  # List of hours where trading is blocked
            "hours": {}  # Statistics per hour (0-23)
        }
        
        # Initialize each hour with empty stats
        for hour in range(24):
            HOURLY_STATS["hours"][str(hour)] = {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "total_pnl_pct": 0.0,
                "avg_pnl_pct": 0.0,
                "win_rate": 0.0,
                "strategies": {}  # Per-strategy stats
            }
        
        safe_save(HOURLY_STATS_FILE, HOURLY_STATS)

def update_hourly_stats_from_closed_trade(closed_trade):
    """
    Update hourly statistics when a trade closes.
    
    Args:
        closed_trade: Dict with trade information including open_time, pnl_pct, strategy, etc.
    """
    global HOURLY_STATS
    
    try:
        # Parse open time to get hour (UTC)
        open_time_str = closed_trade.get("open_time")
        if not open_time_str:
            return
        
        # Parse ISO format timestamp
        from datetime import datetime
        open_time = datetime.fromisoformat(open_time_str.replace('Z', '+00:00'))
        hour = str(open_time.hour)  # 0-23
        
        # Get trade metrics
        pnl_pct = closed_trade.get("pnl_pct", 0.0)
        strategy = closed_trade.get("strategy", "UNKNOWN")
        exit_reason = closed_trade.get("exit_reason", "UNKNOWN")
        
        # Determine if win or loss
        is_win = (exit_reason == "TP" or (pnl_pct and pnl_pct > 0))
        
        # Update hour stats
        hour_stats = HOURLY_STATS["hours"][hour]
        hour_stats["total_trades"] += 1
        
        if is_win:
            hour_stats["wins"] += 1
        else:
            hour_stats["losses"] += 1
        
        if pnl_pct:
            hour_stats["total_pnl_pct"] += pnl_pct
            hour_stats["avg_pnl_pct"] = float(hour_stats["total_pnl_pct"]) / float(hour_stats["total_trades"])
        
        # Calculate win rate
        if hour_stats["total_trades"] > 0:
            hour_stats["win_rate"] = (float(hour_stats["wins"]) / float(hour_stats["total_trades"])) * 100
        
        # Update strategy-specific stats for this hour
        if strategy not in hour_stats["strategies"]:
            hour_stats["strategies"][strategy] = {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "total_pnl_pct": 0.0,
                "avg_pnl_pct": 0.0,
                "win_rate": 0.0
            }
        
        strat_stats = hour_stats["strategies"][strategy]
        strat_stats["total_trades"] += 1
        if is_win:
            strat_stats["wins"] += 1
        else:
            strat_stats["losses"] += 1
        
        if pnl_pct:
            strat_stats["total_pnl_pct"] += pnl_pct
            strat_stats["avg_pnl_pct"] = float(strat_stats["total_pnl_pct"]) / float(strat_stats["total_trades"])
        
        if strat_stats["total_trades"] > 0:
            strat_stats["win_rate"] = (float(strat_stats["wins"]) / float(strat_stats["total_trades"])) * 100
        
        # Save updated stats
        safe_save(HOURLY_STATS_FILE, HOURLY_STATS)
        
        log(f"[HOURLY STATS] Updated for hour {hour}: {hour_stats['total_trades']} trades, {hour_stats['win_rate']:.1f}% WR")
        
    except Exception as e:
        log(f"[HOURLY STATS ERR] {e}")

def calculate_avg_max_loss_from_history():
    """
    Calculate the average max loss from all closed trades in history.
    This helps determine appropriate stop loss levels based on actual trading data.
    
    Returns:
        float: Average max loss (as negative dollar amount), or 0.0 if no data
    """
    global REAL_CLOSED
    
    try:
        if not REAL_CLOSED:
            log("[STOP LOSS CALC] No closed trades data available")
            return 0.0
        
        # Collect all max_loss values from closed trades
        max_losses = [trade.get("max_loss", 0.0) for trade in REAL_CLOSED]
        count_with_loss = sum(1 for v in max_losses if v < 0)
        
        if count_with_loss == 0:
            log("[STOP LOSS CALC] No max loss data found in closed trades")
            return 0.0
        
        # Divide by ALL closed trades (including profitable ones with max_loss=0)
        # so the average reflects true per-trade drawdown, not just the worst cases
        avg_max_loss = sum(max_losses) / len(max_losses)
        
        log(f"[STOP LOSS CALC] Analyzed {len(max_losses)} trades ({count_with_loss} with loss) for max loss data")
        log(f"[STOP LOSS CALC] Average max loss: ${avg_max_loss:.2f}")
        
        return avg_max_loss
        
    except Exception as e:
        log(f"[STOP LOSS CALC ERR] {e}")
        return 0.0

def get_recommended_stop_loss(buffer_pct=1.2):
    """
    Calculate recommended stop loss level based on historical average max loss.
    
    Args:
        buffer_pct: Safety margin divisor (default 1.2 = 20% safer than historical avg)
                   Higher values make stop loss less aggressive (closer to 0)
                   Example: If avg_max_loss = -100, buffer_pct = 1.2 gives SL = -83.33
    
    Returns:
        dict: Stop loss recommendation with details
    """
    try:
        # Get average max loss from history
        avg_max_loss = calculate_avg_max_loss_from_history()
        
        # Get current trade size from parameters
        trade_size_usdt = PARAM.get("TRADE_SIZE_USDT", 500.0)
        
        # Calculate recommended stop loss with buffer
        # Since avg_max_loss is negative, we divide by buffer_pct to get a less aggressive SL
        # Example: avg_max_loss = -100, buffer_pct = 1.2 -> recommended = -100/1.2 = -83.33 (safer)
        if avg_max_loss < 0:
            recommended_sl_usd = avg_max_loss / buffer_pct
        else:
            recommended_sl_usd = 0.0
        
        # Calculate as percentage of trade size
        if trade_size_usdt > 0:
            recommended_sl_pct = (abs(recommended_sl_usd) / trade_size_usdt) * 100
        else:
            recommended_sl_pct = 0.0
        
        # Count how many trades were analyzed (total closed trades)
        sample_size = len(REAL_CLOSED)
        
        return {
            "avg_max_loss_usd": avg_max_loss,
            "recommended_sl_usd": recommended_sl_usd,
            "recommended_sl_pct": recommended_sl_pct,
            "trade_size_usdt": trade_size_usdt,
            "buffer_pct": (buffer_pct - 1.0) * 100,  # Convert to percentage for display
            "sample_size": sample_size
        }
        
    except Exception as e:
        log(f"[GET RECOMMENDED SL ERR] {e}")
        return {
            "avg_max_loss_usd": 0.0,
            "recommended_sl_usd": 0.0,
            "recommended_sl_pct": 0.0,
            "trade_size_usdt": 0.0,
            "buffer_pct": 0.0,
            "sample_size": 0
        }

def check_and_activate_hourly_analysis():
    """
    Check if 2 weeks have passed since start_date.
    If yes, activate hourly analysis and block poor-performing hours.
    """
    global HOURLY_STATS
    
    # If analysis is already active, skip
    if HOURLY_STATS.get("analysis_active", False):
        return
    
    # If no start date, set it now
    if not HOURLY_STATS.get("start_date"):
        HOURLY_STATS["start_date"] = now_local_iso()
        safe_save(HOURLY_STATS_FILE, HOURLY_STATS)
        log(f"[HOURLY ANALYSIS] Data collection started. Will activate analysis after 2 weeks.")
        tg_send(f"📊 Hourly performance tracking started!\n"
                f"Collecting data for 2 weeks before activating hour-based filtering.\n"
                f"Start: {HOURLY_STATS['start_date']}")
        return
    
    # Check if 2 weeks have passed
    try:
        from datetime import datetime, timedelta
        start_date = datetime.fromisoformat(HOURLY_STATS["start_date"].replace('Z', '+00:00'))
        now_date = datetime.now(timezone.utc)
        days_passed = (now_date - start_date).days
        
        # Activate after 14 days (2 weeks)
        if days_passed >= 14:
            HOURLY_STATS["analysis_active"] = True
            
            # Calculate which hours to block based on performance
            update_blocked_hours()
            
            safe_save(HOURLY_STATS_FILE, HOURLY_STATS)
            
            log(f"[HOURLY ANALYSIS] Activated after {days_passed} days of data collection")
            tg_send(f"✅ Hourly analysis ACTIVATED!\n"
                    f"Data collection period: {days_passed} days\n"
                    f"Blocked hours: {HOURLY_STATS.get('blocked_hours', [])}\n"
                    f"System will now avoid trading in poor-performing hours.")
        else:
            # Log remaining days (once per day)
            remaining = 14 - days_passed
            log(f"[HOURLY ANALYSIS] Data collection: {days_passed}/14 days. {remaining} days remaining.")
    
    except Exception as e:
        log(f"[HOURLY ANALYSIS CHECK ERR] {e}")

def update_blocked_hours():
    """
    Analyze hourly performance and update blocked hours list.
    Blocks hours with poor performance based on configurable thresholds.
    """
    global HOURLY_STATS
    
    # Get thresholds from PARAM (configurable via Telegram)
    min_trades_threshold = PARAM.get("HOURLY_MIN_TRADES", 20)  # Minimum trades to consider
    min_win_rate_threshold = PARAM.get("HOURLY_MIN_WIN_RATE", 40.0)  # Minimum win rate %
    min_avg_pnl_threshold = PARAM.get("HOURLY_MIN_AVG_PNL", -0.5)  # Minimum average PnL %
    
    blocked_hours = []
    
    for hour in range(24):
        hour_str = str(hour)
        hour_stats = HOURLY_STATS["hours"][hour_str]
        
        total_trades = hour_stats.get("total_trades", 0)
        win_rate = hour_stats.get("win_rate", 0.0)
        avg_pnl = hour_stats.get("avg_pnl_pct", 0.0)
        
        # Only consider hours with enough data
        if total_trades < min_trades_threshold:
            continue
        
        # Block hour if performance is poor
        if win_rate < min_win_rate_threshold or avg_pnl < min_avg_pnl_threshold:
            blocked_hours.append(hour)
            log(f"[HOURLY BLOCK] Hour {hour}: WR={win_rate:.1f}%, AvgPnL={avg_pnl:.2f}% (blocked)")
    
    HOURLY_STATS["blocked_hours"] = blocked_hours
    safe_save(HOURLY_STATS_FILE, HOURLY_STATS)
    
    return blocked_hours

def is_hour_blocked_for_trading():
    """
    Check if current hour is blocked for trading based on performance analysis.
    
    Returns:
        bool: True if current hour is blocked, False otherwise
    """
    # If analysis is not active, don't block any hours
    if not HOURLY_STATS.get("analysis_active", False):
        return False
    
    # Get current UTC hour
    current_hour = get_current_utc_hour()
    
    # Check if current hour is in blocked list
    blocked = current_hour in HOURLY_STATS.get("blocked_hours", [])
    
    if blocked:
        log(f"[HOUR BLOCKED] Trading blocked for hour {current_hour} due to poor performance")
    
    return blocked

def update_directional_limits():
    # Initialize counters for all strategies
    live = {
        "long": {}, "short": {},
        # Strategy-specific counts
        "macd_long_count": 0, "macd_short_count": 0,
        "fvg_long_count": 0, "fvg_short_count": 0,
        "ema_pullback_long_count": 0, "ema_pullback_short_count": 0,
        "cest_long_count": 0, "cest_short_count": 0,
        "orb_fvg_long_count": 0, "orb_fvg_short_count": 0,
        "ny_reversal_long_count": 0, "ny_reversal_short_count": 0,
        "ict_power_of_3_long_count": 0, "ict_power_of_3_short_count": 0,
        "fvg_breaker_block_long_count": 0, "fvg_breaker_block_short_count": 0,
        "reentry_4h_5m_long_count": 0, "reentry_4h_5m_short_count": 0,
        "fvg_mss_entry_long_count": 0, "fvg_mss_entry_short_count": 0,
        "bb_long_count": 0, "bb_short_count": 0,
        "stoch_rsi_long_count": 0, "stoch_rsi_short_count": 0,
        "fib_long_count": 0, "fib_short_count": 0
    }

    # Use local REAL_POSITIONS_TRACKER to count open positions (no Binance API call)
    for sym, pos_info in REAL_POSITIONS_TRACKER.items():
        direction = pos_info.get("direction")
        pos_kind = pos_info.get("kind")

        if direction == "UP":
            live["long"][sym] = 1
            if pos_kind == "MACD":
                live["macd_long_count"] += 1
            elif pos_kind == "FVG":
                live["fvg_long_count"] += 1
            elif pos_kind == "EMA_PULLBACK":
                live["ema_pullback_long_count"] += 1
            elif pos_kind == "CEST":
                live["cest_long_count"] += 1
            elif pos_kind == "ORB_FVG_CONFIRM":
                live["orb_fvg_long_count"] += 1
            elif pos_kind == "NY_REVERSAL":
                live["ny_reversal_long_count"] += 1
            elif pos_kind == "ICT_POWER_OF_3":
                live["ict_power_of_3_long_count"] += 1
            elif pos_kind == "FVG_BREAKER_BLOCK":
                live["fvg_breaker_block_long_count"] += 1
            elif pos_kind == "REENTRY_4H_5M":
                live["reentry_4h_5m_long_count"] += 1
            elif pos_kind == "FVG_MSS_ENTRY":
                live["fvg_mss_entry_long_count"] += 1
            elif pos_kind == "BOLLINGER_BANDS":
                live["bb_long_count"] += 1
            elif pos_kind == "STOCHASTIC_RSI":
                live["stoch_rsi_long_count"] += 1
            elif pos_kind == "FIBONACCI_RETRACEMENT":
                live["fib_long_count"] += 1
        elif direction == "DOWN":
            live["short"][sym] = 1
            if pos_kind == "MACD":
                live["macd_short_count"] += 1
            elif pos_kind == "FVG":
                live["fvg_short_count"] += 1
            elif pos_kind == "EMA_PULLBACK":
                live["ema_pullback_short_count"] += 1
            elif pos_kind == "CEST":
                live["cest_short_count"] += 1
            elif pos_kind == "ORB_FVG_CONFIRM":
                live["orb_fvg_short_count"] += 1
            elif pos_kind == "NY_REVERSAL":
                live["ny_reversal_short_count"] += 1
            elif pos_kind == "ICT_POWER_OF_3":
                live["ict_power_of_3_short_count"] += 1
            elif pos_kind == "FVG_BREAKER_BLOCK":
                live["fvg_breaker_block_short_count"] += 1
            elif pos_kind == "REENTRY_4H_5M":
                live["reentry_4h_5m_short_count"] += 1
            elif pos_kind == "FVG_MSS_ENTRY":
                live["fvg_mss_entry_short_count"] += 1
            elif pos_kind == "BOLLINGER_BANDS":
                live["bb_short_count"] += 1
            elif pos_kind == "STOCHASTIC_RSI":
                live["stoch_rsi_short_count"] += 1
            elif pos_kind == "FIBONACCI_RETRACEMENT":
                live["fib_short_count"] += 1

    # Update blocked states for all strategies
    STATE["macd_long_blocked"] = (live["macd_long_count"] >= PARAM.get("MAX_MACD_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["macd_short_blocked"] = (live["macd_short_count"] >= PARAM.get("MAX_MACD_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["fvg_long_blocked"] = (live["fvg_long_count"] >= PARAM.get("MAX_FVG_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["fvg_short_blocked"] = (live["fvg_short_count"] >= PARAM.get("MAX_FVG_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["ema_pullback_long_blocked"] = (live["ema_pullback_long_count"] >= PARAM.get("MAX_EMA_PULLBACK_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["ema_pullback_short_blocked"] = (live["ema_pullback_short_count"] >= PARAM.get("MAX_EMA_PULLBACK_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["cest_long_blocked"] = (live["cest_long_count"] >= PARAM.get("MAX_CEST_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["cest_short_blocked"] = (live["cest_short_count"] >= PARAM.get("MAX_CEST_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["orb_fvg_long_blocked"] = (live["orb_fvg_long_count"] >= PARAM.get("MAX_ORB_FVG_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["orb_fvg_short_blocked"] = (live["orb_fvg_short_count"] >= PARAM.get("MAX_ORB_FVG_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["ny_reversal_long_blocked"] = (live["ny_reversal_long_count"] >= PARAM.get("MAX_NY_REVERSAL_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["ny_reversal_short_blocked"] = (live["ny_reversal_short_count"] >= PARAM.get("MAX_NY_REVERSAL_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["ict_power_of_3_long_blocked"] = (live["ict_power_of_3_long_count"] >= PARAM.get("MAX_ICT_POWER_OF_3_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["ict_power_of_3_short_blocked"] = (live["ict_power_of_3_short_count"] >= PARAM.get("MAX_ICT_POWER_OF_3_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["fvg_breaker_block_long_blocked"] = (live["fvg_breaker_block_long_count"] >= PARAM.get("MAX_FVG_BREAKER_BLOCK_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["fvg_breaker_block_short_blocked"] = (live["fvg_breaker_block_short_count"] >= PARAM.get("MAX_FVG_BREAKER_BLOCK_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["reentry_4h_5m_long_blocked"] = (live["reentry_4h_5m_long_count"] >= PARAM.get("MAX_REENTRY_4H_5M_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["reentry_4h_5m_short_blocked"] = (live["reentry_4h_5m_short_count"] >= PARAM.get("MAX_REENTRY_4H_5M_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["fvg_mss_entry_long_blocked"] = (live["fvg_mss_entry_long_count"] >= PARAM.get("MAX_FVG_MSS_ENTRY_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["fvg_mss_entry_short_blocked"] = (live["fvg_mss_entry_short_count"] >= PARAM.get("MAX_FVG_MSS_ENTRY_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["bb_long_blocked"] = (live["bb_long_count"] >= PARAM.get("MAX_BB_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["bb_short_blocked"] = (live["bb_short_count"] >= PARAM.get("MAX_BB_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["stoch_rsi_long_blocked"] = (live["stoch_rsi_long_count"] >= PARAM.get("MAX_STOCH_RSI_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["stoch_rsi_short_blocked"] = (live["stoch_rsi_short_count"] >= PARAM.get("MAX_STOCH_RSI_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["fib_long_blocked"] = (live["fib_long_count"] >= PARAM.get("MAX_FIB_BUY", DEFAULT_STRATEGY_POSITION_LIMIT))
    STATE["fib_short_blocked"] = (live["fib_short_count"] >= PARAM.get("MAX_FIB_SELL", DEFAULT_STRATEGY_POSITION_LIMIT))
    
    # Check if all strategies are blocked (no trading possible)
    all_long_blocked = all([
        STATE["macd_long_blocked"], STATE["fvg_long_blocked"], STATE["ema_pullback_long_blocked"],
        STATE["cest_long_blocked"], STATE["orb_fvg_long_blocked"], STATE["ny_reversal_long_blocked"],
        STATE["ict_power_of_3_long_blocked"], STATE["fvg_breaker_block_long_blocked"],
        STATE["reentry_4h_5m_long_blocked"], STATE["fvg_mss_entry_long_blocked"],
        STATE["bb_long_blocked"], STATE["stoch_rsi_long_blocked"], STATE["fib_long_blocked"]
    ])
    all_short_blocked = all([
        STATE["macd_short_blocked"], STATE["fvg_short_blocked"], STATE["ema_pullback_short_blocked"],
        STATE["cest_short_blocked"], STATE["orb_fvg_short_blocked"], STATE["ny_reversal_short_blocked"],
        STATE["ict_power_of_3_short_blocked"], STATE["fvg_breaker_block_short_blocked"],
        STATE["reentry_4h_5m_short_blocked"], STATE["fvg_mss_entry_short_blocked"],
        STATE["bb_short_blocked"], STATE["stoch_rsi_short_blocked"], STATE["fib_short_blocked"]
    ])
    
    STATE["auto_trade_active"] = False
    safe_save(STATE_FILE, STATE)
    return live

# ===================== CASH OUT / PROFIT TARGET =====================

def get_account_balance():
    """Fetch current futures account balance (margin balance)"""
    try:
        acc = _signed_request("GET", "/fapi/v2/account", {"timestamp": now_ts_ms()})
        # Get total margin balance (includes unrealized PnL)
        balance = float(acc.get("totalMarginBalance", 0))
        return balance
    except Exception as e:
        log(f"[GET BALANCE ERR] {e}")
        return None

def get_unrealized_pnl():
    """Get total unrealized PnL from all open positions"""
    try:
        acc = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
        total_pnl = sum(float(p.get("unRealizedProfit", 0)) for p in acc)
        return total_pnl
    except Exception as e:
        log(f"[GET UNREALIZED PNL ERR] {e}")
        return 0.0

def close_all_positions_at_market(exit_reason="PROFIT_TARGET"):
    """
    Close all open positions at market price.
    Args:
        exit_reason: Reason for closing ("PROFIT_TARGET" or "MANUAL_CLOSE")
    Returns tuple: (list of closed position symbols, list of closed position info dicts)
    """
    closed_symbols = []
    closed_positions_info = []
    try:
        # Get all open positions
        acc = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
        
        for p in acc:
            amt = float(p["positionAmt"])
            if amt == 0:  # Skip positions with no amount
                continue
            
            sym = p["symbol"]
            
            # Cancel any existing algo orders (TP/SL) for this symbol first
            # This prevents error -4130: "An open stop or take profit order with GTE and closePosition in the direction is existing."
            cancel_all_algo_orders(sym)
            
            # Determine side and position side
            if amt > 0:  # Long position
                side = "SELL"
                pos_side = "LONG"
            else:  # Short position
                side = "BUY"
                pos_side = "SHORT"
                amt = abs(amt)
            
            # Place take profit order at mark price
            try:
                # Get current mark price
                mark_price = futures_get_mark_price(sym)
                if not mark_price:
                    log(f"[CLOSE ALL SKIP] {sym} - unable to get mark price")
                    continue
                
                # Format stop price according to symbol's tick size
                stop_price_str = format_price_by_tick(sym, mark_price)
                
                # Use TAKE_PROFIT_MARKET with Algo Order API endpoint (required since Dec 2025)
                # This is a market order that triggers when triggerPrice is reached
                payload = {
                    "symbol": sym,
                    "side": side,
                    "type": "TAKE_PROFIT_MARKET",
                    "algoType": "CONDITIONAL",
                    "triggerPrice": stop_price_str,
                    "workingType": "MARK_PRICE",
                    "closePosition": "true",
                    "positionSide": pos_side,
                    "timestamp": now_ts_ms()
                }
                
                try:
                    res = _signed_request("POST", "/fapi/v1/algoOrder", payload)
                    closed_symbols.append(sym)
                    # Store position info for reopening
                    direction = "UP" if pos_side == "LONG" else "DOWN"
                    closed_positions_info.append({
                        "symbol": sym,
                        "direction": direction,
                        "pos_side": pos_side,
                        "amount": amt
                    })
                    log(f"[CLOSE ALL] {sym} {pos_side} closed with TP at mark price {stop_price_str}")
                except Exception as tp_err:
                    err_str = str(tp_err)
                    
                    # Error -2021 "Order would immediately trigger" means price already reached target (favorable)
                    # Use MARKET order to capture best available price immediately
                    if "-2021" in err_str or "would immediately trigger" in err_str.lower():
                        log(f"[CLOSE ALL] {sym} Price already favorable (error -2021), using MARKET order for best execution")
                        
                        # Format quantity according to symbol's lot size requirements
                        amt_formatted = adjust_precision(sym, amt, "qty")
                        
                        # Use MARKET order to close position at best available price
                        # Note: reduceOnly must NOT be sent when positionSide is LONG/SHORT (hedge mode)
                        # as Binance returns error -1106 "Parameter 'reduceonly' sent when not required"
                        market_payload = {
                            "symbol": sym,
                            "side": side,
                            "type": "MARKET",
                            "quantity": f"{amt_formatted}",
                            "positionSide": pos_side,
                            "timestamp": now_ts_ms()
                        }
                        
                        try:
                            market_res = _signed_request("POST", "/fapi/v1/order", market_payload)
                            log(f"[CLOSE ALL] {sym} {pos_side} closed with MARKET order (price already favorable)")
                            closed_symbols.append(sym)
                            direction = "UP" if pos_side == "LONG" else "DOWN"
                            closed_positions_info.append({
                                "symbol": sym,
                                "direction": direction,
                                "pos_side": pos_side,
                                "amount": amt
                            })
                        except Exception as market_err:
                            log(f"[CLOSE ALL ERROR] {sym} MARKET order failed: {market_err}")
                            raise
                    
                    # Error -2022 "ReduceOnly Order is rejected" - retry with plain MARKET order
                    elif "-2022" in err_str or "ReduceOnly" in err_str:
                        log(f"[CLOSE ALL] {sym} ReduceOnly error detected, using MARKET order to close position")
                        
                        # Format quantity according to symbol's lot size requirements
                        amt_formatted = adjust_precision(sym, amt, "qty")
                        
                        # Use MARKET order without reduceOnly (positionSide handles close direction)
                        # Note: reduceOnly must NOT be sent when positionSide is LONG/SHORT (hedge mode)
                        market_payload = {
                            "symbol": sym,
                            "side": side,
                            "type": "MARKET",
                            "quantity": f"{amt_formatted}",
                            "positionSide": pos_side,
                            "timestamp": now_ts_ms()
                        }
                        
                        try:
                            market_res = _signed_request("POST", "/fapi/v1/order", market_payload)
                            log(f"[CLOSE ALL] {sym} {pos_side} closed with MARKET order")
                            closed_symbols.append(sym)
                            direction = "UP" if pos_side == "LONG" else "DOWN"
                            closed_positions_info.append({
                                "symbol": sym,
                                "direction": direction,
                                "pos_side": pos_side,
                                "amount": amt
                            })
                        except Exception as market_err:
                            log(f"[CLOSE ALL ERROR] {sym} MARKET order failed: {market_err}")
                            raise
                    
                    # Error -4130 "An open stop or take profit order with GTE and closePosition in the direction is existing" or
                    # -4509 "Time in Force (TIF) GTE can only be used with open positions"
                    # Use LIMIT order with buffer for safety in case of order conflicts
                    elif "-4130" in err_str or "-4509" in err_str:
                        # Fallback: close position with LIMIT order (IOC) for price protection
                        log(f"[CLOSE ALL] {sym} Order conflict detected (error -4130/-4509), using LIMIT order with IOC. Error: {tp_err}")
                        
                        # Calculate limit price with buffer to avoid slippage losses
                        # For LONG positions (SELL to close): set price slightly lower (acceptable loss)
                        # For SHORT positions (BUY to close): set price slightly higher (acceptable loss)
                        if pos_side == "LONG":
                            # Selling to close LONG: price slightly lower
                            limit_price = mark_price * (1 - LIMIT_ORDER_BUFFER_PCT)
                        else:
                            # Buying to close SHORT: price slightly higher
                            limit_price = mark_price * (1 + LIMIT_ORDER_BUFFER_PCT)
                        
                        # Format price and quantity according to symbol's filters
                        limit_price_str = format_price_by_tick(sym, limit_price)
                        # adjust_precision() formats quantity to match exchange's lot size requirements
                        # This prevents order rejections due to invalid quantity precision
                        amt_formatted = adjust_precision(sym, amt, "qty")
                        
                        # Use LIMIT order with IOC (Immediate or Cancel) for price protection
                        # This ensures execution at limited price or cancellation, preventing hanging orders
                        limit_payload = {
                            "symbol": sym,
                            "side": side,
                            "type": "LIMIT",
                            "timeInForce": "IOC",  # Immediate or Cancel - execute immediately or cancel
                            "quantity": f"{amt_formatted}",
                            "price": limit_price_str,
                            "positionSide": pos_side,
                            "timestamp": now_ts_ms()
                        }
                        
                        try:
                            res = _signed_request("POST", "/fapi/v1/order", limit_payload)
                            
                            # Validate response and check if order was filled completely
                            # IOC orders are automatically cancelled if not immediately filled
                            if not isinstance(res, dict):
                                raise Exception(f"Invalid response from LIMIT order: {res}")
                                
                            filled_qty = float(res.get("executedQty", 0))
                            # Use the formatted amount that was actually sent to the exchange
                            ordered_qty = float(amt_formatted)
                            
                            # Calculate fill percentage for clarity
                            fill_pct = filled_qty / ordered_qty if ordered_qty > 0 else 0
                            
                            if fill_pct < MIN_FILL_THRESHOLD:  # Less than threshold filled
                                log(f"[CLOSE ALL] {sym} LIMIT order only partially filled ({filled_qty}/{ordered_qty}, {fill_pct:.1%}), using MARKET for remainder")
                                
                                # Use MARKET order for remaining quantity to ensure position is fully closed
                                # Calculate remainder based on actual ordered quantity
                                remaining_qty = ordered_qty - filled_qty
                                
                                # Format remaining quantity according to symbol's lot size
                                remaining_qty_formatted = adjust_precision(sym, remaining_qty, "qty")
                                
                                # Check if remaining quantity is significant after precision adjustment
                                remaining_qty_float = float(remaining_qty_formatted)
                                if remaining_qty_float > 0:
                                    # Note: reduceOnly must NOT be sent when positionSide is LONG/SHORT (hedge mode)
                                    # as Binance returns error -1106 "Parameter 'reduceonly' sent when not required"
                                    market_payload = {
                                        "symbol": sym,
                                        "side": side,
                                        "type": "MARKET",
                                        "quantity": f"{remaining_qty_formatted}",
                                        "positionSide": pos_side,
                                        "timestamp": now_ts_ms()
                                    }
                                    try:
                                        market_res = _signed_request("POST", "/fapi/v1/order", market_payload)
                                        log(f"[CLOSE ALL] {sym} {pos_side} closed: {filled_qty} via LIMIT, {remaining_qty_formatted} via MARKET")
                                    except Exception as market_err:
                                        log(f"[CLOSE ALL ERROR] {sym} MARKET fallback failed: {market_err}")
                                        # Position may be partially open - re-raise to prevent marking as closed
                                        raise
                                else:
                                    # Log when remaining quantity is too small to close after precision adjustment
                                    log(f"[CLOSE ALL] {sym} {pos_side} remaining quantity {remaining_qty:.8f} rounded to {remaining_qty_formatted} after precision adjustment, considering fully closed")
                            else:
                                log(f"[CLOSE ALL] {sym} {pos_side} closed with LIMIT order (IOC) at {limit_price_str} ({fill_pct:.1%} filled)")
                            
                            closed_symbols.append(sym)
                            # Store position info for reopening
                            direction = "UP" if pos_side == "LONG" else "DOWN"
                            closed_positions_info.append({
                                "symbol": sym,
                                "direction": direction,
                                "pos_side": pos_side,
                                "amount": amt
                            })
                        except Exception as limit_err:
                            # If LIMIT order completely fails, log error but don't add to closed list
                            log(f"[CLOSE ALL ERROR] {sym} LIMIT order with fallback failed: {limit_err}")
                            # Re-raise to allow outer exception handler to decide
                            raise
                        
                    else:
                        # Re-raise if it's a different error
                        raise
                
                # Note: TRENDLOCK is intentionally NOT removed during cashout
                # This prevents reopening positions for same symbols immediately after cashout
                
                # Log to closed trades with exit reason
                entry_price = safe_float(p.get("entryPrice", 0))
                # Get mark price as exit price
                exit_price = futures_get_mark_price(sym)
                
                # Get position info from tracker if available
                pos_info = REAL_POSITIONS_TRACKER.get(sym, {})
                
                # Calculate PnL percentage
                direction = "UP" if pos_side == "LONG" else "DOWN"
                if exit_price and entry_price > 0:
                    # Use safe_float to prevent ALL type errors (exit_price already needs conversion)
                    exit_price = safe_float(exit_price)
                    if direction == "UP":
                        pnl_pct = ((exit_price / entry_price) - 1) * 100
                    else:
                        pnl_pct = ((entry_price - exit_price) / entry_price) * 100
                else:
                    pnl_pct = None
                
                closed_trade = {
                    "symbol": sym,
                    "direction": direction,
                    "strategy": pos_info.get("kind", "UNKNOWN"),
                    "tag": pos_info.get("tag", ""),
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl_pct": pnl_pct,
                    "power": pos_info.get("power"),
                    "open_time": pos_info.get("open_time"),
                    "close_time": now_local_iso(),
                    "exit_reason": exit_reason,
                    "market_state": pos_info.get("market_state", ""),
                    "closed_by_profit_target": (exit_reason == "PROFIT_TARGET"),
                    "conditions": pos_info.get("conditions", {}),  # 📊 Include strategy condition parameters
                    "max_profit": pos_info.get("max_profit", 0.0),  # Include maximum profit reached
                    "max_loss": pos_info.get("max_loss", 0.0)  # Include maximum loss (minimum unrealized PnL)
                }
                
                REAL_CLOSED.append(closed_trade)
                
                # Update hourly performance statistics
                update_hourly_stats_from_closed_trade(closed_trade)
                
                # Log individual closed trade details (matches check_and_log_real_closed_trades format)
                pnl_log_str = f"{pnl_pct:.2f}" if pnl_pct is not None else "N/A"
                exit_log_str = f"{exit_price}" if exit_price is not None else "N/A"
                max_profit_log_str = f"{pos_info.get('max_profit', 0.0):.2f}"
                max_loss_log_str = f"{pos_info.get('max_loss', 0.0):.2f}"
                log(f"[REAL CLOSED] {sym} {direction} Strategy:{pos_info.get('kind', 'UNKNOWN')} "
                    f"PnL:{pnl_log_str}% Exit:{exit_log_str} MaxProfit:${max_profit_log_str} MaxLoss:${max_loss_log_str} Reason:{exit_reason}")
                
                # Remove from tracker
                REAL_POSITIONS_TRACKER.pop(sym, None)
                
            except Exception as e:
                log(f"[CLOSE ALL ERR] {sym} {e}")
        
        # Save closed trades and tracker
        if closed_symbols:
            safe_save(REAL_CLOSED_FILE, REAL_CLOSED)
            save_positions_tracker()  # Persist tracker changes
        
        return closed_symbols, closed_positions_info
    except Exception as e:
        log(f"[CLOSE ALL POSITIONS ERR] {e}")
        return [], []

def reopen_positions_with_tp(closed_positions_info):
    """
    DEPRECATED: This function is no longer used.
    
    Previously reopened positions after cashout, but this was causing losses
    as it defeated the purpose of cashing out profit and exposed trader to
    immediate new risk at potentially bad entry points.
    
    After cashout, positions are now only opened based on actual trading signals.
    
    Original description:
    Reopen positions at current market prices with take profit orders.
    This was called after cashout to reenter positions with proper TP setup.
    Args:
        closed_positions_info: List of dicts with position info (symbol, direction, pos_side, amount)
    Returns:
        Number of positions successfully reopened
    """
    reopened_count = 0
    
    for pos_info in closed_positions_info:
        sym = pos_info["symbol"]
        direction = pos_info["direction"]
        
        try:
            # Clear TRENDLOCK for this symbol to allow reopening
            if sym in TREND_LOCK:
                TREND_LOCK.pop(sym, None)
                TREND_LOCK_TIME.pop(sym, None)
                log(f"[REOPEN] Cleared TRENDLOCK for {sym}")
            
            # Calculate quantity using the same logic as regular trades
            current_price = futures_get_price(sym)
            if not current_price or current_price <= 0:
                log(f"[REOPEN SKIP] {sym} - unable to get current price")
                continue
            
            qty = calc_order_qty(sym, current_price, PARAM["TRADE_SIZE_USDT"])
            if not qty or qty <= 0:
                log(f"[REOPEN SKIP] {sym} - unable to calculate quantity")
                continue
            
            # Open position at market price
            opened = open_market_position(sym, direction, qty)
            entry_exec = opened.get("entry")
            if entry_exec is None or entry_exec <= 0:
                entry_exec = current_price  # Reuse the previously fetched current price
            if entry_exec is None or entry_exec <= 0:
                log(f"[REOPEN FAIL] {sym} - unable to get entry price")
                continue
            
            # Set take profit order with standard parameters
            tp_ok, tp_usd_used, tp_pct_used = futures_set_tp_only(
                sym, direction, qty, entry_exec, tp_low_usd=1.6, tp_high_usd=2.0
            )
            
            # Set TRENDLOCK for the new position
            TREND_LOCK[sym] = direction
            TREND_LOCK_TIME[sym] = now_ts_s()
            log(f"[TRENDLOCK SET] {sym} {direction}")
            
            # Track the new position
            # Note: power is set to 0.0 for cashout reopens since they're not based on
            # strategy signals but rather maintaining positions after profit realization
            REAL_POSITIONS_TRACKER[sym] = {
                "symbol": sym,
                "direction": direction,
                "entry_price": entry_exec,
                "kind": "CASHOUT_REOPEN",
                "tag": "💰 REOPEN",
                "power": 0.0,  # No power score for cashout reopens (not signal-based)
                "open_time": now_local_iso(),
                "tp_target": tp_usd_used or tp_pct_used,
                "market_state": "",
                "conditions": {},
                "max_profit": 0.0,
                "max_loss": 0.0
            }
            save_positions_tracker()  # Persist tracker to file
            
            # Send notification
            if tp_ok:
                tp_line = (f"TP hedefi:{tp_usd_used:.2f}$" if tp_usd_used is not None
                          else f"TP hedefi:%{(tp_pct_used or 0)*100:.2f}")
                tp_pct_show = (tp_pct_used or (tp_usd_used or 0)/max(PARAM.get('TRADE_SIZE_USDT',500.0),1e-12))*100
                tg_send(f"💰 REOPEN {sym} {direction} qty:{qty}\n"
                       f"Entry:{entry_exec:.12f}\n"
                       f"{tp_line} ({tp_pct_show:.3f}%)\n"
                       f"Reopened after cashout at current price")
            else:
                tg_send(f"💰 REOPEN {sym} {direction} qty:{qty}\n"
                       f"Entry:{entry_exec:.12f}\n"
                       f"TP: YOK (USD/% tarama başarısız)\n"
                       f"Reopened after cashout at current price")
            
            log(f"[REOPEN SUCCESS] {sym} {direction} at {entry_exec}")
            reopened_count += 1
            
        except Exception as e:
            log(f"[REOPEN ERR] {sym} {e}")
    
    return reopened_count

def check_profit_target():
    """
    Check if profit target has been reached.
    If yes, close all positions and reset initial balance.
    Throttled to run max once per 30 seconds.
    """
    global STATE
    
    # Throttle: only check every 120 seconds
    now = now_ts_s()
    if now - STATE.get("last_profit_check_ts", 0) < 120:
        return
    
    STATE["last_profit_check_ts"] = now
    
    # Get initial balance
    initial_balance = STATE.get("initial_margin_balance", 0)
    
    # If no initial balance is set, set it now
    if initial_balance == 0:
        current_balance = get_account_balance()
        if current_balance:
            STATE["initial_margin_balance"] = current_balance
            safe_save(STATE_FILE, STATE)
            log(f"[CASH OUT] Initial margin balance set: ${current_balance:.2f}")
        return
    
    # Get current balance
    current_balance = get_account_balance()
    if not current_balance:
        return
    
    # Calculate profit
    profit = current_balance - initial_balance
    
    # Get profit target
    profit_target = PARAM.get("PROFIT_TARGET_USD", 60.0)
    
    # Check if profit target reached
    if profit >= profit_target:
        log(f"[CASH OUT] Profit target reached! Profit: ${profit:.2f}, Target: ${profit_target:.2f}")
        tg_send(f"💰 CASH OUT - Profit target reached!\n"
                f"Initial Balance: ${initial_balance:.2f}\n"
                f"Current Balance: ${current_balance:.2f}\n"
                f"Profit: ${profit:.2f} (Target: ${profit_target:.2f})\n"
                f"Closing all positions...")
        
        # Close all positions
        closed_symbols, closed_positions_info = close_all_positions_at_market()
        
        if closed_symbols:
            tg_send(f"✅ Closed {len(closed_symbols)} positions: {', '.join(closed_symbols[:10])}")
            log(f"[CASH OUT] Closed {len(closed_symbols)} positions")
        else:
            tg_send(f"ℹ️ No open positions to close")
        
        # Wait for orders to settle
        time.sleep(ORDER_CLOSE_SETTLEMENT_SEC)
        
        # Get new balance after closing all positions
        new_balance = get_account_balance()
        if new_balance:
            STATE["initial_margin_balance"] = new_balance
            safe_save(STATE_FILE, STATE)
            final_profit = new_balance - initial_balance
            tg_send(f"✅ Cash out complete!\n"
                    f"New margin balance: ${new_balance:.2f}\n"
                    f"Realized profit: ${final_profit:.2f}\n"
                    f"All positions closed. New trades will be based on signals.")
            log(f"[CASH OUT] Complete. New balance: ${new_balance:.2f}, Realized: ${final_profit:.2f}")

def get_recent_closed_position_stats(now):
    """
    Calculate statistics about recently closed positions (last hour).
    Returns a formatted string with stats, or empty string if no recent trades.
    """
    if len(REAL_CLOSED) == 0:
        return ""
    
    # Get recent closed trades (last hour)
    recent_closed = [t for t in REAL_CLOSED if t.get("close_time") and 
                    (now - parse_iso_to_timestamp(t["close_time"]) < 3600)]
    
    if len(recent_closed) == 0:
        return ""
    
    # Calculate stats about position targets
    targets_reached = 0
    valid_trades = 0  # Count trades with valid tp_target and pnl_pct
    avg_target_pct = 0
    avg_actual_pnl = 0
    
    for trade in recent_closed:
        tp_target = trade.get("tp_target")
        pnl_pct = trade.get("pnl_pct")
        
        if tp_target is not None and pnl_pct is not None:
            # Convert tp_target to percentage if needed
            try:
                if isinstance(tp_target, (int, float)):
                    target_value = float(tp_target)
                    if 0 < target_value < 1:
                        target_pct = target_value * 100
                    else:
                        target_pct = target_value
                elif isinstance(tp_target, str):
                    target_pct = float(tp_target)
                else:
                    continue  # Skip invalid types
            except (ValueError, TypeError):
                continue  # Skip if conversion fails
            
            valid_trades += 1
            avg_target_pct += target_pct
            avg_actual_pnl += pnl_pct
            
            # Check if target was reached (95% of target counts as reached)
            if pnl_pct >= target_pct * 0.95:
                targets_reached += 1
    
    if valid_trades == 0:
        return ""
    
    avg_target_pct /= valid_trades
    avg_actual_pnl /= valid_trades
    
    return (f"\n━━━━━━━━━━━━━━━━\n"
           f"📍 Recent Closed (1h):\n"
           f"   Total: {len(recent_closed)}\n"
           f"   Targets Reached: {targets_reached}/{valid_trades}\n"
           f"   Avg Target: {avg_target_pct:.2f}%\n"
           f"   Avg PnL: {avg_actual_pnl:.2f}%")

def send_hourly_margin_log():
    """
    Send hourly Telegram log showing how much is left until margin cashout target.
    This runs once per hour to keep users informed of progress.
    Also tracks balance changes history and estimates time to target.
    """
    global STATE, BALANCE_HISTORY
    
    # Check if an hour has passed since last log
    now = now_ts_s()
    last_log = STATE.get("last_hourly_margin_log", 0)
    
    # Hourly check: 3600 seconds = 1 hour
    if now - last_log < 3600:
        return
    
    # Update last log time
    STATE["last_hourly_margin_log"] = now
    safe_save(STATE_FILE, STATE)
    
    try:
        # Get current balance
        current_balance = get_account_balance()
        if not current_balance:
            log("[HOURLY MARGIN LOG] Could not fetch balance")
            return
        
        # Get initial balance
        initial_balance = STATE.get("initial_margin_balance", 0)
        
        # If no initial balance is set, set it now and skip this log
        if initial_balance == 0:
            STATE["initial_margin_balance"] = current_balance
            safe_save(STATE_FILE, STATE)
            log(f"[HOURLY MARGIN LOG] Initial margin balance set: ${current_balance:.2f}")
            return
        
        # Get profit target
        profit_target = PARAM.get("PROFIT_TARGET_USD", 2000.0)
        
        # Calculate current profit
        current_profit = current_balance - initial_balance
        
        # Calculate remaining to target
        remaining = profit_target - current_profit
        
        # Calculate progress percentage
        progress_pct = (current_profit / profit_target * 100) if profit_target > 0 else 0
        
        # Get unrealized PnL
        unrealized_pnl = get_unrealized_pnl()
        
        # Get open positions count and CEST positions
        try:
            acc = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
            open_positions = 0
            cest_long_count = 0
            cest_short_count = 0
            
            for p in acc:
                amt = float(p["positionAmt"])
                if amt != 0:
                    open_positions += 1
                    sym = p["symbol"]
                    
                    # Check if this is a CEST position
                    if sym in REAL_POSITIONS_TRACKER and REAL_POSITIONS_TRACKER[sym].get("kind") == "CEST":
                        if amt > 0:
                            cest_long_count += 1
                        else:
                            cest_short_count += 1
        except:
            open_positions = 0
            cest_long_count = 0
            cest_short_count = 0
        
        # Calculate estimated hours to target based on recent profit rate
        estimated_hours = None
        profit_per_hour = None
        
        if len(BALANCE_HISTORY) > 0 and remaining > 0:
            # Get the last balance record
            last_record = BALANCE_HISTORY[-1]
            last_balance = last_record.get("balance", initial_balance)
            last_timestamp = last_record.get("timestamp", now - 3600)
            
            # Calculate profit change since last record
            balance_change = current_balance - last_balance
            time_elapsed_hours = (now - last_timestamp) / 3600.0
            
            if time_elapsed_hours > 0 and balance_change > 0:
                # Calculate profit per hour
                profit_per_hour = balance_change / time_elapsed_hours
                # Estimate hours to reach target
                estimated_hours = remaining / profit_per_hour
        
        # Get average max profit (updated by main loop's update_max_profit_tracking())
        avg_max_profit = STATE.get("avg_max_profit", 0.0)
        
        # Record this balance change in history
        balance_record = {
            "timestamp": now,
            "time": now_local_iso(),
            "balance": current_balance,
            "initial_balance": initial_balance,
            "current_profit": current_profit,
            "target": profit_target,
            "remaining": remaining,
            "progress_pct": progress_pct,
            "unrealized_pnl": unrealized_pnl,
            "open_positions": open_positions,
            "cest_long_count": cest_long_count,
            "cest_short_count": cest_short_count,
            "profit_per_hour": profit_per_hour,
            "estimated_hours_to_target": estimated_hours,
            "avg_max_profit": avg_max_profit
        }
        
        BALANCE_HISTORY.append(balance_record)
        
        # Keep only last 1000 records to prevent file from growing too large
        if len(BALANCE_HISTORY) > 1000:
            BALANCE_HISTORY[:] = BALANCE_HISTORY[-1000:]
        
        safe_save(BALANCE_HISTORY_FILE, BALANCE_HISTORY)
        
        # Send the hourly log
        if remaining > 0:
            msg = (f"⏰ HOURLY MARGIN UPDATE\n"
                   f"━━━━━━━━━━━━━━━━\n"
                   f"💰 Current Profit: ${current_profit:.2f}\n"
                   f"🎯 Target: ${profit_target:.2f}\n"
                   f"📊 Remaining: ${remaining:.2f}\n"
                   f"📈 Progress: {progress_pct:.1f}%\n"
                   f"💵 Unrealized PnL: ${unrealized_pnl:.2f}\n"
                   f"📌 Open Positions: {open_positions}\n"
                   f"🧩 CEST Long: {cest_long_count}/{PARAM.get('MAX_CEST_BUY', 3)}\n"
                   f"🧩 CEST Short: {cest_short_count}/{PARAM.get('MAX_CEST_SELL', 3)}\n"
                   f"🔝 Avg Max Profit: ${avg_max_profit:.2f}")
            
            # Add position target info when all positions are closed
            if open_positions == 0:
                stats = get_recent_closed_position_stats(now)
                if stats:
                    msg += stats
            
            # Add estimated time to target if available
            if estimated_hours is not None:
                if estimated_hours < 1:
                    minutes = int(estimated_hours * 60)
                    msg += f"\n⏱️ Est. Time to Target: ~{minutes} min"
                else:
                    msg += f"\n⏱️ Est. Time to Target: ~{estimated_hours:.1f} hrs"
            
            msg += f"\n🕐 {now_local_iso()}"
        else:
            # Target already reached (shouldn't normally happen as positions would be closed)
            msg = (f"⏰ HOURLY MARGIN UPDATE\n"
                   f"━━━━━━━━━━━━━━━━\n"
                   f"✅ TARGET REACHED!\n"
                   f"💰 Current Profit: ${current_profit:.2f}\n"
                   f"🎯 Target: ${profit_target:.2f}\n"
                   f"📊 Excess: ${-remaining:.2f}\n"
                   f"💵 Unrealized PnL: ${unrealized_pnl:.2f}\n"
                   f"📌 Open Positions: {open_positions}\n"
                   f"🧩 CEST Long: {cest_long_count}/{PARAM.get('MAX_CEST_BUY', 3)}\n"
                   f"🧩 CEST Short: {cest_short_count}/{PARAM.get('MAX_CEST_SELL', 3)}\n"
                   f"🔝 Avg Max Profit: ${avg_max_profit:.2f}\n"
                   f"🕐 {now_local_iso()}")
            
            # Add position target info when all positions are closed
            if open_positions == 0:
                stats = get_recent_closed_position_stats(now)
                if stats:
                    msg += stats
        
        log(f"[HOURLY MARGIN LOG] Profit: ${current_profit:.2f}, Remaining: ${remaining:.2f}, Est: {estimated_hours:.1f}h" if estimated_hours else f"[HOURLY MARGIN LOG] Profit: ${current_profit:.2f}, Remaining: ${remaining:.2f}")
        
    except Exception as e:
        log(f"[HOURLY MARGIN LOG ERR] {e}")

def heartbeat_and_status_check(_snapshot):
    now=time.time()
    if now-STATE.get("last_api_check",0)<600:
        return
    STATE["last_api_check"]=now
    safe_save(STATE_FILE,STATE)
    try:
        st=requests.get(BINANCE_FAPI+"/fapi/v1/time",timeout=5).json()["serverTime"]
        drift=abs(now_ts_ms()-st)
        ping_ok=requests.get(BINANCE_FAPI+"/fapi/v1/ping",timeout=5).status_code==200
        key_ok=True
        try: _=_signed_request("GET","/fapi/v2/account",{"timestamp":now_ts_ms()})
        except: key_ok=False
        hb = (f"✅ HEARTBEAT drift={int(drift)}ms ping={ping_ok} key={key_ok}"
              if ping_ok and key_ok and drift<1500 else
              f"⚠️ HEARTBEAT ping={ping_ok} key={key_ok} drift={int(drift)}")
        log(hb)
    except Exception as e:
        log(f"[HBERR]{e}")

    msg=(f"📊 STATUS bar:{STATE.get('bar_index',0)} "
         f"auto:{'✅' if STATE.get('auto_trade_active',True) else '🟥'}\n"
         f"long_blocked:{STATE.get('long_blocked')} short_blocked:{STATE.get('short_blocked')}\n"
         f"cest_long_blocked:{STATE.get('cest_long_blocked')} cest_short_blocked:{STATE.get('cest_short_blocked')}")
    log(msg)

def ai_log_signal(sig):
    AI_SIGNALS.append({
        "time":now_local_iso(),"symbol":sig["symbol"],"dir":sig["dir"],"tier":sig.get("tier",""),
        "chg24h":sig.get("chg24h"),"power":sig["power"],"rsi":sig.get("rsi"),"atr":sig.get("atr"),
        "tp":sig["tp"],"sl":sig["sl"],"entry":sig["entry"],"born_bar":sig.get("born_bar"),
        "early":bool(sig.get("early",False)),"kind":sig.get("kind",""),"tag":sig.get("tag",""),
        "market_state":sig.get("market_state","")
    })
    safe_save(AI_SIGNALS_FILE,AI_SIGNALS)

def ai_update_analysis_snapshot():
    snapshot={
        "time":now_local_iso(),
        "ultra_signals_total": sum(1 for x in AI_SIGNALS if x.get("tier")=="ULTRA"),
        "real_signals_total":  sum(1 for x in AI_SIGNALS if x.get("tier")=="REAL"),
        "normal_signals_total":sum(1 for x in AI_SIGNALS if x.get("tier")=="NORMAL"),
        # EARLY strategy removed
        # KIVANC_CONFIRM removed per user request
        "utstc_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="UTSTC"),
        "macd_signals_total":  sum(1 for x in AI_SIGNALS if x.get("kind")=="MACD"),
        "fvg_signals_total":   sum(1 for x in AI_SIGNALS if x.get("kind")=="FVG"),
        "pullback_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="EMA_PULLBACK"),
        "cest_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="CEST"),
        # Session-based strategies tracking
        "orb_fvg_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="ORB_FVG_CONFIRM"),
        "london_bo_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="LONDON_BREAKOUT"),
        "ny_reversal_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="NY_REVERSAL"),
        "ict_p3_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="ICT_POWER_OF_3"),
        "asian_bo_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="ASIAN_RANGE_BREAKOUT"),
        "fvg_breaker_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="FVG_BREAKER_BLOCK"),
        # New high-quality strategies tracking
        "reentry_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="REENTRY_4H_5M"),
        "fvg_mss_signals_total": sum(1 for x in AI_SIGNALS if x.get("kind")=="FVG_MSS_ENTRY")
    }
    AI_ANALYSIS.append(snapshot); safe_save(AI_ANALYSIS_FILE,AI_ANALYSIS)

def auto_report_if_due():
    global AI_SIGNALS, AI_ANALYSIS, AI_RL, REAL_CLOSED
    now_now=time.time()
    if now_now-STATE.get("last_report",0) < 14400:
        return
    ai_update_analysis_snapshot()
    for fpath in [AI_SIGNALS_FILE,AI_ANALYSIS_FILE,AI_RL_FILE,REAL_CLOSED_FILE,PARAM_FILE,STATE_FILE]:
        try:
            if os.path.exists(fpath) and os.path.getsize(fpath)>10*1024*1024:
                # Archive the current file with a timestamp and start a fresh one
                ts=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                base,ext=os.path.splitext(fpath)
                archive_path=f"{base}_archive_{ts}{ext}"
                os.rename(fpath, archive_path)
                log(f"[AUTO REPORT] {os.path.basename(fpath)} exceeded 10MB — archived as {os.path.basename(archive_path)}")
                # tg_send_file(archive_path, f"📦 Archive {os.path.basename(archive_path)}")
                # Reset the corresponding in-memory list so the new file starts fresh
                if fpath==AI_SIGNALS_FILE: AI_SIGNALS=[]
                elif fpath==AI_ANALYSIS_FILE: AI_ANALYSIS=[]
                elif fpath==AI_RL_FILE: AI_RL=[]
                elif fpath==REAL_CLOSED_FILE: REAL_CLOSED=[]
                continue  # Skip sending backup of the (now-archived) file
        except Exception as e: log(f"[AUTO REPORT ARCHIVE ERR] {fpath}: {e}")
        # tg_send_file(fpath, f"📊 AutoBackup {os.path.basename(fpath)}")
    tg_send("🕐 4 saatlik yedek gönderildi.")
    # Send virtual entry / breakout stats summary
    try:
        stats = analyze_virtual_trades()
        if stats.get("total", 0) > 0:
            tg_send(
                f"📊 Breakout Tracker — 4h Rapor\n"
                f"━━━━━━━━━━━━━━━━\n"
                f"Total: {stats['total']}\n"
                f"TP Closed: {stats.get('closed_count')}\n"
                f"Resolved: {stats.get('resolved_count')}\n"
                f"Open: {stats.get('open_count')}\n"
                f"Waiting Entry: {stats.get('waiting_count')}\n"
                f"TP Success: %{stats.get('tp_success_rate')}\n"
                f"Avg Close Min: {stats.get('avg_close_minutes')}\n"
                f"TP avg vol_ratio: {stats.get('tp_avg_volume_ratio')}\n"
                f"TP avg body_ratio: {stats.get('tp_avg_body_ratio')}\n"
                f"Open avg vol_ratio: {stats.get('open_avg_volume_ratio')}\n"
                f"Missed avg body_ratio: {stats.get('missed_avg_body_ratio')}\n"
                f"Labels: {stats.get('label_counts')}\n"
                f"Best Confidence: {stats.get('best_confidence_min')}\n"
                f"Decision: {stats.get('recommendation')}"
            )
    except Exception as _vs_err:
        log(f"[AUTO REPORT VIRTUAL STATS ERR] {_vs_err}")
    STATE["last_report"]=now_now; safe_save(STATE_FILE,STATE)


VIRTUAL_JSON_SEND_INTERVAL = 43200  # 12 hours
PRE_SIGNAL_JSON_SEND_INTERVAL = 43200  # 12 hours

def send_virtual_json_if_due():
    """Send the virtual trades JSON file to Telegram every 12 hours."""
    now_now = time.time()
    if now_now - STATE.get("last_virtual_json_send", 0) < VIRTUAL_JSON_SEND_INTERVAL:
        return
    try:
        if os.path.exists(VIRTUAL_FILE) and os.path.getsize(VIRTUAL_FILE) > 5:
            tg_send_file(
                VIRTUAL_FILE,
                f"🤖 Virtual Trades JSON — 12h rapor\n"
                f"time: {now_local_iso()}\n"
                f"Bu dosyayı yapay zekaya atarak en iyi işlemleri analiz edebilirsiniz."
            )
            log("[VIRTUAL JSON SEND] virtual_entry_trades.json Telegram'a gönderildi")
        else:
            log("[VIRTUAL JSON SEND] Dosya mevcut değil veya boş, atlandı")
    except Exception as e:
        log(f"[VIRTUAL JSON SEND ERR] {e}")
    STATE["last_virtual_json_send"] = now_now
    safe_save(STATE_FILE, STATE)


def send_pre_signal_context_if_due():
    """Send pre-signal context JSON to Telegram every 12 hours."""
    now_now = time.time()
    if now_now - STATE.get("last_pre_signal_context_send", 0) < PRE_SIGNAL_JSON_SEND_INTERVAL:
        return
    try:
        if os.path.exists(PRE_SIGNAL_CONTEXT_FILE) and os.path.getsize(PRE_SIGNAL_CONTEXT_FILE) > 5:
            interval_hours = int(PRE_SIGNAL_JSON_SEND_INTERVAL / 3600)
            tg_send_file(
                PRE_SIGNAL_CONTEXT_FILE,
                f"🧠 Pre-signal context JSON — {interval_hours}h rapor\n"
                f"time: {now_local_iso()}\n"
                f"Mode: LOG_ONLY={PRE_SIGNAL_CONTEXT_LOG_ONLY}"
            )
            log("[PRE SIGNAL JSON SEND] pre_signal_context.json Telegram'a gönderildi")
        else:
            log("[PRE SIGNAL JSON SEND] Dosya mevcut değil veya boş, atlandı")
    except Exception as e:
        log(f"[PRE SIGNAL JSON SEND ERR] {e}")
    STATE["last_pre_signal_context_send"] = now_now
    safe_save(STATE_FILE, STATE)


# ===================== TELEGRAM KOMUTLARI =====================

def _tg_get_updates():
    if not BOT_TOKEN: return []
    try:
        url=f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates"
        params={"timeout":0,"offset":STATE.get("tg_update_offset",0)}
        r=requests.get(url,params=params,timeout=10).json()
        return r.get("result",[])
    except: return []

def _tg_set_offset(new_off):
    STATE["tg_update_offset"]=new_off
    safe_save(STATE_FILE,STATE)

def _cmd_status():
    live=update_directional_limits()
    
    # Calculate strategy-specific position counts and distances to TP
    try:
        acc = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
        
        # Count positions by strategy
        strategy_counts = {}
        tp_distances = []
        total_unrealized_pnl = 0.0
        
        for p in acc:
            amt = float(p["positionAmt"])
            if amt == 0:
                continue
            
            sym = p["symbol"]
            entry_price = float(p.get("entryPrice", 0))
            mark_price = float(p.get("markPrice", 0))
            unrealized_pnl = float(p.get("unRealizedProfit", 0))
            total_unrealized_pnl += unrealized_pnl
            
            # Get strategy info from tracker
            pos_info = REAL_POSITIONS_TRACKER.get(sym, {})
            strategy = pos_info.get("kind", "UNKNOWN")
            direction = "LONG" if amt > 0 else "SHORT"
            
            # Count by strategy
            strategy_key = f"{strategy}_{direction}"
            strategy_counts[strategy_key] = strategy_counts.get(strategy_key, 0) + 1
            
            # Calculate distance to TP if we have target info
            tp_target = pos_info.get("tp_target")
            if tp_target and entry_price > 0 and mark_price > 0:
                # Calculate current PnL%
                if direction == "LONG":
                    current_pnl_pct = ((mark_price / entry_price) - 1) * 100
                else:
                    current_pnl_pct = ((entry_price - mark_price) / entry_price) * 100
                
                # If tp_target is a percentage
                if isinstance(tp_target, float) and 0 < tp_target < 1:
                    tp_pct = tp_target * 100
                    distance_pct = tp_pct - current_pnl_pct
                else:
                    # tp_target is in USD, estimate percentage
                    trade_size = PARAM.get("TRADE_SIZE_USDT", 500.0)
                    tp_pct = (tp_target / trade_size) * 100
                    distance_pct = tp_pct - current_pnl_pct
                
                tp_distances.append({
                    "symbol": sym,
                    "strategy": strategy,
                    "direction": direction,
                    "current_pnl": current_pnl_pct,
                    "tp_target": tp_pct,
                    "distance": distance_pct
                })
        
        # Build strategy breakdown message
        strategy_msg = "\n━━━━━ STRATEGY BREAKDOWN ━━━━━\n"
        for strat_key, count in sorted(strategy_counts.items()):
            strategy_msg += f"{strat_key}: {count}\n"
        
        # Add top 5 closest to TP
        if tp_distances:
            tp_distances.sort(key=lambda x: x["distance"])
            strategy_msg += "\n━━━ CLOSEST TO TP (Top 5) ━━━\n"
            for i, td in enumerate(tp_distances[:5]):
                strategy_msg += (f"{i+1}. {td['symbol']} ({td['strategy']} {td['direction']})\n"
                               f"   Current: {td['current_pnl']:.2f}%, Target: {td['tp_target']:.2f}%\n"
                               f"   Distance: {td['distance']:.2f}%\n")
        
        # Check hourly analysis status
        hourly_msg = "\n━━━━━ HOURLY ANALYSIS ━━━━━\n"
        if HOURLY_STATS.get("analysis_active", False):
            blocked_hours = HOURLY_STATS.get("blocked_hours", [])
            current_hour = get_current_utc_hour()
            hourly_msg += f"✅ Active (Current hour: {current_hour} UTC)\n"
            if blocked_hours:
                hourly_msg += f"🚫 Blocked hours: {blocked_hours}\n"
            else:
                hourly_msg += "✅ No hours blocked\n"
        else:
            start_date = HOURLY_STATS.get("start_date")
            if start_date:
                from datetime import datetime
                start_dt = datetime.fromisoformat(start_date.replace('Z', '+00:00'))
                now_dt = datetime.now(timezone.utc)
                days_passed = (now_dt - start_dt).days
                remaining = max(0, 14 - days_passed)
                hourly_msg += f"📊 Collecting data: {days_passed}/14 days\n"
                hourly_msg += f"⏳ {remaining} days until activation\n"
            else:
                hourly_msg += "⏳ Not started\n"
        
    except Exception as e:
        strategy_msg = f"\n⚠️ Error getting strategy breakdown: {e}\n"
        hourly_msg = ""
    
    tg_send(
        f"📊 STATUS bar:{STATE.get('bar_index')} "
        f"auto:{'✅' if STATE.get('auto_trade_active',True) else '🟥'}\n"
        f"━━━━━━━━━━━━━━━━\n"
        f"Closed trades:{len(REAL_CLOSED)}\n"
        f"Unrealized PnL: ${total_unrealized_pnl:.2f}"
        f"{strategy_msg}"
        f"{hourly_msg}"
    )

def _cmd_report():
    ai_update_analysis_snapshot()
    tg_send_file(AI_SIGNALS_FILE,"📄 ai_signals.json")
    tg_send_file(AI_ANALYSIS_FILE,"📄 ai_analysis.json")
    tg_send_file(AI_RL_FILE,"📄 ai_rl_log.json")
    tg_send_file(REAL_CLOSED_FILE,"📄 real_closed.json")

def _cmd_set(args):
    try:
        key=args[0]; val=" ".join(args[1:])
        if val.lower() in ("true","false"):
            v = (val.lower()=="true")
        else:
            try:
                v=float(val)
                if v.is_integer(): v=int(v)
            except:
                v=val
        PARAM[key]=v
        safe_save(PARAM_FILE,PARAM)
        tg_send(f"✅ /set {key} = {v}")
    except Exception as e:
        tg_send(f"❌ /set hata: {e}")

def _cmd_export():
    files = [
        PARAM_FILE, STATE_FILE, AI_SIGNALS_FILE, AI_ANALYSIS_FILE, 
        AI_RL_FILE, REAL_CLOSED_FILE, LOG_FILE, PRE_SIGNALS_FILE, 
        OPEN_PRE_SIGNALS_FILE, CLOSED_PRE_SIGNALS_FILE, 
        OPEN_POSITIONS_JSON_FILE, PRE_SIGNAL_CONTEXT_FILE,
        PUMP_WATCH_FILE, PUMP_WATCH_DAILY_SUMMARY_FILE  # <-- PUMP DOSYALARI EKLENDİ
    ]
    for fpath in files:
        if os.path.exists(fpath):
            tg_send_file(fpath, f"📦 {os.path.basename(fpath)}")

def _cmd_balance():
    """Show current balance and unrealized profit"""
    try:
        current_balance = get_account_balance()
        if not current_balance:
            tg_send("❌ Could not fetch balance")
            return
        
        initial_balance = STATE.get("initial_margin_balance", 0)
        if initial_balance == 0:
            STATE["initial_margin_balance"] = current_balance
            safe_save(STATE_FILE, STATE)
            initial_balance = current_balance
        
        unrealized_pnl = get_unrealized_pnl()
        profit = current_balance - initial_balance
        profit_target = PARAM.get("PROFIT_TARGET_USD", 60.0)
        
        # Get open positions count
        try:
            acc = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
            open_positions = sum(1 for p in acc if float(p["positionAmt"]) != 0)
        except:
            open_positions = 0
        
        msg = (f"💰 BALANCE STATUS\n"
               f"━━━━━━━━━━━━━━━━\n"
               f"Initial Balance: ${initial_balance:.2f}\n"
               f"Current Balance: ${current_balance:.2f}\n"
               f"Unrealized PnL: ${unrealized_pnl:.2f}\n"
               f"Profit: ${profit:.2f}\n"
               f"Target: ${profit_target:.2f}\n"
               f"Progress: {(profit/profit_target*100):.1f}%\n"
               f"Open Positions: {open_positions}")
        
        tg_send(msg)
    except Exception as e:
        tg_send(f"❌ /balance error: {e}")

def _cmd_settarget(args):
    """Set new profit target"""
    try:
        if not args:
            tg_send("❌ Usage: /settarget <amount>\nExample: /settarget 100")
            return
        
        new_target = float(args[0])
        if new_target <= 0:
            tg_send("❌ Target must be positive")
            return
        
        PARAM["PROFIT_TARGET_USD"] = new_target
        safe_save(PARAM_FILE, PARAM)
        tg_send(f"✅ Profit target set to ${new_target:.2f}")
        log(f"[SETTARGET] Profit target changed to ${new_target:.2f}")
    except Exception as e:
        tg_send(f"❌ /settarget error: {e}")

def _cmd_resettarget():
    """Reset margin balance to current value"""
    try:
        current_balance = get_account_balance()
        if not current_balance:
            tg_send("❌ Could not fetch balance")
            return
        
        old_balance = STATE.get("initial_margin_balance", 0)
        STATE["initial_margin_balance"] = current_balance
        safe_save(STATE_FILE, STATE)
        
        tg_send(f"✅ Margin balance reset\n"
                f"Old: ${old_balance:.2f}\n"
                f"New: ${current_balance:.2f}")
        log(f"[RESETTARGET] Margin balance reset from ${old_balance:.2f} to ${current_balance:.2f}")
    except Exception as e:
        tg_send(f"❌ /resettarget error: {e}")

def _cmd_closeall():
    """Manually close all open positions"""
    try:
        # Get open positions count first
        acc = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
        open_count = sum(1 for p in acc if float(p["positionAmt"]) != 0)
        
        if open_count == 0:
            tg_send("ℹ️ No open positions to close")
            return
        
        tg_send(f"🔄 Closing {open_count} open positions at market price...")
        
        closed_symbols, _ = close_all_positions_at_market(exit_reason="MANUAL_CLOSE")
        
        if closed_symbols:
            tg_send(f"✅ Closed {len(closed_symbols)} positions: {', '.join(closed_symbols[:10])}")
            if len(closed_symbols) > 10:
                tg_send(f"... and {len(closed_symbols) - 10} more")
            log(f"[CLOSEALL] Manually closed {len(closed_symbols)} positions")
        else:
            tg_send("❌ Failed to close positions")
    except Exception as e:
        tg_send(f"❌ /closeall error: {e}")
        log(f"[CLOSEALL ERR] {e}")

def _cmd_strategies():
    """List all strategies and their status"""
    try:
        strategies = [
            ("MACD", "📈 MACD Trend"),
            ("FVG", "🟩 FVG Break"),
            ("CEST", "🧩 C.E.S.T."),
            ("PULLBACK", "📘 EMA Pullback"),
            ("ORB_FVG", "🔥 ORB+FVG"),
            ("LONDON_BO", "🌍 London Breakout"),
            ("NY_REV", "🔄 NY Reversal"),
            ("ICT_P3", "⚡ ICT Power of 3"),
            ("ASIAN_BO", "🌏 Asian Breakout"),
            ("FVG_BREAKER", "🧱 FVG+Breaker"),
            ("REENTRY", "🔄 Re-entry 4H+5m"),
            ("FVG_MSS", "⭐ FVG+MSS (Highest WR)"),
            ("BB", "📊 Bollinger Bands"),
            ("STOCH_RSI", "🔄 Stochastic RSI"),
            ("FIB", "📐 Fibonacci Retracement"),
            ("ONCHAIN", "📊 On-Chain 3-Level (Top 25)")
        ]
        
        msg = "📊 STRATEGY STATUS\n━━━━━━━━━━━━━━━━\n"
        for key, name in strategies:
            enabled = PARAM.get(f"ENABLE_{key}", True)
            status = "✅" if enabled else "❌"
            msg += f"{status} {name}\n"
        
        msg += f"\n📌 Global Limits (All Strategies):\n"
        msg += f"Long: {PARAM.get('MAX_BUY', 3)}\n"
        msg += f"Short: {PARAM.get('MAX_SELL', 3)}\n"
        msg += f"\n🧩 CEST Sub-Limits (within global):\n"
        msg += f"Long: {PARAM.get('MAX_CEST_BUY', 3)}\n"
        msg += f"Short: {PARAM.get('MAX_CEST_SELL', 3)}\n"
        msg += f"\n📊 BB Sub-Limits (within global):\n"
        msg += f"Long: {PARAM.get('MAX_BB_BUY', 3)}\n"
        msg += f"Short: {PARAM.get('MAX_BB_SELL', 3)}\n"
        msg += f"\n🔄 STOCH_RSI Sub-Limits (within global):\n"
        msg += f"Long: {PARAM.get('MAX_STOCH_RSI_BUY', 3)}\n"
        msg += f"Short: {PARAM.get('MAX_STOCH_RSI_SELL', 3)}\n"
        msg += f"\n📐 FIB Sub-Limits (within global):\n"
        msg += f"Long: {PARAM.get('MAX_FIB_BUY', 3)}\n"
        msg += f"Short: {PARAM.get('MAX_FIB_SELL', 3)}"
        
        tg_send(msg)
    except Exception as e:
        tg_send(f"❌ /strategies error: {e}")

def _cmd_setlimits(args):
    """Set trading limits"""
    try:
        if len(args) < 2:
            tg_send("❌ Usage: /setlimits <type> <value>\n"
                    "Types:\n"
                    "  buy, sell - Global limits (all strategies)\n"
                    "  cest_buy, cest_sell - CEST sub-limits\n"
                    "  bb_buy, bb_sell - Bollinger Bands sub-limits\n"
                    "  stoch_rsi_buy, stoch_rsi_sell - Stochastic RSI sub-limits\n"
                    "  fib_buy, fib_sell - Fibonacci sub-limits\n"
                    "Example: /setlimits buy 50\n"
                    "Example: /setlimits bb_buy 10")
            return
        
        limit_type = args[0].lower()
        value = int(args[1])
        
        if value < 0 or value > 150:
            tg_send("❌ Value must be between 0 and 150")
            return
        
        if limit_type == "buy":
            PARAM["MAX_BUY"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ Global MAX_BUY limit set to {value}")
            log(f"[SETLIMITS] MAX_BUY = {value}")
        elif limit_type == "sell":
            PARAM["MAX_SELL"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ Global MAX_SELL limit set to {value}")
            log(f"[SETLIMITS] MAX_SELL = {value}")
        elif limit_type == "cest_buy":
            PARAM["MAX_CEST_BUY"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ CEST MAX_BUY limit set to {value} (within global limit)")
            log(f"[SETLIMITS] MAX_CEST_BUY = {value}")
        elif limit_type == "cest_sell":
            PARAM["MAX_CEST_SELL"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ CEST MAX_SELL limit set to {value} (within global limit)")
            log(f"[SETLIMITS] MAX_CEST_SELL = {value}")
        elif limit_type == "bb_buy":
            PARAM["MAX_BB_BUY"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ BB MAX_BUY limit set to {value} (within global limit)")
            log(f"[SETLIMITS] MAX_BB_BUY = {value}")
        elif limit_type == "bb_sell":
            PARAM["MAX_BB_SELL"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ BB MAX_SELL limit set to {value} (within global limit)")
            log(f"[SETLIMITS] MAX_BB_SELL = {value}")
        elif limit_type == "stoch_rsi_buy":
            PARAM["MAX_STOCH_RSI_BUY"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ STOCH_RSI MAX_BUY limit set to {value} (within global limit)")
            log(f"[SETLIMITS] MAX_STOCH_RSI_BUY = {value}")
        elif limit_type == "stoch_rsi_sell":
            PARAM["MAX_STOCH_RSI_SELL"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ STOCH_RSI MAX_SELL limit set to {value} (within global limit)")
            log(f"[SETLIMITS] MAX_STOCH_RSI_SELL = {value}")
        elif limit_type == "fib_buy":
            PARAM["MAX_FIB_BUY"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ FIB MAX_BUY limit set to {value} (within global limit)")
            log(f"[SETLIMITS] MAX_FIB_BUY = {value}")
        elif limit_type == "fib_sell":
            PARAM["MAX_FIB_SELL"] = value
            safe_save(PARAM_FILE, PARAM)
            tg_send(f"✅ FIB MAX_SELL limit set to {value} (within global limit)")
            log(f"[SETLIMITS] MAX_FIB_SELL = {value}")
        else:
            tg_send(f"❌ Unknown limit type: {limit_type}\n"
                    "Available: buy, sell, cest_buy, cest_sell, bb_buy, bb_sell, stoch_rsi_buy, stoch_rsi_sell, fib_buy, fib_sell")
            return
        
    except ValueError:
        tg_send("❌ Value must be a number")
    except Exception as e:
        tg_send(f"❌ /setlimits error: {e}")

def _cmd_hourlystats():
    """Show hourly performance statistics"""
    try:
        if not HOURLY_STATS.get("hours"):
            tg_send("📊 No hourly statistics available yet")
            return
        
        # Check if analysis is active
        analysis_status = "✅ Active" if HOURLY_STATS.get("analysis_active", False) else "⏳ Collecting data"
        start_date = HOURLY_STATS.get("start_date", "Not set")
        blocked_hours = HOURLY_STATS.get("blocked_hours", [])
        
        msg = f"📊 HOURLY PERFORMANCE STATS\n"
        msg += f"━━━━━━━━━━━━━━━━\n"
        msg += f"Status: {analysis_status}\n"
        msg += f"Start date: {start_date}\n"
        if blocked_hours:
            msg += f"🚫 Blocked hours: {blocked_hours}\n"
        msg += f"\n━━━━━━━━━━━━━━━━\n"
        
        # Show stats for hours with trades
        hours_with_trades = []
        for hour in range(24):
            hour_stats = HOURLY_STATS["hours"][str(hour)]
            if hour_stats.get("total_trades", 0) > 0:
                hours_with_trades.append((hour, hour_stats))
        
        if not hours_with_trades:
            msg += "No trades recorded yet\n"
        else:
            # Sort by total trades descending
            hours_with_trades.sort(key=lambda x: x[1]["total_trades"], reverse=True)
            
            msg += "Top 10 active hours:\n\n"
            for i, (hour, stats) in enumerate(hours_with_trades[:10]):
                total = stats["total_trades"]
                wins = stats["wins"]
                wr = stats["win_rate"]
                avg_pnl = stats["avg_pnl_pct"]
                blocked_mark = "🚫" if hour in blocked_hours else "✅"
                
                msg += f"{blocked_mark} Hour {hour:02d}: {total} trades, WR {wr:.1f}%, Avg {avg_pnl:.2f}%\n"
                
                # Show per-strategy breakdown for this hour
                strategies = stats.get("strategies", {})
                if strategies:
                    msg += "  📊 Strategies:\n"
                    # Sort strategies by number of trades
                    sorted_strategies = sorted(strategies.items(), key=lambda x: x[1]["total_trades"], reverse=True)
                    for strat_name, strat_stats in sorted_strategies[:5]:  # Show top 5 strategies
                        strat_total = strat_stats["total_trades"]
                        strat_wins = strat_stats["wins"]
                        strat_wr = strat_stats["win_rate"]
                        strat_avg_pnl = strat_stats["avg_pnl_pct"]
                        msg += f"    • {strat_name}: {strat_total} trades, WR {strat_wr:.1f}%, Avg {strat_avg_pnl:.2f}%\n"
                msg += "\n"
        
        tg_send(msg)
        
    except Exception as e:
        tg_send(f"❌ /hourlystats error: {e}")
        log(f"[HOURLYSTATS ERR] {e}")

def _cmd_blockhour(args):
    """Manually block or unblock an hour"""
    try:
        if not args:
            tg_send("❌ Usage: /blockhour <hour> [block|unblock]\n"
                   "Example: /blockhour 3 block\n"
                   "Example: /blockhour 14 unblock")
            return
        
        hour = int(args[0])
        if hour < 0 or hour > 23:
            tg_send("❌ Hour must be between 0 and 23")
            return
        
        action = args[1].lower() if len(args) > 1 else "block"
        
        if action not in ["block", "unblock"]:
            tg_send("❌ Action must be 'block' or 'unblock'")
            return
        
        blocked_hours = HOURLY_STATS.get("blocked_hours", [])
        
        if action == "block":
            if hour not in blocked_hours:
                blocked_hours.append(hour)
                blocked_hours.sort()
                HOURLY_STATS["blocked_hours"] = blocked_hours
                safe_save(HOURLY_STATS_FILE, HOURLY_STATS)
                tg_send(f"✅ Hour {hour} blocked for trading")
                log(f"[BLOCKHOUR] Hour {hour} manually blocked")
            else:
                tg_send(f"ℹ️ Hour {hour} is already blocked")
        else:  # unblock
            if hour in blocked_hours:
                blocked_hours.remove(hour)
                HOURLY_STATS["blocked_hours"] = blocked_hours
                safe_save(HOURLY_STATS_FILE, HOURLY_STATS)
                tg_send(f"✅ Hour {hour} unblocked for trading")
                log(f"[BLOCKHOUR] Hour {hour} manually unblocked")
            else:
                tg_send(f"ℹ️ Hour {hour} is not blocked")
        
    except ValueError:
        tg_send("❌ Invalid hour value")
    except Exception as e:
        tg_send(f"❌ /blockhour error: {e}")
        log(f"[BLOCKHOUR ERR] {e}")

def _cmd_resethourlystats():
    """Reset hourly statistics and restart data collection"""
    try:
        global HOURLY_STATS
        
        # Reset to empty state
        HOURLY_STATS = {
            "start_date": None,
            "analysis_active": False,
            "blocked_hours": [],
            "hours": {}
        }
        
        # Initialize each hour
        for hour in range(24):
            HOURLY_STATS["hours"][str(hour)] = {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "total_pnl_pct": 0.0,
                "avg_pnl_pct": 0.0,
                "win_rate": 0.0,
                "strategies": {}
            }
        
        safe_save(HOURLY_STATS_FILE, HOURLY_STATS)
        
        tg_send("✅ Hourly statistics reset!\n"
               "Data collection will restart on next trade.\n"
               "Analysis will activate after 2 weeks.")
        log("[RESETHOURLYSTATS] Hourly statistics reset")
        
    except Exception as e:
        tg_send(f"❌ /resethourlystats error: {e}")
        log(f"[RESETHOURLYSTATS ERR] {e}")

def _cmd_forcehourlyanalysis():
    """Force activate hourly analysis (bypass 2-week wait)"""
    try:
        global HOURLY_STATS
        
        if HOURLY_STATS.get("analysis_active", False):
            tg_send("ℹ️ Hourly analysis is already active")
            return
        
        # Activate analysis
        HOURLY_STATS["analysis_active"] = True
        
        # Calculate blocked hours
        update_blocked_hours()
        
        safe_save(HOURLY_STATS_FILE, HOURLY_STATS)
        
        blocked_hours = HOURLY_STATS.get("blocked_hours", [])
        tg_send(f"✅ Hourly analysis FORCE ACTIVATED!\n"
               f"Blocked hours: {blocked_hours}\n"
               f"System will now avoid trading in poor-performing hours.")
        log("[FORCEHOURLYANALYSIS] Hourly analysis force activated")
        
    except Exception as e:
        tg_send(f"❌ /forcehourlyanalysis error: {e}")
        log(f"[FORCEHOURLYANALYSIS ERR] {e}")

def _cmd_stoploss():
    """Show stop loss recommendation based on historical max loss data"""
    try:
        sl_recommendation = get_recommended_stop_loss()
        
        if sl_recommendation["sample_size"] == 0:
            tg_send("📊 STOP LOSS RECOMMENDATION\n"
                   "━━━━━━━━━━━━━━━━\n"
                   "❌ No closed trades data available yet.\n"
                   "Start trading to collect data for stop loss calculation.")
            return
        
        msg = f"📊 STOP LOSS RECOMMENDATION\n"
        msg += f"━━━━━━━━━━━━━━━━\n"
        msg += f"📈 Analysis based on {sl_recommendation['sample_size']} closed trades\n\n"
        msg += f"💰 Trade Size: ${sl_recommendation['trade_size_usdt']:.0f}\n"
        msg += f"📉 Avg Max Loss: ${sl_recommendation['avg_max_loss_usd']:.2f}\n"
        msg += f"   ℹ️ Bu değer, kapanmış her işlemin kapanmadan önce\n"
        msg += f"   ulaştığı en yüksek negatif PnL'nin ortalamasıdır.\n"
        msg += f"   (Ortalama maksimum zarar / drawdown)\n\n"
        msg += f"🎯 RECOMMENDED STOP LOSS:\n"
        msg += f"   ${abs(sl_recommendation['recommended_sl_usd']):.2f}\n"
        msg += f"   ({sl_recommendation['recommended_sl_pct']:.2f}% of trade size)\n\n"
        msg += f"🛡️ Safety Buffer: {sl_recommendation['buffer_pct']:.0f}%\n\n"
        msg += f"ℹ️ This recommendation is based on historical\n"
        msg += f"   maximum drawdown data from your closed trades."
        
        tg_send(msg)
        log(f"[STOPLOSS CMD] Recommendation sent: SL=${abs(sl_recommendation['recommended_sl_usd']):.2f}")
        
    except Exception as e:
        tg_send(f"❌ /stoploss error: {e}")
        log(f"[STOPLOSS CMD ERR] {e}")

def _cmd_topvolume():
    """Show current top 25 coins by volume used for on-chain strategy"""
    try:
        if not TOP_VOLUME_SYMBOLS:
            tg_send("⚠️ Top volume list not initialized yet")
            return
        
        # Get current volumes
        try:
            ticker_url = "https://fapi.binance.com/fapi/v1/ticker/24hr"
            ticker_response = requests.get(ticker_url, timeout=15).json()
            volume_map = {t["symbol"]: float(t.get("quoteVolume", 0)) for t in ticker_response}
        except:
            volume_map = {}
        
        msg = f"📊 TOP 25 COINS (On-Chain Strategy)\n"
        msg += f"━━━━━━━━━━━━━━━━\n"
        msg += f"Last update: {datetime.fromtimestamp(TOP_VOLUME_LAST_UPDATE, tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC') if TOP_VOLUME_LAST_UPDATE else 'Never'}\n\n"
        
        # Show all 25 coins
        for i, sym in enumerate(TOP_VOLUME_SYMBOLS, 1):
            vol = volume_map.get(sym, 0)
            msg += f"{i}. {sym}: ${vol:,.0f}\n"
        
        msg += f"\n💡 On-chain signals only generated for these coins"
        
        tg_send(msg)
    except Exception as e:
        tg_send(f"❌ /topvolume error: {e}")


def _cmd_virtual_stats():
    """Show virtual entry tracker statistics"""
    try:
        stats = analyze_virtual_trades()
        if stats.get("total", 0) == 0:
            tg_send(f"📊 Virtual Entry Stats\n{stats.get('message', 'Yeterli veri yok')}")
            return
        tg_send(
            f"📊 Virtual Entry Stats\n"
            f"━━━━━━━━━━━━━━━━\n"
            f"Total: {stats['total']}\n"
            f"TP Closed: {stats.get('closed_count')}\n"
            f"Resolved: {stats.get('resolved_count')}\n"
            f"Open: {stats.get('open_count')}\n"
            f"Waiting Entry: {stats.get('waiting_count')}\n"
            f"TP Success: %{stats.get('tp_success_rate')}\n"
            f"Avg Close Min: {stats.get('avg_close_minutes')}\n"
            f"TP avg vol_ratio: {stats.get('tp_avg_volume_ratio')}\n"
            f"TP avg body_ratio: {stats.get('tp_avg_body_ratio')}\n"
            f"Open avg vol_ratio: {stats.get('open_avg_volume_ratio')}\n"
            f"Missed avg body_ratio: {stats.get('missed_avg_body_ratio')}\n"
            f"Labels: {stats.get('label_counts')}\n"
            f"Best Confidence: {stats.get('best_confidence_min')}\n"
            f"Decision: {stats.get('recommendation')}"
        )
    except Exception as e:
        tg_send(f"❌ /virtual_stats error: {e}")


def check_telegram_commands():
    if not BOT_TOKEN or not CHAT_ID: return
    updates=_tg_get_updates()
    if not updates: return
    for up in updates:
        _tg_set_offset(up["update_id"]+1)
        msg=up.get("message") or up.get("edited_message")
        if not msg: continue
        chat_id = str(msg.get("chat",{}).get("id"))
        if chat_id != str(CHAT_ID):
            continue
        text=msg.get("text","").strip()
        if not text.startswith("/"):
            # Try to parse as a free-form trading signal
            sig = parse_signal(text)
            if (sig["coin"] and sig["direction"]
                    and sig["entry"] is not None and sig["entry"] > 0
                    and sig["tp"] is not None and sig["tp"] > 0):
                dir_norm = "UP" if sig["direction"] == "long" else "DOWN"
                sheet_sig = {
                    "symbol":     sig["coin"],
                    "dir":        dir_norm,
                    "entry":      sig["entry"],
                    "tp":         sig["tp"],
                    "sl":         sig.get("sl", 0.0),
                    "order_type": "AUTO",
                    "tag":        "TG_SIGNAL",
                }
                log(f"[TG_SIGNAL] Parsed signal: {sheet_sig}")
                execute_sheet_trade(sheet_sig)
            continue
        parts=text.split(); cmd=parts[0].lower(); args=parts[1:]
        if cmd=="/status": _cmd_status()
        elif cmd=="/report": _cmd_report()
        elif cmd=="/set" and args: _cmd_set(args)
        elif cmd=="/export": _cmd_export()
        elif cmd=="/balance": _cmd_balance()
        elif cmd=="/settarget": _cmd_settarget(args)
        elif cmd=="/resettarget": _cmd_resettarget()
        elif cmd=="/closeall": _cmd_closeall()
        elif cmd=="/strategies": _cmd_strategies()
        elif cmd=="/setlimits": _cmd_setlimits(args)
        elif cmd=="/hourlystats": _cmd_hourlystats()
        elif cmd=="/blockhour": _cmd_blockhour(args)
        elif cmd=="/resethourlystats": _cmd_resethourlystats()
        elif cmd=="/forcehourlyanalysis": _cmd_forcehourlyanalysis()
        elif cmd=="/stoploss": _cmd_stoploss()
        elif cmd=="/topvolume": _cmd_topvolume()
        elif cmd=="/virtual_stats": _cmd_virtual_stats()
        else:
            tg_send("📋 AVAILABLE COMMANDS:\n"
                    "━━━━━━━━━━━━━━━━\n"
                    "/status - Bot status\n"
                    "/balance - Balance and profit\n"
                    "/strategies - List all strategies\n"
                    "/setlimits <type> <value> - Set limits\n"
                    "/settarget <amount> - Set profit target\n"
                    "/resettarget - Reset margin balance\n"
                    "/closeall - Close all positions\n"
                    "/hourlystats - View hourly performance\n"
                    "/blockhour <hour> [block|unblock] - Block/unblock hour\n"
                    "/resethourlystats - Reset hourly data\n"
                    "/forcehourlyanalysis - Force activate analysis\n"
                    "/stoploss - Show stop loss recommendation\n"
                    "/topvolume - Show top 25 coins\n"
                    "/virtual_stats - Virtual entry tracker stats\n"
                    "/set KEY VALUE - Set parameter\n"
                    "/report - Generate report\n"
                    "/export - Export all data")

# ===================== SMART TP =====================

def adjust_precision(sym,v,kind="qty"):
    f=get_symbol_filters(sym)
    step=f["stepSize"] if kind=="qty" else f["tickSize"]
    # Use safe_float to prevent ANY type errors in division
    v = safe_float(v)
    step = safe_float(step, 0.0001)  # Default to 0.0001 if conversion fails
    # Additional safety: ensure step is positive
    if step <= 0:
        step = 0.0001
    
    # Calculate how many steps we have and round to nearest step
    num_steps = v / step
    adjusted = round(num_steps) * step
    adjusted = round(adjusted, 12)
    
    # For quantity adjustments, ensure we meet minimum quantity requirement
    if kind == "qty":
        min_qty = safe_float(f.get("minQty", 0), 0)
        # Use minQty if adjusted quantity is below minimum and original value was positive
        if min_qty > 0 and 0 <= adjusted < min_qty and v > 0:
            adjusted = min_qty
    
    return adjusted

def calc_order_qty(sym,entry,usd):
    # Use safe_float with appropriate defaults to prevent type errors
    # Entry must be positive to calculate quantity
    entry = safe_float(entry)
    usd = safe_float(usd)
    # Ensure entry is positive to prevent division by zero
    entry = max(entry, 1e-12)
    raw = usd/entry
    return adjust_precision(sym,raw,"qty")

def _tp_price_from_usd(direction, entry_exec, tp_usd, trade_usd):
    # Use safe_float to prevent ALL type errors
    entry_exec = safe_float(entry_exec)
    tp_usd = safe_float(tp_usd)
    trade_usd = safe_float(trade_usd)
    # Prevent division by zero
    trade_usd = max(trade_usd, 1e-12)
    tp_pct = tp_usd / trade_usd
    return (entry_exec*(1+tp_pct) if direction=="UP" else entry_exec*(1-tp_pct)), tp_pct

def _sl_price_from_usd(direction, entry_exec, sl_usd, trade_usd):
    # Mirrors _tp_price_from_usd but inverts direction (SL is below entry for LONG, above for SHORT)
    entry_exec = safe_float(entry_exec)
    sl_usd = safe_float(sl_usd)
    trade_usd = safe_float(trade_usd)
    trade_usd = max(trade_usd, 1e-12)
    sl_pct = sl_usd / trade_usd
    return (entry_exec*(1-sl_pct) if direction=="UP" else entry_exec*(1+sl_pct)), sl_pct

def futures_set_tp_only(sym, direction, qty, entry_exec, tp_low_usd=1.6, tp_high_usd=2.0):
    try:
        f=get_symbol_filters(sym)
        minp=f["minPrice"]; maxp=f["maxPrice"]
        pos_side="LONG" if direction=="UP" else "SHORT"; side="SELL" if direction=="UP" else "BUY"
        trade_usd=PARAM.get("TRADE_SIZE_USDT",500.0)
        usd_based = entry_exec>0.2

        def try_once(tp_price_candidate, tp_usd_used=None, tp_pct_used=None):
            price=round_to_tick(sym,tp_price_candidate)
            if price<minp: price=round_to_tick(sym,minp)
            if price>maxp: price=round_to_tick(sym,maxp)
            stop_str=format_price_by_tick(sym,price)
            if float(stop_str)<=0:
                price=round_to_tick(sym,max(minp,1e-12))
                stop_str=format_price_by_tick(sym,price)
                if float(stop_str)<=0:
                    log(f"[TP GUARD] {sym} stop=0 minp jump failed")
                    return False,None,None
            
            # Use TAKE_PROFIT_MARKET with Algo Order API endpoint (required since Dec 2025)
            # This is a market order that triggers when triggerPrice is reached
            payload={"symbol":sym,"side":side,"type":"TAKE_PROFIT_MARKET","algoType":"CONDITIONAL",
                     "triggerPrice":stop_str,"workingType":"MARK_PRICE","closePosition":"true",
                     "positionSide":pos_side,"timestamp":now_ts_ms()}
            
            try:
                _signed_request("POST","/fapi/v1/algoOrder",payload)
                log(f"[TP OK] {sym} TAKE_PROFIT_MARKET triggerPrice={stop_str}")
                return True,tp_usd_used,tp_pct_used
            except Exception as e:
                log(f"[TP FAIL] {sym} TAKE_PROFIT_MARKET triggerPrice={stop_str} err={e}")
                return False,None,None

        if usd_based:
            # Try TAKE_PROFIT_MARKET with different TP targets
            for tp_usd in [round(x,1) for x in np.arange(tp_low_usd, tp_high_usd+0.001, 0.1)]:
                tp_price,tp_pct=_tp_price_from_usd(direction,entry_exec,tp_usd,trade_usd)
                ok,u,p=try_once(tp_price,tp_usd,tp_pct)
                if ok: return True,u,p
            for tp_usd in [round(x,2) for x in np.arange(tp_low_usd, tp_high_usd+0.0001, 0.01)]:
                tp_price,tp_pct=_tp_price_from_usd(direction,entry_exec,tp_usd,trade_usd)
                ok,u,p=try_once(tp_price,tp_usd,tp_pct)
                if ok: return True,u,p
        else:
            # Percentage-based path (for low-priced assets)
            for tp_pct in [round(x,4) for x in np.arange(0.0050, 0.0100+0.0001, 0.0005)]:
                tp_price = entry_exec*(1+tp_pct if direction=="UP" else 1-tp_pct)
                ok,u,p=try_once(tp_price,None,tp_pct)
                if ok: return True,u,p

        log(f"[NO TP] {sym} uygun TP bulunamadı.")
        return False,None,None
    except Exception as e:
        log(f"[TP ERR]{sym} {e}")
        return False,None,None

def futures_set_sl_only(sym, direction, qty, entry_exec, sl_low_usd=22, sl_high_usd=26):
    try:
        f=get_symbol_filters(sym)
        minp=f["minPrice"]; maxp=f["maxPrice"]
        pos_side="LONG" if direction=="UP" else "SHORT"; side="SELL" if direction=="UP" else "BUY"
        trade_usd=PARAM.get("TRADE_SIZE_USDT",500.0)
        usd_based = entry_exec>0.2

        def try_once(sl_price_candidate, sl_usd_used=None, sl_pct_used=None):
            price=round_to_tick(sym,sl_price_candidate)
            if price<minp: price=round_to_tick(sym,minp)
            if price>maxp: price=round_to_tick(sym,maxp)
            stop_str=format_price_by_tick(sym,price)
            if float(stop_str)<=0:
                price=round_to_tick(sym,max(minp,1e-12))
                stop_str=format_price_by_tick(sym,price)
                if float(stop_str)<=0:
                    log(f"[SL GUARD] {sym} stop=0 minp jump failed")
                    return False,None,None

            payload={"symbol":sym,"side":side,"type":"STOP_MARKET","algoType":"CONDITIONAL",
                     "triggerPrice":stop_str,"workingType":"MARK_PRICE","closePosition":"true",
                     "positionSide":pos_side,"timestamp":now_ts_ms()}

            try:
                _signed_request("POST","/fapi/v1/algoOrder",payload)
                log(f"[SL OK] {sym} STOP_MARKET triggerPrice={stop_str}")
                return True,sl_usd_used,sl_pct_used
            except Exception as e:
                log(f"[SL FAIL] {sym} STOP_MARKET triggerPrice={stop_str} err={e}")
                return False,None,None

        if usd_based:
            for sl_usd in [round(x,1) for x in np.arange(sl_low_usd, sl_high_usd+0.001, 0.1)]:
                sl_price,sl_pct=_sl_price_from_usd(direction,entry_exec,sl_usd,trade_usd)
                ok,u,p=try_once(sl_price,sl_usd,sl_pct)
                if ok: return True,u,p
            for sl_usd in [round(x,2) for x in np.arange(sl_low_usd, sl_high_usd+0.0001, 0.01)]:
                sl_price,sl_pct=_sl_price_from_usd(direction,entry_exec,sl_usd,trade_usd)
                ok,u,p=try_once(sl_price,sl_usd,sl_pct)
                if ok: return True,u,p
        else:
            for sl_pct in [round(x,4) for x in np.arange(0.0440, 0.0520+0.0001, 0.0005)]:
                sl_price = entry_exec*(1-sl_pct if direction=="UP" else 1+sl_pct)
                ok,u,p=try_once(sl_price,None,sl_pct)
                if ok: return True,u,p

        log(f"[NO SL] {sym} uygun SL bulunamadı.")
        return False,None,None
    except Exception as e:
        log(f"[SL ERR]{sym} {e}")
        return False,None,None

# ===================== REAL TRADE =====================

def open_market_position(sym, direction, qty):
    side="BUY" if direction=="UP" else "SELL"
    pos_side="LONG" if direction=="UP" else "SHORT"
    res=_signed_request("POST","/fapi/v1/order",{
        "symbol":sym,"side":side,"type":"MARKET","quantity":f"{qty}",
        "positionSide":pos_side,"timestamp":now_ts_ms()
    })
    # Try to get fill price from response, handling zero/empty values properly
    fill = None
    if res.get("avgPrice") is not None:
        try:
            fill = float(res.get("avgPrice"))
            if fill <= 0:
                fill = None
        except (ValueError, TypeError):
            fill = None
    
    if fill is None and res.get("price") is not None:
        try:
            fill = float(res.get("price"))
            if fill <= 0:
                fill = None
        except (ValueError, TypeError):
            fill = None
    
    # Fallback to fetching current market price (last traded price)
    if fill is None or fill <= 0:
        fill = futures_get_price(sym)
        if fill is None or fill <= 0:
            log(f"[PRICE ERR] {sym} could not get valid entry price")
            fill = None

    entry = float(fill) if fill is not None and fill > 0 else None
    return {"symbol":sym,"dir":direction,"qty":qty,"entry":entry,"pos_side":pos_side}

def _duplicate_or_locked(sym, direction):
    if TREND_LOCK.get(sym)==direction:
        log(f"[TRENDLOCK HIT] {sym} {direction}")
        return True
    try:
        acc=_signed_request("GET","/fapi/v2/positionRisk",{"timestamp":now_ts_ms()})
    except Exception as e:
        log(f"[POSRISK ERR]{e}"); acc=[]
    if direction=="UP":
        if sym in [p["symbol"] for p in acc if float(p["positionAmt"])>0]:
            log(f"[DUP-LONG] {sym}"); return True
    else:
        if sym in [p["symbol"] for p in acc if float(p["positionAmt"])<0]:
            log(f"[DUP-SHORT] {sym}"); return True
    return False

def _can_direction(direction, kind=""):
    if not STATE.get("auto_trade_active", True): return False
    
    # Check strategy-specific limits for each strategy
    if kind == "MACD":
        if direction == "UP" and STATE.get("macd_long_blocked", False):
            log(f"[MACD LIMIT] MACD long positions blocked (max: {PARAM.get('MAX_MACD_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("macd_short_blocked", False):
            log(f"[MACD LIMIT] MACD short positions blocked (max: {PARAM.get('MAX_MACD_SELL', 3)})")
            return False
    
    elif kind == "FVG":
        if direction == "UP" and STATE.get("fvg_long_blocked", False):
            log(f"[FVG LIMIT] FVG long positions blocked (max: {PARAM.get('MAX_FVG_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("fvg_short_blocked", False):
            log(f"[FVG LIMIT] FVG short positions blocked (max: {PARAM.get('MAX_FVG_SELL', 3)})")
            return False
    
    elif kind == "EMA_PULLBACK":
        if direction == "UP" and STATE.get("ema_pullback_long_blocked", False):
            log(f"[EMA_PULLBACK LIMIT] EMA Pullback long positions blocked (max: {PARAM.get('MAX_EMA_PULLBACK_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("ema_pullback_short_blocked", False):
            log(f"[EMA_PULLBACK LIMIT] EMA Pullback short positions blocked (max: {PARAM.get('MAX_EMA_PULLBACK_SELL', 3)})")
            return False
    
    elif kind == "CEST":
        if direction == "UP" and STATE.get("cest_long_blocked", False):
            log(f"[CEST LIMIT] CEST long positions blocked (max: {PARAM.get('MAX_CEST_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("cest_short_blocked", False):
            log(f"[CEST LIMIT] CEST short positions blocked (max: {PARAM.get('MAX_CEST_SELL', 3)})")
            return False
    
    elif kind == "ORB_FVG_CONFIRM":
        if direction == "UP" and STATE.get("orb_fvg_long_blocked", False):
            log(f"[ORB_FVG LIMIT] ORB+FVG long positions blocked (max: {PARAM.get('MAX_ORB_FVG_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("orb_fvg_short_blocked", False):
            log(f"[ORB_FVG LIMIT] ORB+FVG short positions blocked (max: {PARAM.get('MAX_ORB_FVG_SELL', 3)})")
            return False
    
    elif kind == "NY_REVERSAL":
        if direction == "UP" and STATE.get("ny_reversal_long_blocked", False):
            log(f"[NY_REVERSAL LIMIT] NY Reversal long positions blocked (max: {PARAM.get('MAX_NY_REVERSAL_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("ny_reversal_short_blocked", False):
            log(f"[NY_REVERSAL LIMIT] NY Reversal short positions blocked (max: {PARAM.get('MAX_NY_REVERSAL_SELL', 3)})")
            return False
    
    elif kind == "ICT_POWER_OF_3":
        if direction == "UP" and STATE.get("ict_power_of_3_long_blocked", False):
            log(f"[ICT_POWER_OF_3 LIMIT] ICT Power of 3 long positions blocked (max: {PARAM.get('MAX_ICT_POWER_OF_3_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("ict_power_of_3_short_blocked", False):
            log(f"[ICT_POWER_OF_3 LIMIT] ICT Power of 3 short positions blocked (max: {PARAM.get('MAX_ICT_POWER_OF_3_SELL', 3)})")
            return False
    
    elif kind == "FVG_BREAKER_BLOCK":
        if direction == "UP" and STATE.get("fvg_breaker_block_long_blocked", False):
            log(f"[FVG_BREAKER_BLOCK LIMIT] FVG Breaker Block long positions blocked (max: {PARAM.get('MAX_FVG_BREAKER_BLOCK_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("fvg_breaker_block_short_blocked", False):
            log(f"[FVG_BREAKER_BLOCK LIMIT] FVG Breaker Block short positions blocked (max: {PARAM.get('MAX_FVG_BREAKER_BLOCK_SELL', 3)})")
            return False
    
    elif kind == "REENTRY_4H_5M":
        if direction == "UP" and STATE.get("reentry_4h_5m_long_blocked", False):
            log(f"[REENTRY_4H_5M LIMIT] Re-entry long positions blocked (max: {PARAM.get('MAX_REENTRY_4H_5M_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("reentry_4h_5m_short_blocked", False):
            log(f"[REENTRY_4H_5M LIMIT] Re-entry short positions blocked (max: {PARAM.get('MAX_REENTRY_4H_5M_SELL', 3)})")
            return False
    
    elif kind == "FVG_MSS_ENTRY":
        if direction == "UP" and STATE.get("fvg_mss_entry_long_blocked", False):
            log(f"[FVG_MSS_ENTRY LIMIT] FVG MSS Entry long positions blocked (max: {PARAM.get('MAX_FVG_MSS_ENTRY_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("fvg_mss_entry_short_blocked", False):
            log(f"[FVG_MSS_ENTRY LIMIT] FVG MSS Entry short positions blocked (max: {PARAM.get('MAX_FVG_MSS_ENTRY_SELL', 3)})")
            return False
    
    elif kind == "BOLLINGER_BANDS":
        if direction == "UP" and STATE.get("bb_long_blocked", False):
            log(f"[BB LIMIT] Bollinger Bands long positions blocked (max: {PARAM.get('MAX_BB_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("bb_short_blocked", False):
            log(f"[BB LIMIT] Bollinger Bands short positions blocked (max: {PARAM.get('MAX_BB_SELL', 3)})")
            return False
    
    elif kind == "STOCHASTIC_RSI":
        if direction == "UP" and STATE.get("stoch_rsi_long_blocked", False):
            log(f"[STOCH_RSI LIMIT] Stochastic RSI long positions blocked (max: {PARAM.get('MAX_STOCH_RSI_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("stoch_rsi_short_blocked", False):
            log(f"[STOCH_RSI LIMIT] Stochastic RSI short positions blocked (max: {PARAM.get('MAX_STOCH_RSI_SELL', 3)})")
            return False
    
    elif kind == "FIBONACCI_RETRACEMENT":
        if direction == "UP" and STATE.get("fib_long_blocked", False):
            log(f"[FIB LIMIT] Fibonacci Retracement long positions blocked (max: {PARAM.get('MAX_FIB_BUY', 3)})")
            return False
        if direction == "DOWN" and STATE.get("fib_short_blocked", False):
            log(f"[FIB LIMIT] Fibonacci Retracement short positions blocked (max: {PARAM.get('MAX_FIB_SELL', 3)})")
            return False
    
    return True

def execute_real_trade(sig):
    approve_bars = int(PARAM.get("SCALP_APPROVE_BARS",0))
    if approve_bars>0 and (STATE.get("bar_index",0) - sig.get("born_bar",0) < approve_bars):
        return False

    sym=sig["symbol"]; direction=sig["dir"]; pwr=sig["power"]
    kind=sig.get("kind","")

    # 🔒 Check minimum power threshold (skipped for SHEET signals)
    if kind != "SHEET":
        min_power = PARAM.get("MIN_POWER_THRESHOLD", DEFAULT_MIN_POWER_THRESHOLD)
        if pwr < min_power:
            log(f"[LOW POWER] {sym} {kind} power={pwr:.2f} < {min_power:.2f}, skipping trade")
            return False

    # 🔒 Check if current hour is blocked for trading
    if is_hour_blocked_for_trading():
        return False

    # 🌙 TR quiet window (15:00–05:00): skip real trades entirely
    if is_tr_quiet_hours():
        log(f"[QUIET HOURS] {sym} {kind} — TR saati gece saatleri (15:00-05:00), gerçek işlem atlandı")
        return False

    if not is_real_trade_active_window_now():
        log(f"[REAL WINDOW SKIP] {sym} {kind} {direction} — aktif saat dışında, sadece virtual/context kayıt")
        return False

    # 🔒 Duplicate / Direction limits
    if not _can_direction(direction, kind): return False
    if _duplicate_or_locked(sym,direction): return False

    qty=calc_order_qty(sym,sig["entry"],PARAM["TRADE_SIZE_USDT"])
    if not qty or qty<=0:
        log(f"[QTY ERR] {sym} qty hesaplanamadı."); return False

    try:
        opened=open_market_position(sym,direction,qty)
        entry_exec=opened.get("entry")
        if entry_exec is None or entry_exec <= 0:
            # Try fallback to current price
            entry_exec = futures_get_price(sym)
        if entry_exec is None or entry_exec<=0:
            log(f"[OPEN FAIL] {sym} entry alınamadı."); return False

        tp_ok, tp_usd_used, tp_pct_used = futures_set_tp_only(
            sym,direction,qty,entry_exec,tp_low_usd=1.6,tp_high_usd=2.0
        )
        if PARAM.get("ENABLE_STOP_LOSS", False):
            sl_ok, sl_usd_used, sl_pct_used = futures_set_sl_only(
                sym,direction,qty,entry_exec,sl_low_usd=22,sl_high_usd=26
            )
        else:
            sl_ok, sl_usd_used, sl_pct_used = False, None, None  # Stop loss disabled

        TREND_LOCK[sym]=direction; TREND_LOCK_TIME[sym]=now_ts_s()
        log(f"[TRENDLOCK SET] {sym} {direction}")

        prefix = sig.get("tag", f"🟩 {kind}")
        ms = sig.get("market_state","")
        ms_line = f"State:{ms} " if ms else ""
        if tp_ok:
            tp_line = (f"TP hedefi:{tp_usd_used:.2f}$" if tp_usd_used is not None
                       else f"TP hedefi:%{(tp_pct_used or 0)*100:.2f}")
            tp_pct_show = (tp_pct_used or (tp_usd_used or 0)/max(PARAM.get('TRADE_SIZE_USDT',500.0),1e-12))*100
        else:
            tp_line = "TP: YOK (USD/% tarama başarısız)"
            tp_pct_show = 0.0
        if sl_ok:
            sl_line = (f"SL hedefi:{sl_usd_used:.2f}$" if sl_usd_used is not None
                       else f"SL hedefi:%{(sl_pct_used or 0)*100:.2f}")
        else:
            sl_line = "SL: YOK (USD/% tarama başarısız)"
        tg_send(f"{prefix} {sym} {direction} qty:{qty}\n"
                f"{ms_line}Power:{pwr:.2f}\n"
                f"Entry:{entry_exec:.12f}\n"
                f"{tp_line}{' ('+f'{tp_pct_show:.3f}%'+')' if tp_ok else ''}\n"
                f"{sl_line}\n"
                f"time:{now_local_iso()}")

        # Register with signal tracker for follow-up evaluation
        tracker_side = "LONG" if direction == "UP" else "SHORT"
        tracker_ref = sig.get("tp") if sig.get("tp") is not None else entry_exec
        tracker_inv = sig.get("sl") if sig.get("sl") is not None else (
            entry_exec * DEFAULT_LONG_SL_MULTIPLIER if direction == "UP"
            else entry_exec * DEFAULT_SHORT_SL_MULTIPLIER
        )
        SIGNAL_TRACKER.add_signal(
            symbol=sym,
            side=tracker_side,
            entry_price=entry_exec,
            reference_level=float(tracker_ref),
            invalidation_level=float(tracker_inv),
        )

        AI_RL.append({
            "time":now_local_iso(),"symbol":sym,"dir":direction,"entry":entry_exec,
            "tp_usd_used":tp_usd_used,"tp_pct_used":tp_pct_used,"tp_ok":tp_ok,
            "sl_usd_used":sl_usd_used,"sl_pct_used":sl_pct_used,"sl_ok":sl_ok,
            "power":pwr,"born_bar":sig.get("born_bar"),
            "early":bool(sig.get("early",False)),"kind":kind,"tag":sig.get("tag",""),
            "market_state":sig.get("market_state","")
        })
        safe_save(AI_RL_FILE,AI_RL)
        
        # Detect implicit closure: if there is already a tracked position for this symbol,
        # the old position must have been closed by TP/SL on Binance before this new signal
        # fired.  Without this check the tracker overwrite would permanently hide the closure
        # from check_and_log_real_closed_trades() and the trade would never appear in
        # real_closed.json.
        if sym in REAL_POSITIONS_TRACKER:
            old_pos = REAL_POSITIONS_TRACKER[sym]
            old_direction = old_pos.get("direction")
            old_entry_price = safe_float(old_pos.get("entry_price", 0))
            # Verify the old direction position is actually closed on Binance before logging.
            # In hedge mode both LONG and SHORT can coexist for the same symbol, so we must
            # not log a false closure when we are merely adding an opposite-direction hedge.
            old_still_open = False
            try:
                acc_check = _signed_request("GET", "/fapi/v2/positionRisk", {"timestamp": now_ts_ms()})
                for p_check in acc_check:
                    if p_check["symbol"] == sym:
                        chk_amt = float(p_check["positionAmt"])
                        if old_direction == "UP" and chk_amt > 0:
                            old_still_open = True
                            break
                        elif old_direction == "DOWN" and chk_amt < 0:
                            old_still_open = True
                            break
            except Exception:
                pass
            if not old_still_open:
                # Old position is confirmed closed – retrieve the exit price from trade history
                exit_price_implicit = None
                try:
                    trades_implicit = _signed_request("GET", "/fapi/v3/userTrades", {
                        "symbol": sym, "limit": 50, "timestamp": now_ts_ms()
                    })
                    for trade in reversed(trades_implicit):
                        exit_price_implicit = float(trade["price"])
                        break
                except Exception:
                    pass
                if exit_price_implicit and old_entry_price > 0:
                    exit_price_implicit = safe_float(exit_price_implicit)
                    if old_direction == "UP":
                        pnl_pct_implicit = ((exit_price_implicit / old_entry_price) - 1) * 100
                    else:
                        pnl_pct_implicit = ((old_entry_price - exit_price_implicit) / old_entry_price) * 100
                else:
                    pnl_pct_implicit = None
                implicit_closed = {
                    "symbol": sym,
                    "direction": old_direction,
                    "strategy": old_pos.get("kind", "UNKNOWN"),
                    "tag": old_pos.get("tag", ""),
                    "entry_price": old_entry_price,
                    "exit_price": exit_price_implicit,
                    "pnl_pct": pnl_pct_implicit,
                    "power": old_pos.get("power"),
                    "open_time": old_pos.get("open_time"),
                    "close_time": now_local_iso(),
                    "exit_reason": "TP_OR_SL_HIT",
                    "market_state": old_pos.get("market_state", ""),
                    "conditions": old_pos.get("conditions", {}),
                    "max_profit": old_pos.get("max_profit", 0.0),
                    "max_loss": old_pos.get("max_loss", 0.0)
                }
                REAL_CLOSED.append(implicit_closed)
                safe_save(REAL_CLOSED_FILE, REAL_CLOSED)
                update_hourly_stats_from_closed_trade(implicit_closed)
                pnl_str_impl = f"{pnl_pct_implicit:.2f}" if pnl_pct_implicit is not None else "N/A"
                log(f"[REAL CLOSED - IMPLICIT] {sym} {old_direction} "
                    f"Strategy:{old_pos.get('kind','UNKNOWN')} PnL:{pnl_str_impl}% "
                    f"Exit:{exit_price_implicit} (TP/SL kapandı, yeni sinyal açılıyor)")

        # Track this position for later closure detection
        REAL_POSITIONS_TRACKER[sym] = {
            "symbol": sym,
            "direction": direction,
            "entry_price": entry_exec,
            "kind": kind,
            "tag": sig.get("tag", ""),
            "power": pwr,
            "open_time": now_local_iso(),
            "tp_target": tp_usd_used or tp_pct_used,
            "sl_target": sl_usd_used or sl_pct_used,
            "sl_ok": sl_ok,
            "market_state": sig.get("market_state", ""),
            "conditions": sig.get("conditions", {}),  # 📊 Store strategy condition parameters
            "max_profit": 0.0,  # Track maximum profit reached
            "max_loss": 0.0  # Track maximum loss (minimum unrealized PnL)
        }
        save_positions_tracker()  # Persist tracker to file
        
        return True  # Successfully opened position

    except Exception as e:
        log(f"[OPEN ERR]{sym}{e}")
        return False

# ===================== TRENDLOCK TEMİZLİK =====================

def _cleanup_trend_lock_expired():
    now_s=now_ts_s()
    expired=[sym for sym,t in TREND_LOCK_TIME.items() if now_s - t >= TRENDLOCK_EXPIRY_SEC]
    for sym in expired:
        TREND_LOCK.pop(sym,None); TREND_LOCK_TIME.pop(sym,None)
        log(f"[TRENDLOCK TIMEOUT] {sym} (6h cooldown bitti)")

# ===================== SİNYAL DÖNGÜSÜ / MAIN =====================

def auto_init_symbols():
    """
    Initialize trading symbols list.
    Only returns USDT-M PERPETUAL symbols with status TRADING, sorted by 24h quoteVolume.
    Validates against /fapi/v1/exchangeInfo before using ticker data.
    """
    try:
        # Step 1: build the validated set from exchangeInfo
        info = requests.get(BINANCE_FAPI + "/fapi/v1/exchangeInfo", timeout=10).json()
        valid = {
            s["symbol"] for s in info.get("symbols", [])
            if s.get("quoteAsset") == "USDT"
            and s.get("status") == "TRADING"
            and s.get("contractType") == "PERPETUAL"
        }

        # Step 2: fetch 24hr ticker and filter to only valid symbols
        try:
            ticker_response = requests.get(
                BINANCE_FAPI + "/fapi/v1/ticker/24hr", timeout=10
            ).json()
            usdt_tickers = [t for t in ticker_response if t.get("symbol") in valid]
            usdt_tickers.sort(
                key=lambda x: float(x.get("quoteVolume", 0)), reverse=True
            )
            symbols = [t["symbol"] for t in usdt_tickers]
        except Exception as e:
            log(f"[INIT SYMBOLS TICKER ERR] {e} — falling back to exchangeInfo set")
            symbols = sorted(valid)

        log(f"[SYMBOLS INIT] Loaded {len(symbols)} PERPETUAL USDT symbols (TRADING), sorted by volume")
        if symbols:
            log(f"[SYMBOLS INIT] Top 5 by volume: {symbols[:5]}")
        return symbols

    except Exception as e:
        log(f"[INIT SYMBOLS ERR] {e}")
        return []

def update_top_volume_symbols(all_symbols):
    """
    Update the global TOP_VOLUME_SYMBOLS list with top 25 by 24h volume.
    This list is used exclusively for on-chain strategy.
    
    Updates every 6 hours to avoid excessive API calls.
    """
    global TOP_VOLUME_SYMBOLS, TOP_VOLUME_LAST_UPDATE
    
    now = now_ts_s()
    
    # Update every 6 hours (21600 seconds)
    if now - TOP_VOLUME_LAST_UPDATE < 21600 and TOP_VOLUME_SYMBOLS:
        return
    
    try:
        log("[TOP VOLUME UPDATE] Fetching 24h volume rankings...")
        
        # Get 24h ticker data for volume
        ticker_url = "https://fapi.binance.com/fapi/v1/ticker/24hr"
        ticker_response = requests.get(ticker_url, timeout=15).json()
        
        # Create volume map
        volume_map = {}
        for t in ticker_response:
            symbol = t.get("symbol", "")
            if symbol.endswith("USDT"):
                volume_map[symbol] = float(t.get("quoteVolume", 0))
        
        # Filter to our trading symbols and sort
        valid_symbols = [s for s in all_symbols if s in volume_map]
        valid_symbols.sort(key=lambda x: volume_map[x], reverse=True)
        
        # Take top 25
        TOP_VOLUME_SYMBOLS = valid_symbols[:25]
        TOP_VOLUME_LAST_UPDATE = now
        
        log(f"[TOP VOLUME UPDATE] Top 25 coins: {TOP_VOLUME_SYMBOLS[:10]}...")
        log(f"[TOP VOLUME UPDATE] Top volume: ${volume_map.get(TOP_VOLUME_SYMBOLS[0], 0):,.0f}")
        
        # Send Telegram notification
        top5 = TOP_VOLUME_SYMBOLS[:5]
        top5_vols = [f"{s}: ${volume_map[s]:,.0f}" for s in top5]
        tg_send(f"📊 TOP 25 VOLUME UPDATE\n"
                f"On-chain strategy active for:\n" + "\n".join(top5_vols[:3]) + "\n"
                f"...and 22 more")
        
    except Exception as e:
        log(f"[TOP VOLUME UPDATE ERR] {e}")
        # Keep existing list on error
        if not TOP_VOLUME_SYMBOLS and all_symbols:
            # First-time fallback: use first 25 from all_symbols
            TOP_VOLUME_SYMBOLS = all_symbols[:25]
            log(f"[TOP VOLUME UPDATE] Fallback: Using first 25 symbols")

# ===================== GOOGLE SHEETS SIGNAL READER =====================

def open_limit_position(sym, direction, qty, price):
    """Place a GTC LIMIT order to open a position at a specific price."""
    side = "BUY" if direction == "UP" else "SELL"
    pos_side = "LONG" if direction == "UP" else "SHORT"
    price_str = format_price_by_tick(sym, round_to_tick(sym, price))
    res = _signed_request("POST", "/fapi/v1/order", {
        "symbol": sym, "side": side, "type": "LIMIT",
        "quantity": f"{qty}", "price": price_str,
        "timeInForce": "GTC", "positionSide": pos_side, "timestamp": now_ts_ms()
    })
    log(f"[LIMIT ORDER] {sym} {direction} price={price_str} qty={qty} orderId={res.get('orderId')}")
    return {"symbol": sym, "dir": direction, "qty": qty, "entry": price,
            "pos_side": pos_side, "order_id": res.get("orderId")}


def open_stop_market_position(sym, direction, qty, stop_price):
    """Place a STOP_MARKET order that triggers when price reaches stop_price."""
    side = "BUY" if direction == "UP" else "SELL"
    pos_side = "LONG" if direction == "UP" else "SHORT"
    stop_str = format_price_by_tick(sym, round_to_tick(sym, stop_price))
    res = _signed_request("POST", "/fapi/v1/order", {
        "symbol": sym, "side": side, "type": "STOP_MARKET",
        "quantity": f"{qty}", "stopPrice": stop_str,
        "positionSide": pos_side, "timestamp": now_ts_ms()
    })
    log(f"[STOP_MARKET ORDER] {sym} {direction} stopPrice={stop_str} qty={qty} orderId={res.get('orderId')}")
    return {"symbol": sym, "dir": direction, "qty": qty, "entry": stop_price,
            "pos_side": pos_side, "order_id": res.get("orderId")}


def futures_set_tp_at_price(sym, direction, tp_price):
    """Place a TAKE_PROFIT_MARKET algo order at an absolute TP price from the sheet."""
    try:
        f = get_symbol_filters(sym)
        minp = f["minPrice"]; maxp = f["maxPrice"]
        pos_side = "LONG" if direction == "UP" else "SHORT"
        side = "SELL" if direction == "UP" else "BUY"
        price = round_to_tick(sym, tp_price)
        price = max(float(minp), min(float(maxp), price))
        stop_str = format_price_by_tick(sym, price)
        if float(stop_str) <= 0:
            log(f"[TP AT PRICE ERR] {sym} tp={tp_price} rounds to 0")
            return False
        payload = {
            "symbol": sym, "side": side, "type": "TAKE_PROFIT_MARKET",
            "algoType": "CONDITIONAL", "triggerPrice": stop_str,
            "workingType": "MARK_PRICE", "closePosition": "true",
            "positionSide": pos_side, "timestamp": now_ts_ms()
        }
        _signed_request("POST", "/fapi/v1/algoOrder", payload)
        log(f"[TP AT PRICE OK] {sym} TAKE_PROFIT_MARKET triggerPrice={stop_str}")
        return True
    except Exception as e:
        log(f"[TP AT PRICE ERR] {sym} tp={tp_price} {e}")
        return False


def execute_sheet_trade(sig):
    """
    Execute a trade originating from the Google Sheets signal list.
    Differences from execute_real_trade():
      - Power check is bypassed (sheet operator takes responsibility).
      - Stop loss is never placed for sheet signals.
      - Order type (LIMIT vs STOP_MARKET) is determined automatically from the current
        market price: no sheet column is required.
      - Sets TP at the absolute price specified in the sheet.
    """
    sym       = sig["symbol"]
    direction = sig["dir"]
    entry     = sig["entry"]
    tp_price  = sig.get("tp", 0)
    order_type = sig.get("order_type", "AUTO").upper()

    # If order type was not specified in the sheet (AUTO), determine it from the
    # current market price:
    #   LONG:  entry < market price  → LIMIT  (wait for pullback to entry)
    #          entry >= market price → STOP_MARKET (breakout above current price)
    #   SHORT: entry > market price  → LIMIT  (wait for bounce to entry)
    #          entry <= market price → STOP_MARKET (breakdown below current price)
    if order_type == "AUTO":
        market_price = futures_get_price(sym)
        if not market_price or market_price <= 0:
            log(f"[SHEET TRADE SKIP] {sym}: could not fetch market price for auto order-type detection")
            return False
        if direction == "UP":
            order_type = "LIMIT" if entry < market_price else "STOP_MARKET"
        else:  # DOWN / SHORT
            order_type = "LIMIT" if entry > market_price else "STOP_MARKET"
        log(f"[SHEET] {sym}: auto order_type={order_type} (entry={entry}, market={market_price}, dir={direction})")

    # Only LIMIT and STOP_MARKET are permitted for sheet signals
    if order_type not in ("LIMIT", "STOP_MARKET"):
        log(f"[SHEET TRADE SKIP] {sym}: order_type '{order_type}' is not LIMIT or STOP_MARKET — skipping")
        return False

    # Guards: direction limits and duplicate/trend-lock checks still apply
    if not _can_direction(direction, "SHEET"):
        return False
    if _duplicate_or_locked(sym, direction):
        return False

    qty = calc_order_qty(sym, entry, PARAM["TRADE_SIZE_USDT"])
    if not qty or qty <= 0:
        log(f"[SHEET TRADE ERR] {sym} qty calculation failed")
        return False

    try:
        if order_type == "LIMIT":
            opened = open_limit_position(sym, direction, qty, entry)
            entry_exec = entry  # Fill price equals limit price for TP calculation
        else:  # STOP_MARKET (already validated above)
            opened = open_stop_market_position(sym, direction, qty, entry)
            entry_exec = entry

        # Set TP at the sheet-specified absolute price
        tp_ok = False
        if tp_price and tp_price > 0:
            tp_ok = futures_set_tp_at_price(sym, direction, tp_price)
        tp_note = f"TP:{tp_price}" if tp_ok else "TP: not set"

        # Stop loss is intentionally disabled for sheet signals
        sl_note = "SL: disabled"

        TREND_LOCK[sym] = direction
        TREND_LOCK_TIME[sym] = now_ts_s()
        log(f"[TRENDLOCK SET] {sym} {direction}")

        tg_send(
            f"📋 SHEET {sym} {direction} [{order_type}] qty:{qty}\n"
            f"Entry:{entry_exec}\n"
            f"{tp_note}\n{sl_note}\n"
            f"time:{now_local_iso()}"
        )

        AI_RL.append({
            "time": now_local_iso(), "symbol": sym, "dir": direction,
            "entry": entry_exec, "tp_ok": tp_ok, "sl_ok": False,
            "born_bar": sig.get("born_bar", 0),
            "early": False, "kind": "SHEET", "tag": sig.get("tag", ""),
            "order_type": order_type,
        })
        safe_save(AI_RL_FILE, AI_RL)

        REAL_POSITIONS_TRACKER[sym] = {
            "direction": direction, "kind": "SHEET", "entry": entry_exec,
            "qty": qty, "open_time": now_local_iso(), "order_type": order_type,
        }
        save_positions_tracker()
        return True

    except Exception as e:
        log(f"[SHEET TRADE ERR] {sym} {e}")
        log(f"[SHEET TRADE TRACE] {traceback.format_exc()}")
        return False


# Translation table for normalising Turkish diacritics before regex matching:
#   ş/Ş → s/S,  ö/Ö → o/O,  ü/Ü → u/U,  ı/İ → i/I
# Defined once at module level to avoid repeated object creation.
_TURKISH_NORMALIZATION_MAP = str.maketrans("şŞöÖüÜıİ", "sSoOuUiI")

# Number pattern used inside _parse_b_column:
# Matches a number like "0.00623" or "0,00623" (one optional decimal separator).
_B_COL_NUM_PAT = r"\d+(?:[,.]\d+)?"


def _parse_b_column(text):
    """
    Parse trading signal fields from a free-text B-column analysis cell.

    Recognised patterns (case-insensitive, Turkish/English):
        Giriş yönü: Short        → direction
        Yönü: Short / Yön: Short → direction (short label)
        Short / Long / Buy / Sell → direction (standalone keyword fallback)
        Giriş yeri: 0.00623      → entry price
        Giriş fiyatı: 0.00623    → entry price (alternative label)
        Giriş noktası: 0.00623   → entry price (alternative label)
        Giriş: 0.00623           → entry price (short label)
        Entry: 0.00623           → entry price (English)
        TP: 0.00580              → take-profit price
        T/P: 0.00580             → take-profit (slash variant)
        Hedef: 0.00580           → take-profit (Turkish "target")
        Take Profit: 0.00580     → take-profit (English)
        Stoploss: 0.00655        → stop-loss price (optional)

    Numbers may use either '.' or ',' as the decimal separator
    (e.g. "0,00623" is treated identically to "0.00623").

    Returns a dict with keys 'direction', 'entry', 'tp', 'sl' (sl may be absent),
    or None when any of the three required fields is missing.
    """
    # Work on a normalised copy for matching so that Turkish diacritics that
    # are sometimes missing in typed text (e.g. "giris yonu" vs "giriş yönü")
    # still match correctly.  Numeric values are extracted from this same
    # normalised string because digits and decimal separators are ASCII and are
    # unaffected by the translation.
    norm = text.translate(_TURKISH_NORMALIZATION_MAP)
    _NP = _B_COL_NUM_PAT

    def _num(s):
        """Normalise decimal separator: replace comma with dot."""
        return s.replace(",", ".")

    result = {}

    # ── Direction ──────────────────────────────────────────────────────────────
    # 1. "Giriş yönü: Short"  /  "Giris yonu: Short"  (full label)
    m = re.search(r'giris\s+yonu\s*:\s*(\S+)', norm, re.IGNORECASE)
    if m:
        result["direction"] = m.group(1).strip().upper()
    # 2. "Yönü: Short"  /  "Yön: Short"  (short label without "Giriş" prefix)
    if "direction" not in result:
        m = re.search(r'\byonu?\s*:\s*(\S+)', norm, re.IGNORECASE)
        if m:
            result["direction"] = m.group(1).strip().upper()
    # 3. Standalone keyword fallback — "Short", "Long", "Buy", "Sell"
    #    ("down"/"up" are intentionally excluded as they are too generic and
    #    could appear in normal analysis prose.)
    if "direction" not in result:
        m = re.search(r'\b(short|long|sell|buy)\b', norm, re.IGNORECASE)
        if m:
            result["direction"] = m.group(1).strip().upper()

    # ── Entry price ────────────────────────────────────────────────────────────
    # 1. "Giriş yeri: …"  /  "Giris yeri: …"  (full label)
    m = re.search(r'giris\s+yeri\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
    if m:
        result["entry"] = _num(m.group(1))
    # 2. "Giriş fiyatı: …"  /  "Giris fiyati: …"
    if "entry" not in result:
        m = re.search(r'giris\s+fiyati\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
        if m:
            result["entry"] = _num(m.group(1))
    # 3. "Giriş noktası: …"  /  "Giris noktasi: …"
    if "entry" not in result:
        m = re.search(r'giris\s+noktasi\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
        if m:
            result["entry"] = _num(m.group(1))
    # 4. Short form "Giriş: …"  /  "Entry: …"  (must come after longer forms)
    if "entry" not in result:
        m = re.search(r'(?:giris|entry)\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
        if m:
            result["entry"] = _num(m.group(1))

    # ── Take-profit ────────────────────────────────────────────────────────────
    # 1. "TP: …"  /  "T/P: …"
    m = re.search(r'\bT/?P\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
    if m:
        result["tp"] = _num(m.group(1))
    # 2. "Hedef: …"  (Turkish "target")
    if "tp" not in result:
        m = re.search(r'\bhedef\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
        if m:
            result["tp"] = _num(m.group(1))
    # 3. "Take Profit: …"  /  "TakeProfit: …"
    if "tp" not in result:
        m = re.search(r'\btake\s*profit\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
        if m:
            result["tp"] = _num(m.group(1))

    # ── Stop-loss (optional) ───────────────────────────────────────────────────
    m = re.search(r'stop(?:loss)?\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
    if m:
        result["sl"] = _num(m.group(1))

    if not all(k in result for k in ("direction", "entry", "tp")):
        return None
    return result


def parse_signal(signal_text: str) -> dict:
    """
    Parse a free-form trading signal message (e.g. from Telegram) and return
    a dict with the extracted fields.

    Supported format (Turkish labels, case-insensitive):
        2. MAGMAUSDT
        İşlem: evet
        Yön: long
        Giriş: 0.1350
        TP: 0.1480
        Stoploss: 0.1290

    Turkish diacritics (ş→s, ö→o, ü→u, ı→i, İ→I) are normalised before
    matching so that partially-typed labels still match correctly.
    Numbers may use either '.' or ',' as the decimal separator.

    Returns a dict:
        {
            "coin":      str  | None,   # e.g. "MAGMAUSDT"
            "direction": str  | None,   # "long" or "short"
            "entry":     float| None,
            "tp":        float| None,
        }
    All required fields must be present for a signal to be considered valid;
    callers should verify that none of the values are None before acting.
    """
    result = {
        "coin":      None,
        "direction": None,
        "entry":     None,
        "tp":        None,
    }

    # Normalise Turkish diacritics so that e.g. "Giriş" and "Giris" both match.
    norm = signal_text.translate(_TURKISH_NORMALIZATION_MAP)
    _NP  = _B_COL_NUM_PAT  # reuse existing number pattern (handles "," decimals)

    def _num(s: str) -> float:
        return float(s.replace(",", "."))

    # ── Coin (symbol) ──────────────────────────────────────────────────────────
    # Match the first occurrence of a token ending in USDT (e.g. "MAGMAUSDT").
    m = re.search(r"\b([A-Z0-9]+USDT)\b", signal_text, re.IGNORECASE)
    if m:
        result["coin"] = m.group(1).upper()

    # ── Direction ──────────────────────────────────────────────────────────────
    # "Yön: long"  /  "Yon: short"  (after Turkish normalisation → "yon")
    m = re.search(r'\byonu?\s*:\s*(long|short)\b', norm, re.IGNORECASE)
    if m:
        result["direction"] = m.group(1).lower()

    # ── Entry price ────────────────────────────────────────────────────────────
    # "Giriş: 0.1350"  /  "Giris: 0,1350"  (after normalisation → "giris")
    # Longer labels ("Giriş yeri:", "Giriş fiyatı:", "Giriş noktası:") take
    # precedence and are matched first so the short "giris:" variant acts as
    # a catch-all fallback — identical priority order to _parse_b_column.
    for pat in (
        r'giris\s+yeri\s*:\s*(' + _NP + r')',
        r'giris\s+fiyati\s*:\s*(' + _NP + r')',
        r'giris\s+noktasi\s*:\s*(' + _NP + r')',
        r'(?:giris|entry)\s*:\s*(' + _NP + r')',
    ):
        m = re.search(pat, norm, re.IGNORECASE)
        if m:
            result["entry"] = _num(m.group(1))
            break

    # ── Take-profit ────────────────────────────────────────────────────────────
    for pat in (
        r'\bT/?P\s*:\s*(' + _NP + r')',
        r'\bhedef\s*:\s*(' + _NP + r')',
        r'\btake\s*profit\s*:\s*(' + _NP + r')',
    ):
        m = re.search(pat, norm, re.IGNORECASE)
        if m:
            result["tp"] = _num(m.group(1))
            break

    # ── Stop-loss (optional) ───────────────────────────────────────────────────
    m = re.search(r'stop(?:loss)?\s*:\s*(' + _NP + r')', norm, re.IGNORECASE)
    if m:
        result["sl"] = _num(m.group(1))

    return result


# ==============================================================================
# ANTI-RATE-LIMIT ARCHITECTURE
# Provides: BinanceRateLimiter, BinanceRESTManager, SpotMarketCache,
#           SpotWebSocketManager, SpotScanCoordinator
# Goal: reduce REST weight usage and prevent -1003 IP ban errors.
# ==============================================================================

import random as _random
import websocket as _websocket_lib  # pip install websocket-client

# ── Config constants ─────────────────────────────────────────────────────────
REST_MIN_INTERVAL_SEC    = 0.12   # Minimum gap between any two REST calls (≈ 8 req/s)
REST_BAN_COOLDOWN_SEC    = 120    # How long to pause after -1003 / HTTP 429
REST_MAX_RETRIES         = 3      # Retries per request before giving up
REST_BACKOFF_BASE_SEC    = 1.0    # Exponential-backoff base
REST_BACKOFF_MAX_SEC     = 30.0   # Cap on backoff delay
TICKER_CACHE_TTL_SEC     = 30     # TTL for 24hr ticker snapshot
KLINE_CACHE_TTL_SEC      = 60     # TTL for kline snapshots
EXCHANGE_INFO_CACHE_TTL  = 3600   # TTL for exchange-info / symbol filters
WS_RECONNECT_DELAY_SEC   = 5      # Seconds before reconnecting a dropped WS
SHORTLIST_SIZE           = 5      # Max symbols for deep analysis per scan cycle

# ── Rate-limiter global state ─────────────────────────────────────────────────
_rl_lock              = threading.Lock()
_rl_last_request_ts   = 0.0       # Epoch seconds of last REST call
_rl_ban_until_ts      = 0.0       # Epoch seconds until which REST is banned
_rl_spot_scan_banned  = False     # True while spot-scan module is in cooldown


class BinanceRateLimiter:
    """
    Lightweight rate-limiter that:
    - enforces a minimum interval between requests
    - tracks global ban state
    - implements exponential back-off with jitter
    """

    @staticmethod
    def is_banned() -> bool:
        with _rl_lock:
            return time.time() < _rl_ban_until_ts

    @staticmethod
    def set_ban(duration_sec: float = REST_BAN_COOLDOWN_SEC, until_ts: float = None):
        global _rl_ban_until_ts, _rl_spot_scan_banned
        with _rl_lock:
            if until_ts:
                _rl_ban_until_ts = max(_rl_ban_until_ts, until_ts)
            else:
                _rl_ban_until_ts = max(_rl_ban_until_ts, time.time() + duration_sec)
            _rl_spot_scan_banned = True
            log(f"[REST PAUSE ACTIVE] until {datetime.fromtimestamp(_rl_ban_until_ts, tz=timezone.utc).isoformat()}")

    @staticmethod
    def clear_ban():
        global _rl_ban_until_ts, _rl_spot_scan_banned
        with _rl_lock:
            _rl_ban_until_ts = 0.0
            _rl_spot_scan_banned = False

    @staticmethod
    def wait_for_slot():
        """Block until the minimum inter-request interval has elapsed."""
        global _rl_last_request_ts
        with _rl_lock:
            elapsed = time.time() - _rl_last_request_ts
            gap = REST_MIN_INTERVAL_SEC - elapsed
        if gap > 0:
            time.sleep(gap)
        with _rl_lock:
            _rl_last_request_ts = time.time()

    @staticmethod
    def backoff_sleep(attempt: int):
        """Exponential back-off with jitter for retry logic."""
        delay = min(REST_BACKOFF_BASE_SEC * (2 ** attempt), REST_BACKOFF_MAX_SEC)
        jitter = _random.uniform(0, delay * 0.25)
        log(f"[RATE LIMIT BACKOFF] attempt {attempt}, sleeping {delay + jitter:.1f}s")
        time.sleep(delay + jitter)


class BinanceRESTManager:
    """
    Centralised REST wrapper for Binance public endpoints.

    Features:
    - Respects BinanceRateLimiter slot before every call
    - Retries with exponential back-off
    - Detects -1003 / HTTP 429 and activates global cooldown
    - Integrates with SpotMarketCache for TTL caching
    - Does NOT handle authenticated (signed) endpoints — those go through
      _signed_request() as before
    """

    def __init__(self, cache: "SpotMarketCache"):
        self._cache = cache

    def get(self, url: str, params: dict = None, cache_key: str = None,
            cache_ttl: float = None, timeout: int = 15) -> Optional[dict]:
        """
        HTTP GET with caching, retry, and ban detection.

        Args:
            url:       Full URL
            params:    Query parameters
            cache_key: If provided, check cache first; store result on success
            cache_ttl: TTL for this cache entry (seconds)
            timeout:   Request timeout in seconds

        Returns:
            Parsed JSON response or None on failure
        """
        # ── Cache hit ──────────────────────────────────────────────────
        if cache_key and self._cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                log(f"[CACHE HIT] {cache_key}")
                return cached
            log(f"[CACHE MISS] {cache_key}")

        # ── Global ban check ───────────────────────────────────────────
        if BinanceRateLimiter.is_banned():
            log(f"[REST COOLDOWN ACTIVE] skipping GET {url}")
            return None

        for attempt in range(REST_MAX_RETRIES):
            try:
                BinanceRateLimiter.wait_for_slot()
                r = requests.get(url, params=params, timeout=timeout)

                # ── Ban detection ──────────────────────────────────────
                if r.status_code == 429:
                    retry_after = float(r.headers.get("Retry-After", REST_BAN_COOLDOWN_SEC))
                    log(f"[RATE LIMIT BACKOFF] HTTP 429 — retry after {retry_after}s")
                    BinanceRateLimiter.set_ban(duration_sec=retry_after)
                    return None

                if r.status_code == 418:
                    log("[RATE LIMIT BACKOFF] HTTP 418 — IP auto-banned by Binance")
                    BinanceRateLimiter.set_ban(duration_sec=REST_BAN_COOLDOWN_SEC * 5)
                    return None

                if r.status_code != 200:
                    log(f"[REST ERR] {url} → HTTP {r.status_code}")
                    BinanceRateLimiter.backoff_sleep(attempt)
                    continue

                data = r.json()

                # ── -1003 detection ────────────────────────────────────
                if isinstance(data, dict) and data.get("code") in (-1003, -1015):
                    msg = data.get("msg", "")
                    log(f"[REST COOLDOWN ACTIVE] Binance -1003: {msg}")
                    # Try to parse "banned until" timestamp from the message
                    ban_until = None
                    import re as _re
                    m = _re.search(r"banned until (\d+)", msg)
                    if m:
                        ban_until = int(m.group(1)) / 1000.0  # ms → s
                    BinanceRateLimiter.set_ban(until_ts=ban_until)
                    return None

                # ── Cache store ────────────────────────────────────────
                if cache_key and self._cache and cache_ttl:
                    self._cache.set(cache_key, data, ttl=cache_ttl)

                return data

            except requests.exceptions.Timeout:
                log(f"[REST ERR] Timeout {url} attempt {attempt}")
                BinanceRateLimiter.backoff_sleep(attempt)
            except Exception as e:
                log(f"[REST ERR] {url} attempt {attempt}: {e}")
                BinanceRateLimiter.backoff_sleep(attempt)

        log(f"[REST ERR] all {REST_MAX_RETRIES} attempts failed for {url}")
        return None


class SpotMarketCache:
    """
    Thread-safe, TTL-based in-memory cache for market data.

    Stores arbitrary JSON-serialisable values keyed by a string.
    Entries expire after their individual TTL.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._store: Dict[str, dict] = {}  # key → {value, expires_at}

    def get(self, key: str):
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if time.time() > entry["expires_at"]:
                del self._store[key]
                return None
            return entry["value"]

    def set(self, key: str, value, ttl: float):
        with self._lock:
            self._store[key] = {"value": value, "expires_at": time.time() + ttl}

    def invalidate(self, key: str):
        with self._lock:
            self._store.pop(key, None)

    def update_ticker(self, symbol: str, ticker_data: dict):
        """Update a single symbol's ticker entry (from WebSocket stream)."""
        key = f"ws_ticker_{symbol}"
        with self._lock:
            self._store[key] = {"value": ticker_data,
                                 "expires_at": time.time() + TICKER_CACHE_TTL_SEC}

    def get_all_tickers(self) -> Dict[str, dict]:
        """Return all cached WebSocket ticker entries (not expired)."""
        now = time.time()
        with self._lock:
            return {
                k.replace("ws_ticker_", ""): v["value"]
                for k, v in self._store.items()
                if k.startswith("ws_ticker_") and v["expires_at"] > now
            }


# Module-level shared instances
_spot_cache = SpotMarketCache()
_rest_mgr: Optional["BinanceRESTManager"] = None  # initialised lazily below


def _get_rest_mgr() -> "BinanceRESTManager":
    global _rest_mgr
    if _rest_mgr is None:
        _rest_mgr = BinanceRESTManager(_spot_cache)
    return _rest_mgr


class SpotWebSocketManager:
    """
    Subscribes to the Binance *futures* 24-hr mini-ticker stream for all symbols
    and populates SpotMarketCache with live ticker data.

    Note: the scanner operates on USDT perpetual futures symbols (fstream.binance.com),
    not the spot market — 'Spot' in the class name refers to the scanner's role of
    providing real-time price snapshots, not the market type.

    This eliminates the need for repeated REST ticker calls.
    The all-market mini-ticker stream is a single connection that updates
    every second — far cheaper than polling /ticker/24hr via REST.
    """

    WS_URL = "wss://fstream.binance.com/ws/!miniTicker@arr"

    def __init__(self, cache: SpotMarketCache):
        self._cache = cache
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._ws = None

    def start(self):
        """Start the WebSocket listener in a background thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="SpotWS")
        self._thread.start()
        log("[WS] SpotWebSocketManager started")

    def stop(self):
        self._running = False
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass

    def _run(self):
        while self._running:
            try:
                self._ws = _websocket_lib.WebSocketApp(
                    self.WS_URL,
                    on_message=self._on_message,
                    on_error=self._on_error,
                    on_close=self._on_close,
                )
                self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as e:
                log(f"[WS ERR] SpotWebSocketManager: {e}")
            if self._running:
                log(f"[WS RECONNECTED] retrying in {WS_RECONNECT_DELAY_SEC}s")
                time.sleep(WS_RECONNECT_DELAY_SEC)

    def _on_message(self, ws, raw):
        try:
            items = json.loads(raw)
            if not isinstance(items, list):
                return
            for t in items:
                sym = t.get("s", "")
                if not sym.endswith("USDT"):
                    continue
                self._cache.update_ticker(sym, {
                    "symbol":              sym,
                    "priceChangePercent":  float(t.get("P", 0)),
                    "lastPrice":           float(t.get("c", 0)),
                    "quoteVolume":         float(t.get("q", 0)),
                    "highPrice":           float(t.get("h", 0)),
                    "lowPrice":            float(t.get("l", 0)),
                })
        except Exception as e:
            log(f"[WS PARSE ERR] {e}")

    def _on_error(self, ws, error):
        log(f"[WS ERR] {error}")

    def _on_close(self, ws, code, msg):
        log(f"[WS] Connection closed ({code}): {msg}")


# Module-level WebSocket manager (started by SpotScanCoordinator)
_spot_ws_mgr: Optional[SpotWebSocketManager] = None


class SpotScanCoordinator:
    """
    Orchestrates the spot (futures) scanner scan cycle.

    Architecture:
    - FULL mode:     WebSocket ticker + cached REST fallback
    - LIMITED mode:  WebSocket only, no extra kline refresh
    - COOLDOWN mode: skip all REST calls

    Workflow:
    1. Build candidate list from WebSocket cache (no REST)
    2. If cache is empty, fall back to a single cached REST ticker call
    3. Rank by |priceChangePercent| to get shortlist
    4. Fetch klines ONLY for shortlisted symbols (REST, with caching)
    5. Run detect_support_bounce_pattern / detect_dead_cat_bounce_pattern
    """

    MODES = ("FULL", "LIMITED", "COOLDOWN")

    def __init__(self, cache: SpotMarketCache, rest_mgr: BinanceRESTManager,
                 shortlist_size: int = SHORTLIST_SIZE):
        self._cache = cache
        self._rest = rest_mgr
        self._shortlist_size = shortlist_size
        self._mode = "FULL"
        self._last_scan_ts = 0.0

    @property
    def mode(self):
        # Auto-detect mode based on rate-limiter state
        if BinanceRateLimiter.is_banned():
            return "COOLDOWN"
        return self._mode

    def _get_all_tickers(self) -> list:
        """
        Return ticker list, preferring WebSocket cache then REST fallback.
        """
        ws_tickers = self._cache.get_all_tickers()
        if ws_tickers:
            log(f"[CACHE HIT] ws_ticker (all, {len(ws_tickers)} symbols)")
            return list(ws_tickers.values())

        # REST fallback (cached)
        url = f"{BINANCE_FAPI}/fapi/v1/ticker/24hr"
        data = self._rest.get(url, cache_key="ticker_24hr",
                              cache_ttl=TICKER_CACHE_TTL_SEC)
        if data and isinstance(data, list):
            return data
        return []

    def _get_klines_cached(self, symbol: str, interval: str,
                            limit: int) -> Optional[pd.DataFrame]:
        """Fetch klines for a symbol, using cache when available."""
        key = f"klines_{symbol}_{interval}_{limit}"
        cached = self._cache.get(key)
        if cached is not None:
            log(f"[CACHE HIT] klines {symbol}")
            return cached

        url = f"{BINANCE_FAPI}/fapi/v1/klines"
        raw = self._rest.get(url, params={"symbol": symbol, "interval": interval,
                                           "limit": limit},
                              cache_key=key, cache_ttl=KLINE_CACHE_TTL_SEC)
        if raw is None or not isinstance(raw, list):
            return None

        cols = ["open_time","open","high","low","close","volume",
                "close_time","quote_asset_volume","num_trades",
                "taker_buy_base","taker_buy_quote","ignore"]
        df = pd.DataFrame(raw, columns=cols)
        for c in ["open","high","low","close","volume","quote_asset_volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["open_time"]  = pd.to_datetime(df["open_time"],  unit="ms")
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")
        self._cache.set(key, df, ttl=KLINE_CACHE_TTL_SEC)
        return df

    def build_shortlist_gainers(self) -> list:
        """Return top SHORTLIST_SIZE gainers from cache."""
        tickers = self._get_all_tickers()
        if not tickers:
            return []

        excl = {"UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"}
        filtered = [
            t for t in tickers
            if isinstance(t.get("symbol"), str)
            and t["symbol"].endswith("USDT")
            and not any(e in t["symbol"] for e in excl)
            and (not VALID_FUTURES_SYMBOLS or t["symbol"] in VALID_FUTURES_SYMBOLS)
            and float(t.get("quoteVolume", 0)) > 1_000_000
        ]
        filtered.sort(key=lambda t: float(t.get("priceChangePercent", 0)), reverse=True)
        return filtered[:self._shortlist_size]

    def build_shortlist_losers(self) -> list:
        """Return top SHORTLIST_SIZE losers from cache."""
        tickers = self._get_all_tickers()
        if not tickers:
            return []

        excl = {"UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"}
        filtered = [
            t for t in tickers
            if isinstance(t.get("symbol"), str)
            and t["symbol"].endswith("USDT")
            and not any(e in t["symbol"] for e in excl)
            and (not VALID_FUTURES_SYMBOLS or t["symbol"] in VALID_FUTURES_SYMBOLS)
            and float(t.get("quoteVolume", 0)) > 1_000_000
        ]
        filtered.sort(key=lambda t: float(t.get("priceChangePercent", 0)))
        return filtered[:self._shortlist_size]

    def scan(self, interval: str = SPOT_INTERVAL,
             kline_limit: int = SPOT_KLINE_LIMIT) -> dict:
        """
        Run one scan cycle.

        Returns:
            dict with "gainers" and "losers" lists, each containing dicts
            with symbol, change_24h, and pattern (if detected).
        """
        now = time.time()
        mode = self.mode

        if mode == "COOLDOWN":
            log("[SPOT SCAN SKIPPED] REST cooldown active — no scan this cycle")
            return {"gainers": [], "losers": [], "mode": "COOLDOWN"}

        results = {"gainers": [], "losers": [], "mode": mode}

        # ── Gainers ───────────────────────────────────────────────────
        for t in self.build_shortlist_gainers():
            symbol = t["symbol"]
            change = round(float(t.get("priceChangePercent", 0)), 2)
            try:
                df = self._get_klines_cached(symbol, interval, kline_limit)
                if df is None:
                    log(f"[SPOT SCAN] {symbol}: kline fetch failed, skipping")
                    continue
                pattern = detect_support_bounce_pattern(df)
                results["gainers"].append({
                    "symbol":     symbol,
                    "change_24h": change,
                    "pattern":    pattern,
                })
            except Exception as e:
                log(f"[SPOT SCAN ERR] {symbol}: {e}")

        # ── Losers ────────────────────────────────────────────────────
        for t in self.build_shortlist_losers():
            symbol = t["symbol"]
            change = round(float(t.get("priceChangePercent", 0)), 2)
            try:
                df = self._get_klines_cached(symbol, interval, kline_limit)
                if df is None:
                    log(f"[SPOT SCAN LOSER] {symbol}: kline fetch failed, skipping")
                    continue
                pattern = detect_dead_cat_bounce_pattern(df)
                results["losers"].append({
                    "symbol":     symbol,
                    "change_24h": change,
                    "pattern":    pattern,
                })
            except Exception as e:
                log(f"[SPOT SCAN LOSER ERR] {symbol}: {e}")

        self._last_scan_ts = now
        return results


# Module-level coordinator (lazy init)
_scan_coord: Optional[SpotScanCoordinator] = None


def _get_scan_coord() -> SpotScanCoordinator:
    global _scan_coord, _spot_ws_mgr
    if _scan_coord is None:
        _scan_coord = SpotScanCoordinator(_spot_cache, _get_rest_mgr(), SHORTLIST_SIZE)
    if _spot_ws_mgr is None:
        try:
            _spot_ws_mgr = SpotWebSocketManager(_spot_cache)
            _spot_ws_mgr.start()
        except Exception as e:
            log(f"[WS] Could not start SpotWebSocketManager: {e}")
    return _scan_coord



# -----------------------------
# Spot scanner: top gainers + support-bounce pattern
# -----------------------------

def get_top_gainers_usdt(top_n=SPOT_TOP_N):
    # Use BinanceRESTManager with TTL cache to avoid duplicate ticker calls
    url = f"{BINANCE_FAPI}/fapi/v1/ticker/24hr"
    data = _get_rest_mgr().get(url, cache_key="ticker_24hr", cache_ttl=TICKER_CACHE_TTL_SEC)
    if data is None:
        return pd.DataFrame(columns=["symbol", "priceChangePercent", "quoteVolume"])
    if not isinstance(data, list):
        raise ValueError(f"Binance API unexpected response: {data}")

    df = pd.DataFrame(data)
    df["priceChangePercent"] = pd.to_numeric(df["priceChangePercent"], errors="coerce")
    df["quoteVolume"] = pd.to_numeric(df["quoteVolume"], errors="coerce")

    df = df[df["symbol"].str.endswith("USDT", na=False)]

    exclude_words = ["UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"]
    for word in exclude_words:
        df = df[~df["symbol"].str.contains(word, na=False)]

    if VALID_FUTURES_SYMBOLS:
        df = df[df["symbol"].isin(VALID_FUTURES_SYMBOLS)]

    df = df[df["quoteVolume"] > 1_000_000]

    # Filter out overextended coins (>15% 24h change in either direction)
    df = df[df["priceChangePercent"].abs() <= MAX_CHANGE_PCT]

    df = df.sort_values("priceChangePercent", ascending=False).head(top_n)
    return df[["symbol", "priceChangePercent", "quoteVolume"]].reset_index(drop=True)


def get_top_losers_usdt(top_n=10):
    # Reuses the same cached ticker call as get_top_gainers_usdt (CACHE HIT expected)
    url = f"{BINANCE_FAPI}/fapi/v1/ticker/24hr"
    data = _get_rest_mgr().get(url, cache_key="ticker_24hr", cache_ttl=TICKER_CACHE_TTL_SEC)
    if data is None:
        return pd.DataFrame(columns=["symbol", "priceChangePercent", "quoteVolume"])
    if not isinstance(data, list):
        raise ValueError(f"Binance API unexpected response: {data}")

    df = pd.DataFrame(data)
    df["priceChangePercent"] = pd.to_numeric(df["priceChangePercent"], errors="coerce")
    df["quoteVolume"] = pd.to_numeric(df["quoteVolume"], errors="coerce")

    df = df[df["symbol"].str.endswith("USDT", na=False)]

    exclude_words = ["UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"]
    for word in exclude_words:
        df = df[~df["symbol"].str.contains(word, na=False)]

    if VALID_FUTURES_SYMBOLS:
        df = df[df["symbol"].isin(VALID_FUTURES_SYMBOLS)]

    df = df[df["quoteVolume"] > 1_000_000]

    df = df.sort_values("priceChangePercent", ascending=True).head(top_n)
    return df[["symbol", "priceChangePercent", "quoteVolume"]].reset_index(drop=True)


def get_spot_klines(symbol, interval=SPOT_INTERVAL, limit=SPOT_KLINE_LIMIT):
    # Route through BinanceRESTManager for rate-limit protection and caching.
    # Uses futures endpoint (FAPI) — the scanner analyses futures symbols.
    cache_key = f"klines_{symbol}_{interval}_{limit}"
    url = f"{BINANCE_FAPI}/fapi/v1/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    data = _get_rest_mgr().get(url, params=params,
                               cache_key=cache_key, cache_ttl=KLINE_CACHE_TTL_SEC)
    if data is None:
        return None  # caller must handle None

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "num_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ]
    df = pd.DataFrame(data, columns=cols)

    numeric_cols = ["open", "high", "low", "close", "volume", "quote_asset_volume"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")

    return df


def detect_support_bounce_pattern(df):
    """
    Score-based support bounce detection (LONG signal).

    Scoring breakdown:
      impulse >= 8%          → +20  (>= 5% → +10)
      fib zone 0.382–0.618   → +20  (0.30–0.70 → +10)
      retracement <= 0.72    → +10  (<= 0.75   → +5)
      bounce confirmed       → +25  (2+ bounce candles → +12)
      volume above average   → +15
      EMA trend up           → +10

    Signal thresholds:
      score >= 70 → VALID
      score >= 55 → WATCHLIST
      else        → NONE

    Returns dict with signal/score/reasons/metrics plus flat keys for
    backward-compatible access by follow-up code.
    Returns None only when there is insufficient data to analyse.
    """
    if len(df) < 80:
        return None

    reasons: list = []
    score = 0

    d = df.copy().reset_index(drop=True)
    d["vol_ma20"] = d["volume"].rolling(20).mean()

    lookback = 60
    recent = d.iloc[-lookback:].copy().reset_index(drop=True)

    first_half = recent.iloc[:30]
    if first_half.empty:
        return None

    low_idx = first_half["low"].idxmin()
    swing_low = recent.loc[low_idx, "low"]

    after_low = recent.iloc[low_idx + 1:50]
    if after_low.empty:
        return None

    high_idx = after_low["high"].idxmax()
    swing_high = recent.loc[high_idx, "high"]

    impulse_pct = (swing_high - swing_low) / swing_low * 100

    # --- Impulse scoring (relaxed: 8% → 5%) ---
    impulse_ok = impulse_pct >= 5
    if impulse_pct >= 8:
        score += 20
    elif impulse_pct >= 5:
        score += 10
    else:
        reasons.append("impulse_weak")

    after_high = recent.iloc[high_idx + 1:]
    if len(after_high) < 3:
        last_c = recent.iloc[-1]
        c_range = float(last_c["high"]) - float(last_c["low"])
        c_body = abs(float(last_c["close"]) - float(last_c["open"]))
        body_ratio = (c_body / c_range) if c_range > 0 else 0.0
        vol_ma = float(last_c["vol_ma20"]) if pd.notna(last_c.get("vol_ma20")) and float(last_c["vol_ma20"]) > 0 else 0.0
        volume_ratio = (float(last_c["volume"]) / vol_ma) if vol_ma > 0 else 0.0
        return {
            "signal": "NONE",
            "score": round(score, 1),
            "reasons": reasons + ["insufficient_data"],
            "metrics": {"impulse_ok": impulse_ok, "fib_ok": False,
                        "bounce_ok": False, "volume_ok": False, "ema_ok": False},
            "swing_low": round(float(swing_low), 6),
            "swing_high": round(float(swing_high), 6),
            "impulse_pct": round(float(impulse_pct), 2),
            "pullback_low": round(float(swing_low), 6),
            "retracement_ratio": 0.0,
            "fib_382": 0.0, "fib_500": 0.0, "fib_618": 0.0,
            "last_close": round(float(recent.iloc[-1]["close"]), 6),
            "support_distance_pct": 0.0,
            "volume_ratio": round(float(volume_ratio), 3),
            "body_ratio": round(float(body_ratio), 3),
            "pattern": "IMPULSE -> FIB SUPPORT -> BOUNCE",
        }

    pullback_low = after_high["low"].min()

    fib_382 = swing_high - 0.382 * (swing_high - swing_low)
    fib_500 = swing_high - 0.500 * (swing_high - swing_low)
    fib_618 = swing_high - 0.618 * (swing_high - swing_low)
    fib_300 = swing_high - 0.300 * (swing_high - swing_low)
    fib_700 = swing_high - 0.700 * (swing_high - swing_low)

    retracement_ratio = (swing_high - pullback_low) / (swing_high - swing_low)

    # --- Fib zone scoring (relaxed: 0.382–0.618 → 0.30–0.70) ---
    in_support_zone_strict = fib_618 <= pullback_low <= fib_382
    in_support_zone_relaxed = fib_700 <= pullback_low <= fib_300
    fib_ok = in_support_zone_relaxed
    if in_support_zone_strict:
        score += 20
    elif in_support_zone_relaxed:
        score += 10
    else:
        reasons.append("fib_outside_zone")

    # --- Retracement ratio scoring (relaxed: 0.72 → 0.75) ---
    retracement_ok = retracement_ratio <= 0.75
    if retracement_ratio <= 0.72:
        score += 10
    elif retracement_ratio <= 0.75:
        score += 5
    else:
        reasons.append("retracement_too_deep")

    # --- Bounce confirmation: last 3–5 candles (relaxed from last 2) ---
    last1 = recent.iloc[-1]
    last2 = recent.iloc[-2]
    window = recent.iloc[-5:]
    bounce_candle_count = 0
    if len(window) >= 2:
        bounce_candle_count = sum(
            1 for i in range(1, len(window))
            if window.iloc[i]["close"] > window.iloc[i]["open"]
            and window.iloc[i]["close"] > window.iloc[i - 1]["close"]
        )
    bounce_primary = (
        last1["close"] > last1["open"]
        and last1["close"] > last2["close"]
        and last1["close"] > pullback_low * 1.01
    )
    bounce_ok = bounce_primary or bounce_candle_count >= 2
    if bounce_primary:
        score += 25
    elif bounce_candle_count >= 2:
        score += 12
    else:
        reasons.append("no_bounce_confirmation")

    # --- Volume scoring (optional: adds score, not required) ---
    vol_ok = (
        pd.notna(last1.get("vol_ma20"))
        and last1["volume"] >= last1["vol_ma20"] * 1.05
    )
    if vol_ok:
        score += 15
    else:
        reasons.append("volume_weak")

    # --- EMA trend confirmation (optional bonus) ---
    ema_ok = False
    try:
        closes = d["close"]
        ema20_val = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50_val = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        ema_ok = float(last1["close"]) > ema20_val and ema20_val > ema50_val
        if ema_ok:
            score += 10
    except Exception:
        pass

    score = round(min(score, 100), 1)

    if score >= 70:
        signal = "VALID"
    elif score >= 55:
        signal = "WATCHLIST"
    else:
        signal = "NONE"
        if not reasons:
            reasons.append("score_too_low")

    support_distance_pct = abs(float(last1["close"]) - float(fib_500)) / float(fib_500) * 100
    c_range = float(last1["high"]) - float(last1["low"])
    c_body = abs(float(last1["close"]) - float(last1["open"]))
    body_ratio = (c_body / c_range) if c_range > 0 else 0.0
    vol_ma = float(last1["vol_ma20"]) if pd.notna(last1.get("vol_ma20")) and float(last1["vol_ma20"]) > 0 else 0.0
    volume_ratio = (float(last1["volume"]) / vol_ma) if vol_ma > 0 else 0.0

    return {
        "signal": signal,
        "score": score,
        "reasons": reasons,
        "metrics": {
            "impulse_ok": impulse_ok,
            "fib_ok": fib_ok,
            "bounce_ok": bounce_ok,
            "volume_ok": vol_ok,
            "ema_ok": ema_ok,
        },
        # Flat keys preserved for backward-compatible access (follow-up code)
        "swing_low": round(float(swing_low), 6),
        "swing_high": round(float(swing_high), 6),
        "impulse_pct": round(float(impulse_pct), 2),
        "pullback_low": round(float(pullback_low), 6),
        "retracement_ratio": round(float(retracement_ratio), 3),
        "fib_382": round(float(fib_382), 6),
        "fib_500": round(float(fib_500), 6),
        "fib_618": round(float(fib_618), 6),
        "last_close": round(float(last1["close"]), 6),
        "support_distance_pct": round(float(support_distance_pct), 2),
        "volume_ratio": round(float(volume_ratio), 3),
        "body_ratio": round(float(body_ratio), 3),
        "pattern": "IMPULSE -> FIB SUPPORT -> BOUNCE",
    }


def detect_dead_cat_bounce_pattern(df):
    """
    Score-based dead-cat-bounce / rejection detection (SHORT signal).

    Scoring breakdown:
      impulse drop >= 8%     → +20  (>= 5% → +10)
      fib zone 0.382–0.618   → +20  (0.30–0.70 → +10)
      recovery ratio <= 0.72 → +10  (<= 0.75   → +5)
      rejection confirmed    → +25  (2+ rejection candles → +12)
      volume above average   → +15
      EMA trend down         → +10

    Signal thresholds:
      score >= 70 → VALID
      score >= 55 → WATCHLIST
      else        → NONE

    Returns dict with signal/score/reasons/metrics plus flat keys for
    backward-compatible access by follow-up code.
    Returns None only when there is insufficient data to analyse.
    """
    if len(df) < 80:
        return None

    reasons: list = []
    score = 0

    d = df.copy().reset_index(drop=True)
    d["vol_ma20"] = d["volume"].rolling(20).mean()

    lookback = 60
    recent = d.iloc[-lookback:].copy().reset_index(drop=True)

    first_half = recent.iloc[:30]
    if first_half.empty:
        return None

    # Downward impulse: peak then trough
    high_idx = first_half["high"].idxmax()
    swing_high = recent.loc[high_idx, "high"]

    after_high = recent.iloc[high_idx + 1:50]
    if after_high.empty:
        return None

    low_idx = after_high["low"].idxmin()
    swing_low = recent.loc[low_idx, "low"]

    impulse_pct = (swing_high - swing_low) / swing_high * 100

    # --- Impulse scoring (relaxed: 8% → 5%) ---
    impulse_ok = impulse_pct >= 5
    if impulse_pct >= 8:
        score += 20
    elif impulse_pct >= 5:
        score += 10
    else:
        reasons.append("impulse_weak")

    after_low = recent.iloc[low_idx + 1:]
    if len(after_low) < 3:
        last_c = recent.iloc[-1]
        c_range = float(last_c["high"]) - float(last_c["low"])
        c_body = abs(float(last_c["close"]) - float(last_c["open"]))
        body_ratio = (c_body / c_range) if c_range > 0 else 0.0
        vol_ma = float(last_c["vol_ma20"]) if pd.notna(last_c.get("vol_ma20")) and float(last_c["vol_ma20"]) > 0 else 0.0
        volume_ratio = (float(last_c["volume"]) / vol_ma) if vol_ma > 0 else 0.0
        return {
            "signal": "NONE",
            "score": round(score, 1),
            "reasons": reasons + ["insufficient_data"],
            "metrics": {"impulse_ok": impulse_ok, "fib_ok": False,
                        "bounce_ok": False, "volume_ok": False, "ema_ok": False},
            "swing_high": round(float(swing_high), 6),
            "swing_low": round(float(swing_low), 6),
            "impulse_pct": round(float(impulse_pct), 2),
            "bounce_high": round(float(swing_high), 6),
            "recovery_ratio": 0.0,
            "fib_382": 0.0, "fib_500": 0.0, "fib_618": 0.0,
            "last_close": round(float(recent.iloc[-1]["close"]), 6),
            "resistance_distance_pct": 0.0,
            "volume_ratio": round(float(volume_ratio), 3),
            "body_ratio": round(float(body_ratio), 3),
            "pattern": "DROP -> FIB RESISTANCE -> REJECTION",
        }

    bounce_high = after_low["high"].max()

    fib_382 = swing_low + 0.382 * (swing_high - swing_low)
    fib_500 = swing_low + 0.500 * (swing_high - swing_low)
    fib_618 = swing_low + 0.618 * (swing_high - swing_low)
    fib_300 = swing_low + 0.300 * (swing_high - swing_low)
    fib_700 = swing_low + 0.700 * (swing_high - swing_low)

    recovery_ratio = (bounce_high - swing_low) / (swing_high - swing_low)

    # --- Fib zone scoring (relaxed: 0.382–0.618 → 0.30–0.70) ---
    in_resistance_zone_strict = fib_382 <= bounce_high <= fib_618
    in_resistance_zone_relaxed = fib_300 <= bounce_high <= fib_700
    fib_ok = in_resistance_zone_relaxed
    if in_resistance_zone_strict:
        score += 20
    elif in_resistance_zone_relaxed:
        score += 10
    else:
        reasons.append("fib_outside_zone")

    # --- Recovery ratio scoring (relaxed: 0.72 → 0.75) ---
    retracement_ok = recovery_ratio <= 0.75
    if recovery_ratio <= 0.72:
        score += 10
    elif recovery_ratio <= 0.75:
        score += 5
    else:
        reasons.append("retracement_too_deep")

    # --- Rejection confirmation: last 3–5 candles (relaxed from last 2) ---
    last1 = recent.iloc[-1]
    last2 = recent.iloc[-2]
    window = recent.iloc[-5:]
    rejection_candle_count = 0
    if len(window) >= 2:
        rejection_candle_count = sum(
            1 for i in range(1, len(window))
            if window.iloc[i]["close"] < window.iloc[i]["open"]
            and window.iloc[i]["close"] < window.iloc[i - 1]["close"]
        )
    rejection_primary = (
        last1["close"] < last1["open"]
        and last1["close"] < last2["close"]
        and last1["close"] < bounce_high * 0.99
    )
    bounce_ok = rejection_primary or rejection_candle_count >= 2
    if rejection_primary:
        score += 25
    elif rejection_candle_count >= 2:
        score += 12
    else:
        reasons.append("no_rejection_confirmation")

    # --- Volume scoring (optional: adds score, not required) ---
    vol_ok = (
        pd.notna(last1.get("vol_ma20"))
        and last1["volume"] >= last1["vol_ma20"] * 1.05
    )
    if vol_ok:
        score += 15
    else:
        reasons.append("volume_weak")

    # --- EMA trend confirmation (optional bonus) ---
    ema_ok = False
    try:
        closes = d["close"]
        ema20_val = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50_val = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        ema_ok = float(last1["close"]) < ema20_val and ema20_val < ema50_val
        if ema_ok:
            score += 10
    except Exception:
        pass

    score = round(min(score, 100), 1)

    if score >= 70:
        signal = "VALID"
    elif score >= 55:
        signal = "WATCHLIST"
    else:
        signal = "NONE"
        if not reasons:
            reasons.append("score_too_low")

    resistance_distance_pct = abs(float(last1["close"]) - float(fib_500)) / float(fib_500) * 100
    c_range = float(last1["high"]) - float(last1["low"])
    c_body = abs(float(last1["close"]) - float(last1["open"]))
    body_ratio = (c_body / c_range) if c_range > 0 else 0.0
    vol_ma = float(last1["vol_ma20"]) if pd.notna(last1.get("vol_ma20")) and float(last1["vol_ma20"]) > 0 else 0.0
    volume_ratio = (float(last1["volume"]) / vol_ma) if vol_ma > 0 else 0.0

    return {
        "signal": signal,
        "score": score,
        "reasons": reasons,
        "metrics": {
            "impulse_ok": impulse_ok,
            "fib_ok": fib_ok,
            "bounce_ok": bounce_ok,
            "volume_ok": vol_ok,
            "ema_ok": ema_ok,
        },
        # Flat keys preserved for backward-compatible access (follow-up code)
        "swing_high": round(float(swing_high), 6),
        "swing_low": round(float(swing_low), 6),
        "impulse_pct": round(float(impulse_pct), 2),
        "bounce_high": round(float(bounce_high), 6),
        "recovery_ratio": round(float(recovery_ratio), 3),
        "fib_382": round(float(fib_382), 6),
        "fib_500": round(float(fib_500), 6),
        "fib_618": round(float(fib_618), 6),
        "last_close": round(float(last1["close"]), 6),
        "resistance_distance_pct": round(float(resistance_distance_pct), 2),
        "volume_ratio": round(float(volume_ratio), 3),
        "body_ratio": round(float(body_ratio), 3),
        "pattern": "DROP -> FIB RESISTANCE -> REJECTION",
    }


def detect_distribution_pattern(df, symbol: str = "",
                                 impulse_min_pct: float = DEFAULT_DISTRIBUTION_IMPULSE_PCT):
    """
    Detect pump → blow-off top / MM distribution / exit liquidity structure.

    Scoring breakdown:
      impulse >= impulse_min_pct (default 12%)  → +25  (>= half threshold → +12)
      peak candle has meaningful upper wick       → +20  (upper wick > body)
      volume spike at peak (> 1.5× avg)          → +20
      red follow-through: 1-3 candles after peak → +20  (1 candle → +10)
      rejection from peak >= 5%                  → +15  (>= 3% → +8)

    Signal thresholds:
      score >= 70 → DISTRIBUTION detected
      score >= 50 → WATCHLIST (weak distribution warning)
      else        → NONE

    Returns a dict (never None for data-sufficient frames):
    {
        "detected":      bool,
        "score":         int,
        "state":         "DISTRIBUTION" | "NONE",
        "bias":          "LONG_EXIT" | "SHORT_BIAS" | "NEUTRAL",
        "action":        "NO_LONG" | "WAIT_PULLBACK" | "LOOK_FOR_SHORT_CONFIRMATION",
        "impulse_pct":   float,
        "peak_price":    float,
        "last_price":    float,
        "rejection_pct": float,
        "wick_ratio":    float,
        "volume_ratio":  float,
        "reason":        str,
    }
    Returns None when there is insufficient data to analyse.
    """
    if df is None or len(df) < 20:
        return None

    reasons: list = []
    score = 0

    d = df.copy().reset_index(drop=True)
    d["vol_ma20"] = d["volume"].rolling(20).mean()

    # ── Look-back window: last 12 candles for structure detection ────────────
    lookback = min(12, len(d) - 1)
    window = d.iloc[-(lookback + 1):].copy().reset_index(drop=True)

    if len(window) < 6:
        return None

    # ── Step 1: Find the swing low and swing high (impulse leg) ──────────────
    # We look for: recent low → peak within the lookback window
    low_idx  = window["low"].idxmin()
    swing_low = float(window.loc[low_idx, "low"])

    # Peak must come AFTER the low
    after_low = window.iloc[low_idx:]
    if len(after_low) < 2:
        return None

    peak_idx_rel  = after_low["high"].idxmax()
    peak_price    = float(window.loc[peak_idx_rel, "high"])
    peak_candle   = window.loc[peak_idx_rel]

    impulse_pct = (peak_price - swing_low) / swing_low * 100 if swing_low > 0 else 0.0

    # ── Step 2: Impulse scoring ───────────────────────────────────────────────
    half_threshold = impulse_min_pct / 2.0
    if impulse_pct >= impulse_min_pct:
        score += 25
    elif impulse_pct >= half_threshold:
        score += 12
        reasons.append("impulse_below_threshold")
    else:
        reasons.append("impulse_too_weak")

    # ── Step 3: Upper wick ratio on peak candle ───────────────────────────────
    peak_open  = float(peak_candle["open"])
    peak_close = float(peak_candle["close"])
    peak_high  = float(peak_candle["high"])
    peak_low   = float(peak_candle["low"])

    candle_range = peak_high - peak_low
    body_size    = abs(peak_close - peak_open)
    upper_wick   = peak_high - max(peak_open, peak_close)

    wick_ratio = (upper_wick / body_size) if body_size > 0 else (upper_wick / (candle_range + 1e-12))

    if upper_wick > body_size and candle_range > 0:
        score += 20
    elif upper_wick > body_size * 0.5 and candle_range > 0:
        score += 10
        reasons.append("wick_moderate")
    else:
        reasons.append("wick_small")

    # ── Step 4: Volume spike at/near peak ────────────────────────────────────
    # Use peak candle's volume vs 20-bar rolling average computed on the window
    window["vol_ma20"] = window["volume"].rolling(20, min_periods=5).mean()
    peak_vol     = float(peak_candle["volume"])
    peak_vol_ma  = window.loc[peak_idx_rel, "vol_ma20"] if peak_idx_rel in window.index else float("nan")
    if pd.isna(peak_vol_ma) or peak_vol_ma <= 0:
        # Fallback: compare against mean of full window
        peak_vol_ma = float(window["volume"].mean()) or 1.0

    volume_ratio = peak_vol / peak_vol_ma if peak_vol_ma > 0 else 1.0

    if volume_ratio >= 1.5:
        score += 20
    elif volume_ratio >= 1.2:
        score += 10
        reasons.append("volume_moderate")
    else:
        reasons.append("volume_no_spike")

    # ── Step 5: Red follow-through candles after peak ─────────────────────────
    after_peak = window.iloc[peak_idx_rel + 1:peak_idx_rel + 4]  # 1-3 candles
    red_count  = 0
    if len(after_peak) > 0:
        red_count = sum(
            1 for _, c in after_peak.iterrows()
            if float(c["close"]) < float(c["open"])
            and float(c["close"]) < peak_price
        )
    if red_count >= 2:
        score += 20
    elif red_count == 1:
        score += 10
        reasons.append("followthrough_weak")
    else:
        reasons.append("no_followthrough")

    # ── Step 6: Rejection from peak ──────────────────────────────────────────
    last_price    = float(d.iloc[-1]["close"])
    rejection_pct = (peak_price - last_price) / peak_price * 100 if peak_price > 0 else 0.0

    if rejection_pct >= 5.0:
        score += 15
    elif rejection_pct >= 3.0:
        score += 8
        reasons.append("rejection_moderate")
    else:
        reasons.append("rejection_minimal")

    score = round(min(score, 100), 1)

    # ── Determine signal, state, bias, action ─────────────────────────────────
    if score >= 70:
        detected = True
        state    = "DISTRIBUTION"
        bias     = "LONG_EXIT"
        action   = "NO_LONG"
        if rejection_pct >= 8.0:
            action = "LOOK_FOR_SHORT_CONFIRMATION"
    elif score >= 50:
        detected = False
        state    = "NONE"
        bias     = "SHORT_BIAS"
        action   = "WAIT_PULLBACK"
        reasons.append("score_watchlist")
    else:
        detected = False
        state    = "NONE"
        bias     = "NEUTRAL"
        action   = "LOOK_FOR_SHORT_CONFIRMATION" if score >= DISTRIBUTION_WEAK_SCORE_THRESHOLD else "WAIT_PULLBACK"
        if not reasons:
            reasons.append("score_too_low")

    reason_str = ", ".join(reasons) if reasons else "all_checks_passed"

    # ── Log alert when distribution is confirmed ─────────────────────────────
    if detected and symbol:
        log(
            f"[DISTRIBUTION] {symbol} score={score} impulse={round(impulse_pct,1)}% "
            f"rejection={round(rejection_pct,1)}% wick_ratio={round(wick_ratio,2)} "
            f"vol_ratio={round(volume_ratio,2)} action={action}"
        )

    return {
        "detected":      detected,
        "score":         score,
        "state":         state,
        "bias":          bias,
        "action":        action,
        "impulse_pct":   round(float(impulse_pct), 2),
        "peak_price":    round(float(peak_price), 6),
        "last_price":    round(float(last_price), 6),
        "rejection_pct": round(float(rejection_pct), 2),
        "wick_ratio":    round(float(wick_ratio), 3),
        "volume_ratio":  round(float(volume_ratio), 3),
        "reason":        reason_str,
    }


# Distribution scoring threshold below which we suggest short confirmation instead of wait
DISTRIBUTION_WEAK_SCORE_THRESHOLD = 35

# Accumulation scoring threshold below which we suggest long confirmation instead of wait
ACCUMULATION_WEAK_SCORE_THRESHOLD = 35


# ---------------------------------------------------------------------------
# Accumulation detection helpers
# ---------------------------------------------------------------------------

def _detect_fake_breakdown_reclaim(window) -> bool:
    """
    Return True if any candle in *window* pierced below the prior candles'
    running low (wick below) but closed back above that prior low within
    the same candle (i.e. a wick-down / failed breakdown).
    """
    lows   = window["low"].values
    closes = window["close"].values
    for i in range(1, len(window)):
        prior_low = float(lows[:i].min())  # lowest low of all preceding candles
        if lows[i] < prior_low and closes[i] > prior_low:
            return True
    return False


def _detect_higher_low(window) -> bool:
    """
    Return True if the last local trough is higher than the prior local trough,
    suggesting a higher-low / dip-defense structure is forming.

    Uses a simple 3-candle pivot: candle[i] is a local low when
    low[i] < low[i-1] and low[i] < low[i+1].
    """
    lows = window["low"].values
    troughs = [i for i in range(1, len(lows) - 1) if lows[i] < lows[i - 1] and lows[i] < lows[i + 1]]
    return len(troughs) >= 2 and lows[troughs[-1]] > lows[troughs[-2]]


def _detect_lower_high_lower_low(window) -> bool:
    """
    Return True if the window shows a bearish descending structure where BOTH
    the most recent swing high is lower than the prior swing high AND the most
    recent swing low is lower than the prior swing low.

    When both conditions hold simultaneously the market is in a downtrend, not
    accumulation.
    """
    highs = window["high"].values
    lows  = window["low"].values

    swing_highs = [i for i in range(1, len(highs) - 1)
                   if highs[i] > highs[i - 1] and highs[i] > highs[i + 1]]
    swing_lows  = [i for i in range(1, len(lows)  - 1)
                   if lows[i]  < lows[i - 1]  and lows[i]  < lows[i + 1]]

    lower_high = len(swing_highs) >= 2 and highs[swing_highs[-1]] < highs[swing_highs[-2]]
    lower_low  = len(swing_lows)  >= 2 and lows[swing_lows[-1]]   < lows[swing_lows[-2]]

    return lower_high and lower_low


def _detect_continuous_rejection(window, min_candles: int = 3) -> bool:
    """
    Return True if at least *min_candles* of the last 5 candles show
    significant upper-wick rejection (upper wick > body * 1.5), indicating
    that price is being continuously pushed back down and not accumulating.
    """
    recent = window.iloc[-5:] if len(window) >= 5 else window
    rejection_count = 0
    for _, c in recent.iterrows():
        o      = float(c["open"])
        h      = float(c["high"])
        lo     = float(c["low"])
        cl     = float(c["close"])
        body        = abs(cl - o)
        upper_wick  = h - max(o, cl)
        candle_range = h - lo
        if candle_range > 0 and upper_wick > body * 1.5:
            rejection_count += 1
    return rejection_count >= min_candles


def _detect_base_formed(window, max_range_pct: float = 3.0) -> bool:
    """
    Return True if the last 4 candles have consolidated in a tight range
    (high-low range <= *max_range_pct* % of mid-price), indicating that a
    base has formed as a prerequisite for accumulation.
    """
    recent = window.iloc[-4:] if len(window) >= 4 else window
    if len(recent) < 2:
        return False
    recent_high = float(recent["high"].max())
    recent_low  = float(recent["low"].min())
    mid = (recent_high + recent_low) / 2.0
    if mid <= 0:
        return False
    range_pct = (recent_high - recent_low) / mid * 100
    return range_pct <= max_range_pct


def detect_accumulation_pattern(df, symbol: str = "",
                                 drop_min_pct: float = DEFAULT_ACCUMULATION_DROP_PCT):
    """
    Detect dump → base / MM accumulation / bottom-side absorption structure.

    This is the mirror-opposite of detect_distribution_pattern().

    Scoring breakdown:
      prior drop >= drop_min_pct (default 8%)  → +25  (>= half threshold → +12)
      trough candle has meaningful lower wick   → +20  (lower wick > body)
      volume stays active near lows (> 1.2×avg)→ +20
      green follow-through: 1-3 candles after
        trough                                  → +20  (1 candle → +10)
      recovery from trough >= 3%               → +15  (>= 1.5% → +8)
      fake breakdown reclaim detected           → bonus +10 (capped at 100)
      higher-low structure detected             → bonus +10 (capped at 100)

    Signal thresholds:
      score >= 70 → ACCUMULATION detected
      score >= 50 → WATCHLIST (weak accumulation warning)
      else        → NONE

    Returns a dict (never None for data-sufficient frames):
    {
        "detected":      bool,
        "score":         int,
        "state":         "ACCUMULATION" | "NONE",
        "bias":          "SHORT_EXIT" | "LONG_BIAS" | "NEUTRAL",
        "action":        "NO_SHORT" | "WAIT_BOUNCE" | "LOOK_FOR_LONG_CONFIRMATION",
        "drop_pct":      float,
        "trough_price":  float,
        "last_price":    float,
        "recovery_pct":  float,
        "wick_ratio":    float,
        "volume_ratio":  float,
        "ref_level":     float,
        "inv_level":     float,
        "reason":        str,
    }
    Returns None when there is insufficient data to analyse.
    """
    if df is None or len(df) < 20:
        return None

    reasons: list = []
    score = 0

    d = df.copy().reset_index(drop=True)
    d["vol_ma20"] = d["volume"].rolling(20).mean()

    # ── Look-back window: last 12 candles for structure detection ────────────
    lookback = min(12, len(d) - 1)
    window = d.iloc[-(lookback + 1):].copy().reset_index(drop=True)

    if len(window) < 6:
        return None

    # ── Step 1: Find the swing high and swing low (drop leg) ─────────────────
    # We look for: recent high → trough within the lookback window
    high_idx   = window["high"].idxmax()
    swing_high = float(window.loc[high_idx, "high"])

    # Trough must come AFTER the high
    after_high = window.iloc[high_idx:]
    if len(after_high) < 2:
        return None

    trough_idx_rel = after_high["low"].idxmin()
    trough_price   = float(window.loc[trough_idx_rel, "low"])
    trough_candle  = window.loc[trough_idx_rel]

    drop_pct = (swing_high - trough_price) / swing_high * 100 if swing_high > 0 else 0.0

    # Pre-compute price metrics used both in hard blocks and later in the flow
    last_price   = float(d.iloc[-1]["close"])
    recovery_pct = (last_price - trough_price) / trough_price * 100 if trough_price > 0 else 0.0
    ref_level    = round(float(trough_price) * 1.005, 6)   # just above trough = accumulation base
    inv_level    = round(float(trough_price) * 0.980, 6)   # 2% below trough = invalidation

    # ── HARD BLOCKS: conditions that unconditionally prevent accumulation ──────
    def _no_accum(reason_str: str) -> dict:
        return {
            "detected":     False,
            "score":        0,
            "state":        "NONE",
            "bias":         "NEUTRAL",
            "action":       "WAIT_BOUNCE",
            "drop_pct":     round(float(drop_pct), 2),
            "trough_price": round(float(trough_price), 6),
            "last_price":   round(float(last_price), 6),
            "recovery_pct": round(float(recovery_pct), 2),
            "wick_ratio":   0.0,
            "volume_ratio": 0.0,
            "ref_level":    ref_level,
            "inv_level":    inv_level,
            "reason":       reason_str,
        }

    if _detect_lower_high_lower_low(window):
        return _no_accum("hard_block:lower_high_and_lower_low")

    if _detect_continuous_rejection(window):
        return _no_accum("hard_block:continuous_rejection")

    if not _detect_base_formed(window):
        return _no_accum("hard_block:no_base_formed")

    if not _detect_higher_low(window):
        return _no_accum("hard_block:no_higher_low")
    # ─────────────────────────────────────────────────────────────────────────

    # ── Step 2: Drop scoring ──────────────────────────────────────────────────
    half_threshold = drop_min_pct / 2.0
    if drop_pct >= drop_min_pct:
        score += 25
    elif drop_pct >= half_threshold:
        score += 12
        reasons.append("drop_below_threshold")
    else:
        reasons.append("drop_too_weak")

    # ── Step 3: Lower wick ratio on trough candle ─────────────────────────────
    trough_open  = float(trough_candle["open"])
    trough_close = float(trough_candle["close"])
    trough_high  = float(trough_candle["high"])
    trough_low   = float(trough_candle["low"])

    candle_range = trough_high - trough_low
    body_size    = abs(trough_close - trough_open)
    lower_wick   = min(trough_open, trough_close) - trough_low

    wick_ratio = (lower_wick / body_size) if body_size > 0 else (lower_wick / (candle_range + 1e-12))

    if lower_wick > body_size and candle_range > 0:
        score += 20
    elif lower_wick > body_size * 0.5 and candle_range > 0:
        score += 10
        reasons.append("wick_moderate")
    else:
        reasons.append("wick_small")

    # ── Step 4: Volume stays active near lows ────────────────────────────────
    window["vol_ma20"] = window["volume"].rolling(20, min_periods=5).mean()
    trough_vol    = float(trough_candle["volume"])
    trough_vol_ma = window.loc[trough_idx_rel, "vol_ma20"] if trough_idx_rel in window.index else float("nan")
    if pd.isna(trough_vol_ma) or trough_vol_ma <= 0:
        trough_vol_ma = float(window["volume"].mean()) or 1.0

    volume_ratio = trough_vol / trough_vol_ma if trough_vol_ma > 0 else 1.0

    if volume_ratio >= 1.2:
        score += 20
    elif volume_ratio >= 0.9:
        score += 10
        reasons.append("volume_moderate")
    else:
        reasons.append("volume_low")

    # ── Step 5: Green follow-through candles after trough ────────────────────
    after_trough = window.iloc[trough_idx_rel + 1:trough_idx_rel + 4]  # 1-3 candles
    green_count  = 0
    if len(after_trough) > 0:
        green_count = sum(
            1 for _, c in after_trough.iterrows()
            if float(c["close"]) > float(c["open"])
            and float(c["close"]) > trough_price
        )
    if green_count >= 2:
        score += 20
    elif green_count == 1:
        score += 10
        reasons.append("followthrough_weak")
    else:
        reasons.append("no_followthrough")

    # ── Step 6: Recovery from trough ─────────────────────────────────────────
    # last_price and recovery_pct already computed above (before hard blocks)
    if recovery_pct >= 3.0:
        score += 15
    elif recovery_pct >= 1.5:
        score += 8
        reasons.append("recovery_moderate")
    else:
        reasons.append("recovery_minimal")

    # ── Step 7: Fake-breakdown reclaim bonus ─────────────────────────────────
    try:
        if _detect_fake_breakdown_reclaim(window):
            score += 10
            reasons.append("fake_breakdown_reclaim")
    except Exception:
        pass

    # ── Step 8: Higher-low structure bonus ───────────────────────────────────
    try:
        if _detect_higher_low(window):
            score += 10
            reasons.append("higher_low_detected")
    except Exception:
        pass

    score = round(min(score, 100), 1)

    # ref_level and inv_level already computed above (before hard blocks)

    # ── Determine signal, state, bias, action ────────────────────────────────
    if score >= 70:
        detected = True
        state    = "ACCUMULATION"
        bias     = "SHORT_EXIT"
        action   = "NO_SHORT"
        if recovery_pct >= 5.0:
            action = "LOOK_FOR_LONG_CONFIRMATION"
    elif score >= 50:
        detected = False
        state    = "NONE"
        bias     = "LONG_BIAS"
        action   = "WAIT_BOUNCE"
        reasons.append("score_watchlist")
    else:
        detected = False
        state    = "NONE"
        bias     = "NEUTRAL"
        action   = "LOOK_FOR_LONG_CONFIRMATION" if score >= ACCUMULATION_WEAK_SCORE_THRESHOLD else "WAIT_BOUNCE"
        if not reasons:
            reasons.append("score_too_low")

    reason_str = ", ".join(reasons) if reasons else "all_checks_passed"

    # ── Log alert when accumulation is confirmed ──────────────────────────────
    if detected and symbol:
        log(
            f"[ACCUMULATION] {symbol} score={score} drop={round(drop_pct,1)}% "
            f"recovery={round(recovery_pct,1)}% wick_ratio={round(wick_ratio,2)} "
            f"vol_ratio={round(volume_ratio,2)} action={action}"
        )

    return {
        "detected":     detected,
        "score":        score,
        "state":        state,
        "bias":         bias,
        "action":       action,
        "drop_pct":     round(float(drop_pct), 2),
        "trough_price": round(float(trough_price), 6),
        "last_price":   round(float(last_price), 6),
        "recovery_pct": round(float(recovery_pct), 2),
        "wick_ratio":   round(float(wick_ratio), 3),
        "volume_ratio": round(float(volume_ratio), 3),
        "ref_level":    ref_level,
        "inv_level":    inv_level,
        "reason":       reason_str,
    }


def check_spot_loser_followups():
    """
    For each loser coin previously detected with a dead-cat-bounce pattern,
    fetch the latest 15m candles and report whether the short setup is intact.
    Removes coins after SPOT_FOLLOWUP_CHECKS follow-up cycles.
    """
    global SPOT_LOSER_FOLLOWUP
    if not SPOT_LOSER_FOLLOWUP:
        return

    finished = []
    for symbol, info in list(SPOT_LOSER_FOLLOWUP.items()):
        try:
            df = get_spot_klines(symbol, SPOT_INTERVAL, SPOT_KLINE_LIMIT)
            if df is None or len(df) < 5:
                log(f"[SPOT LOSER FOLLOWUP] {symbol}: veri alınamadı, atlanıyor")
                continue

            last_close = float(df.iloc[-1]["close"])
            orig = info["pattern"]
            fib_382 = orig["fib_382"]
            fib_500 = orig["fib_500"]
            fib_618 = orig["fib_618"]
            swing_low = orig["swing_low"]
            bounce_high = orig["bounce_high"]
            check_no = SPOT_FOLLOWUP_CHECKS - info["remaining"] + 1

            if last_close <= swing_low:
                status = "🔻 Swing Low kırıldı! Güçlü düşüş devam ediyor."
                emoji = "🔴"
            elif last_close <= fib_382:
                status = "✅ Fib 38.2 altında — kısa yapı koruyor."
                emoji = "🔴"
            elif last_close <= fib_500:
                status = "🟡 Fib 38.2 üzerine çıktı, 50.0 altında — dikkatli takip."
                emoji = "🟡"
            elif last_close <= fib_618:
                status = "🟠 Fib 50.0 üzerine çıktı, 61.8 altında — zayıflama var."
                emoji = "🟠"
            elif last_close <= bounce_high:
                status = "🔴 Fib 61.8 üzerinde — direnç bölgesine yakın, dikkat!"
                emoji = "🔴"
            else:
                status = "⛔ Bounce tepe kırıldı — pattern geçersiz, setup çöktü."
                emoji = "⛔"

            change_24h = info.get("change_24h", 0)
            msg = (
                f"{emoji} SHORT TAKİP #{check_no}/{SPOT_FOLLOWUP_CHECKS} — {symbol}\n"
                f"📉 24s Değişim: %{change_24h}\n"
                f"💰 Güncel Kapanış: {last_close}\n"
                f"📐 Durum: {status}\n"
                f"Fib 38.2: {fib_382} | 50.0: {fib_500} | 61.8: {fib_618}\n"
                f"🔻 Swing Low: {swing_low} | 🎯 Bounce Tepe: {bounce_high}"
            )
            log(f"[SPOT LOSER FOLLOWUP] {symbol} check#{check_no}: last_close={last_close} — {status}")

            info["remaining"] -= 1
            if info["remaining"] <= 0:
                finished.append(symbol)

        except Exception as e:
            log(f"[SPOT LOSER FOLLOWUP ERR] {symbol}: {e}")

    for sym in finished:
        del SPOT_LOSER_FOLLOWUP[sym]
        log(f"[SPOT LOSER FOLLOWUP] {sym} takipten çıkarıldı ({SPOT_FOLLOWUP_CHECKS} kontrol tamamlandı)")


SPOT_SCANNER_LAST_RUN = 0  # Track last scan timestamp

# Follow-up tracking for coins where a pattern was detected.
# Structure: { symbol: {"detected_ts": float, "remaining": int, "pattern": dict, "change_24h": float} }
SPOT_PATTERN_FOLLOWUP: Dict[str, dict] = {}
SPOT_FOLLOWUP_CHECKS = 2  # Number of 15-minute closes to monitor after detection

# Follow-up tracking for loser coins (dead-cat bounce / SHORT pattern).
SPOT_LOSER_FOLLOWUP: Dict[str, dict] = {}


# ==============================================================================
# 📐 BREAKOUT SETUP STATE MACHINE
#
# Replaces "instant signal → alert" with a multi-stage pipeline:
#   TRACKING → (BREAKOUT_PENDING | FAKE_BREAKOUT) →
#   (RETEST_PENDING | OVEREXTENDED_NO_ENTRY) → CONFIRMED → WAIT_NEXT_BREAK
#
# Only ONE active setup per symbol at a time.  A symbol is locked after a
# setup is created and only unlocked when a brand-new swing structure forms.
# ==============================================================================

# Valid setup states
SETUP_STATES = {
    "IDLE",
    "TRACKING_LONG",
    "TRACKING_SHORT",
    "LONG_PENDING",
    "SHORT_PENDING",
    "BREAKOUT_PENDING",
    "RETEST_PENDING",
    "CONFIRMED_LONG",
    "CONFIRMED_SHORT",
    "FAKE_BREAKOUT_LONG",
    "FAKE_BREAKOUT_SHORT",
    "FAILED_LONG",
    "FAILED_SHORT",
    "REVERSED_TO_LONG",
    "REVERSED_TO_SHORT",
    "OVEREXTENDED_NO_ENTRY",
    "WAIT_NEXT_BREAK",
    "NO_TRADE",
    "DISTRIBUTION",
    "ACCUMULATION",
}

# Per-symbol active setup storage
# { symbol: { state, bias, swing_high, swing_low, reference_level, pullback_dip,
#             invalidation_level, created_at, last_update, confirmed, locked,
#             entry_allowed, trade_opened, last_state, pattern } }
ACTIVE_SETUPS: Dict[str, dict] = {}

# Per-symbol lock storage – prevents repeated signals inside the same structure
# { symbol: { direction, reason, lock_active } }
SYMBOL_LOCKS: Dict[str, dict] = {}

# Confirmation thresholds
SETUP_CONFIRM_CANDLES    = 2    # Number of closed 15m candles needed above/below reference
SETUP_OVEREXTEND_PCT     = 0.04 # 4 %: if price moved this far beyond reference, it is overextended
SETUP_FAKE_BODY_RATIO    = 0.30 # candle body / total range ratio below this → weak (fake breakout risk)
SETUP_MAX_TRACKING_HOURS = 4    # After this many hours without resolution, mark FAILED and lock
SETUP_INVALIDATION_BUFFER_PCT = 0.003  # 0.3 % buffer applied to invalidation levels
SETUP_CLEANUP_MINUTES    = 60   # Minutes after terminal state before removing setup from ACTIVE_SETUPS


# ── Shared elapsed-time helper ────────────────────────────────────────────────

def _elapsed_minutes_since(dt_str: str) -> float:
    """Return minutes elapsed since *dt_str* (ISO-8601).  Returns 9999 on error."""
    try:
        dt = datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds() / 60.0
    except Exception:
        return 9999.0


# ── Helper: fetch 15-minute klines for a symbol ──────────────────────────────

def _setup_get_klines_15m(symbol: str, limit: int = 50):
    """Return a DataFrame of the latest `limit` 15m candles for *symbol*.
    Returns None on any error so callers can skip gracefully."""
    try:
        df = get_spot_klines(symbol, "15m", limit)
        return df
    except Exception as e:
        log(f"[SETUP KLINES ERR] {symbol}: {e}")
        return None


# ── Core detection helpers ────────────────────────────────────────────────────

def detect_new_structure_break(symbol: str, setup: dict, df) -> bool:
    """
    Return True if price has formed a *new* swing structure that is meaningfully
    beyond the structure captured when the current setup was created.

    For a prior LONG setup  → new structure = new swing HIGH above the old swing_high.
    For a prior SHORT setup → new structure = new swing LOW  below the old swing_low.
    Also triggers for opposite-direction setups that have fully invalidated the
    previous structure.
    """
    if df is None or len(df) < 10:
        return False
    try:
        bias       = setup.get("bias", "")
        swing_high = float(setup.get("swing_high", 0))
        swing_low  = float(setup.get("swing_low",  0))
        closes     = df["close"].astype(float).tolist()
        highs      = df["high"].astype(float).tolist()
        lows       = df["low"].astype(float).tolist()

        if bias == "LONG":
            # A new higher swing high beyond the reference level
            recent_high = max(highs[-10:])
            return recent_high > swing_high * 1.005  # at least 0.5 % above
        elif bias == "SHORT":
            recent_low = min(lows[-10:])
            return recent_low < swing_low * 0.995
        # Unknown bias – allow reset
        return True
    except Exception as e:
        log(f"[DETECT STRUCT BREAK ERR] {symbol}: {e}")
        return False


def detect_confirmed_breakout(df, bias: str, reference_level: float,
                               n_candles: int = SETUP_CONFIRM_CANDLES) -> bool:
    """
    Return True only when the last *n_candles* **closed** 15m candles all
    closed on the correct side of *reference_level*.

    LONG  → all last n candles closed > reference_level
    SHORT → all last n candles closed < reference_level
    """
    if df is None or len(df) < n_candles + 1:
        return False
    try:
        # Use only fully-closed candles (exclude the last live one)
        closed = df["close"].astype(float).tolist()[:-1]
        recent = closed[-n_candles:]
        if len(recent) < n_candles:
            return False
        if bias == "LONG":
            return all(c > reference_level for c in recent)
        elif bias == "SHORT":
            return all(c < reference_level for c in recent)
        return False
    except Exception as e:
        log(f"[DETECT CONFIRMED BREAKOUT ERR]: {e}")
        return False


def detect_fake_breakout(df, bias: str, reference_level: float) -> bool:
    """
    Detect a fake (failed) breakout using the most recent closed candle:

    LONG fake breakout:
      - Previous candle closed above reference_level (or had a high above it)
      - Most-recent closed candle closed BACK BELOW reference_level
      - OR breakout candle body is weaker than SETUP_FAKE_BODY_RATIO

    SHORT fake breakout: mirror logic.
    """
    if df is None or len(df) < 4:
        return False
    try:
        closed = df.iloc[:-1]  # exclude live candle
        if len(closed) < 3:
            return False

        last   = closed.iloc[-1]
        prev   = closed.iloc[-2]

        last_close = float(last["close"])
        last_open  = float(last["open"])
        last_high  = float(last["high"])
        last_low   = float(last["low"])
        prev_close = float(prev["close"])

        candle_range = last_high - last_low
        body_size    = abs(last_close - last_open)
        body_ratio   = (body_size / candle_range) if candle_range > 0 else 0.0

        if bias == "LONG":
            prev_broke_above = prev_close > reference_level or float(prev["high"]) > reference_level
            close_back_below = last_close < reference_level
            weak_body        = (last_high > reference_level and body_ratio < SETUP_FAKE_BODY_RATIO
                                and last_close < reference_level)
            return prev_broke_above and (close_back_below or weak_body)

        elif bias == "SHORT":
            prev_broke_below = prev_close < reference_level or float(prev["low"]) < reference_level
            close_back_above = last_close > reference_level
            weak_body        = (last_low < reference_level and body_ratio < SETUP_FAKE_BODY_RATIO
                                and last_close > reference_level)
            return prev_broke_below and (close_back_above or weak_body)

        return False
    except Exception as e:
        log(f"[DETECT FAKE BREAKOUT ERR]: {e}")
        return False


def detect_fake_breakdown(df, reference_level: float) -> bool:
    """
    Detect a fake (failed) breakdown for a SHORT-tracked symbol.

    A fake breakdown occurs when:
      - A previous closed candle broke below *reference_level* (its low was
        below the level or it closed below the level), AND
      - The most-recent closed candle closed BACK ABOVE *reference_level*
        (price reclaimed the broken level), OR
      - The breakdown candle had a weak body (body/range < SETUP_FAKE_BODY_RATIO)
        AND its close was back above *reference_level*.

    This is the SHORT-direction mirror of ``detect_fake_breakout(df, "LONG", ref)``
    and is provided as a dedicated helper so callers can use an explicit, readable
    name when reasoning about short-side reversals.

    Parameters
    ----------
    df              : 15m klines DataFrame (most recent row = live candle)
    reference_level : the swing-low support level that was expected to hold

    Returns
    -------
    bool – True when a fake breakdown is confirmed on closed candles.
    """
    return detect_fake_breakout(df, "SHORT", reference_level)


def detect_retest_acceptance(df, bias: str, reference_level: float,
                              invalidation_level: float) -> bool:
    """
    Detect a healthy pullback-to-retest followed by acceptance.

    LONG: price pulled back toward reference_level from above, then closed
          back above reference_level (reaction from retest) – and still above
          invalidation_level.
    SHORT: mirror logic.
    """
    if df is None or len(df) < 5:
        return False
    try:
        closed = df.iloc[:-1]  # exclude live candle
        if len(closed) < 4:
            return False

        closes = closed["close"].astype(float).tolist()
        lows   = closed["low"].astype(float).tolist()
        highs  = closed["high"].astype(float).tolist()

        last_close  = closes[-1]
        prev_close  = closes[-2]

        if bias == "LONG":
            # prev candle dipped toward reference_level (retest) but closed above invalidation
            dipped_to_ref = lows[-2] <= reference_level * 1.002  # within 0.2% of reference
            still_valid   = last_close > invalidation_level
            accepted_back = last_close > reference_level
            return dipped_to_ref and still_valid and accepted_back

        elif bias == "SHORT":
            bounced_to_ref = highs[-2] >= reference_level * 0.998
            still_valid    = last_close < invalidation_level
            accepted_back  = last_close < reference_level
            return bounced_to_ref and still_valid and accepted_back

        return False
    except Exception as e:
        log(f"[DETECT RETEST ACCEPTANCE ERR]: {e}")
        return False


def detect_retest_hold_after_impulse(
    klines,
    breakout_level: float,
    symbol: str = None,
    tf: str = "15m",
) -> dict:
    """
    Validate whether price returning to a breakout level after an impulse/pump
    constitutes a genuine retest-and-hold, a failed retest, or is still pending.

    PRECONDITION: An impulse / breakout must already have been detected upstream.
    This function must NOT be called standalone to generate random retest signals.

    Parameters
    ----------
    klines        : list of OHLCV rows [[open_time, open, high, low, close, volume], ...]
    breakout_level: structural level that was broken (swing high for LONG)
    symbol        : optional symbol name (for logging / Telegram messages)
    tf            : timeframe label (informational only, default "15m")

    Returns
    -------
    dict:
        detected       – True only when RETEST_HOLD confirmed
        state          – "RETEST_HOLD" | "FAILED_RETEST" | "RETEST_PENDING" | "NONE"
        action         – "CONFIRM_LONG" | "WAIT" | "NO_ENTRY"
        breakout_level – the level passed in (float)
        retest_low     – lowest low of the retest candidate candle (float | None)
        retest_close   – close of the retest candidate candle (float | None)
        tolerance_pct  – RETEST_TOLERANCE_PCT value used
        bounce_pct     – % bounce from retest low to current close (float)
        hold_score     – composite hold-quality score 0–100
        valid          – True when hold_score >= 70
        reason         – human-readable explanation string

    Scoring breakdown (max 100):
        +20 candle low touched tolerance band
        +25 close came back above breakout_level
        +15 lower wick / rejection candle (doji or wick >= 50 % of body)
        +20 all next RETEST_CONFIRM_CANDLES candles closed above retest close
             (partial credit +10 if at least one follow-through candle closed higher)
        +20 bounce from retest low >= RETEST_MIN_BOUNCE_PCT %
    """
    _sym = symbol or "UNKNOWN"
    _null = {
        "detected":       False,
        "state":          "NONE",
        "action":         "NO_ENTRY",
        "breakout_level": round(float(breakout_level), 8),
        "retest_low":     None,
        "retest_close":   None,
        "tolerance_pct":  RETEST_TOLERANCE_PCT,
        "bounce_pct":     0.0,
        "hold_score":     0,
        "valid":          False,
        "reason":         "Insufficient data",
    }

    if not klines or len(klines) < 5 or breakout_level <= 0:
        return _null

    try:
        # ── Parse OHLCV from kline rows ───────────────────────────────────────
        opens  = [float(k[1]) for k in klines]
        highs  = [float(k[2]) for k in klines]
        lows   = [float(k[3]) for k in klines]
        closes = [float(k[4]) for k in klines]

        # Exclude the live (still-forming) candle
        if len(closes) >= 2:
            opens  = opens[:-1]
            highs  = highs[:-1]
            lows   = lows[:-1]
            closes = closes[:-1]

        if len(closes) < 4:
            return {**_null, "reason": "Not enough closed candles"}

        # ── Tolerance band around breakout level ──────────────────────────────
        upper_band         = breakout_level * (1 + RETEST_TOLERANCE_PCT / 100)
        lower_band         = breakout_level * (1 - RETEST_TOLERANCE_PCT / 100)
        invalidation_level = breakout_level * (1 - RETEST_MAX_INVALIDATION_PCT / 100)

        # ── Search recent closed candles for a retest candidate ───────────────
        # A retest candidate is a candle whose low entered the tolerance band
        # (or whose close is still within the band) after a breakout above.
        lookback  = min(10, len(closes))
        retest_idx   = None
        retest_low   = None
        retest_close = None

        for i in range(len(closes) - 1, max(0, len(closes) - lookback - 1) - 1, -1):
            c = closes[i]
            l = lows[i]
            # Candle touched tolerance band from above: low <= upper_band AND
            # either low or close is still within or above the lower_band.
            touched_band = l <= upper_band and (l >= lower_band or c >= lower_band)
            if touched_band:
                retest_idx   = i
                retest_low   = l
                retest_close = c
                break

        if retest_idx is None:
            return {**_null, "reason": "No retest candidate found within lookback"}

        # ── Invalidation check: price sank too far below breakout level ───────
        if retest_low < invalidation_level:
            bounce_pct = 0.0
            if retest_low > 0:
                bounce_pct = (retest_close - retest_low) / retest_low * 100

            msg = (
                f"🚫 FAILED RETEST — {_sym}\n"
                f"Breakout: {breakout_level}\n"
                f"Retest Low: {retest_low}\n"
                f"State: RETEST_PENDING → FAILED_RETEST\n"
                f"Action: NO_ENTRY\n"
                f"Reason: Price lost breakout level and failed to reclaim it."
            )
            log(
                f"[RETEST HOLD] {_sym} {tf}: FAILED_RETEST "
                f"breakout={breakout_level} retest_low={retest_low} "
                f"invalidation={round(invalidation_level, 8)}"
            )
            return {
                "detected":       False,
                "state":          "FAILED_RETEST",
                "action":         "NO_ENTRY",
                "breakout_level": round(float(breakout_level), 8),
                "retest_low":     round(float(retest_low), 8),
                "retest_close":   round(float(retest_close), 8),
                "tolerance_pct":  RETEST_TOLERANCE_PCT,
                "bounce_pct":     round(bounce_pct, 4),
                "hold_score":     0,
                "valid":          False,
                "reason":         "Price lost breakout level and failed to reclaim it.",
            }

        # ── Composite hold-quality scoring ────────────────────────────────────
        score         = 0
        score_reasons = []

        # +20: candle low touched the tolerance band (from above)
        if lower_band <= retest_low <= upper_band:
            score += 20
            score_reasons.append("band_touch")

        # +25: retest candle closed back above breakout_level
        if retest_close >= breakout_level:
            score += 25
            score_reasons.append("close_above_level")

        # +15: lower wick / rejection candle (lower wick >= 50 % of body,
        #       or doji/spinning-top with meaningful lower wick)
        o = opens[retest_idx]
        c = closes[retest_idx]
        l = lows[retest_idx]
        body       = abs(c - o)
        lower_wick = min(o, c) - l
        if lower_wick > 0 and (body == 0 or lower_wick >= body * 0.5):
            score += 15
            score_reasons.append("lower_wick_rejection")

        # +20: next RETEST_CONFIRM_CANDLES candles all closed above retest close
        follow_start   = retest_idx + 1
        follow_end     = min(retest_idx + 1 + RETEST_CONFIRM_CANDLES, len(closes))
        follow_candles = closes[follow_start:follow_end]
        if follow_candles:
            if all(fc > retest_close for fc in follow_candles):
                score += 20
                score_reasons.append("follow_through")
            elif any(fc > retest_close for fc in follow_candles):
                score += 10
                score_reasons.append("partial_follow_through")

        # +20: bounce from retest low to current close >= RETEST_MIN_BOUNCE_PCT %
        bounce_pct = 0.0
        if retest_low and retest_low > 0:
            bounce_pct = (closes[-1] - retest_low) / retest_low * 100
        if bounce_pct >= RETEST_MIN_BOUNCE_PCT:
            score += 20
            score_reasons.append("bounce_confirmed")

        # ── Determine outcome ─────────────────────────────────────────────────
        if score >= 70:
            state    = "RETEST_HOLD"
            action   = "CONFIRM_LONG"
            detected = True
            valid    = True
            reason   = "Breakout level retested and held within tolerance band."
            msg = (
                f"✅ RETEST HOLD — {_sym}\n"
                f"Breakout: {breakout_level}\n"
                f"Retest Low: {retest_low}\n"
                f"Bounce: {round(bounce_pct, 2)}%\n"
                f"State: RETEST_PENDING → RETEST_HOLD\n"
                f"Action: CONFIRM_LONG\n"
                f"Reason: {reason}"
            )
            log(
                f"[RETEST HOLD] ✅ {_sym} {tf}: RETEST_HOLD "
                f"score={score} bounce={round(bounce_pct, 2)}% "
                f"breakout={breakout_level} retest_low={retest_low} "
                f"reasons={score_reasons}"
            )
            try:
                pass  # Suppressed: only CONFIRMED_LONG is sent to Telegram
            except Exception:
                pass
        else:
            state    = "RETEST_PENDING"
            action   = "WAIT"
            detected = False
            valid    = False
            reason   = (
                f"Retest candidate found but hold score insufficient "
                f"(score={score}/100, need 70). Criteria met: {score_reasons}"
            )
            log(
                f"[RETEST HOLD] ⏳ {_sym} {tf}: RETEST_PENDING "
                f"score={score}/100 breakout={breakout_level} "
                f"retest_low={retest_low} reasons={score_reasons}"
            )

        return {
            "detected":       detected,
            "state":          state,
            "action":         action,
            "breakout_level": round(float(breakout_level), 8),
            "retest_low":     round(float(retest_low), 8),
            "retest_close":   round(float(retest_close), 8),
            "tolerance_pct":  RETEST_TOLERANCE_PCT,
            "bounce_pct":     round(bounce_pct, 4),
            "hold_score":     score,
            "valid":          valid,
            "reason":         reason,
        }

    except Exception as e:
        log(f"[RETEST HOLD ERR] {_sym}: {e}")
        return {**_null, "reason": f"Exception: {e}"}


def is_overextended_breakout(df, bias: str, reference_level: float) -> bool:
    """
    Return True when price has moved too far beyond reference_level without
    pulling back.  Entering such a move chases extended candles.

    Uses the last closed candle close price vs reference_level.
    """
    if df is None or len(df) < 2:
        return False
    try:
        closed_price = float(df.iloc[-2]["close"])  # last closed candle
        if reference_level <= 0:
            return False
        if bias == "LONG":
            move_pct = (closed_price - reference_level) / reference_level
            return move_pct > SETUP_OVEREXTEND_PCT
        elif bias == "SHORT":
            move_pct = (reference_level - closed_price) / reference_level
            return move_pct > SETUP_OVEREXTEND_PCT
        return False
    except Exception as e:
        log(f"[IS OVEREXTENDED ERR]: {e}")
        return False


def should_lock_symbol(symbol: str, bias: str) -> bool:
    """
    Return True when symbol already has an active lock for *bias* direction.
    Also returns True when a TRACKING/PENDING/CONFIRMED setup already exists.
    """
    lock = SYMBOL_LOCKS.get(symbol)
    if lock and lock.get("lock_active"):
        return True
    setup = ACTIVE_SETUPS.get(symbol)
    if setup:
        state = setup.get("state", "IDLE")
        active_states = {
            "TRACKING_LONG", "TRACKING_SHORT",
            "BREAKOUT_PENDING",
            "RETEST_PENDING",
            "CONFIRMED_LONG", "CONFIRMED_SHORT",
            "OVEREXTENDED_NO_ENTRY",
        }
        if state in active_states:
            return True
    return False


def should_unlock_symbol(symbol: str, df) -> bool:
    """
    Return True when conditions are met to clear the symbol lock and allow a
    fresh setup.

    Conditions (any of):
    1. A new meaningful swing structure forms beyond the old setup levels.
    2. The previous setup has been fully resolved (FAILED / FAKE / WAIT_NEXT_BREAK)
       AND enough time has passed (≥ 2 × 15m = 30 min).
    """
    setup = ACTIVE_SETUPS.get(symbol)
    if not setup:
        return True  # no setup → no reason to stay locked

    state = setup.get("state", "IDLE")
    finished_states = {
        "FAILED_LONG", "FAILED_SHORT",
        "FAKE_BREAKOUT_LONG", "FAKE_BREAKOUT_SHORT",
        "WAIT_NEXT_BREAK",
        "NO_TRADE",
        "OVEREXTENDED_NO_ENTRY",
    }

    if state in finished_states:
        elapsed_min = _elapsed_minutes_since(setup.get("last_update", ""))

        if elapsed_min >= 30:
            if detect_new_structure_break(symbol, setup, df):
                return True

    return False


def _setup_transition(symbol: str, new_state: str, extra: dict = None):
    """
    Apply a state transition and log it.  Only sends a Telegram notification
    when the state actually changes.
    """
    setup = ACTIVE_SETUPS.get(symbol)
    if setup is None:
        return

    old_state = setup.get("state", "IDLE")
    if old_state == new_state:
        # No change – update timestamp silently
        setup["last_update"] = now_local_iso()
        return

    setup["last_state"] = old_state
    setup["state"]      = new_state
    setup["last_update"] = now_local_iso()
    if extra:
        setup.update(extra)

    bias     = setup.get("bias", "")
    ref      = setup.get("reference_level", 0)
    inv      = setup.get("invalidation_level", 0)

    # Emoji map for state transitions
    emoji_map = {
        "TRACKING_LONG":           "🟡 TRACKING LONG",
        "TRACKING_SHORT":          "🟡 TRACKING SHORT",
        "LONG_PENDING":            "🟡 LONG PENDING",
        "SHORT_PENDING":           "🟡 SHORT PENDING",
        "BREAKOUT_PENDING":        "⏳ BREAKOUT PENDING",
        "RETEST_PENDING":          "🔄 RETEST PENDING",
        "CONFIRMED_LONG":          "✅ CONFIRMED LONG",
        "CONFIRMED_SHORT":         "✅ CONFIRMED SHORT",
        "FAKE_BREAKOUT_LONG":      "🚫 FAKE BREAKOUT LONG",
        "FAKE_BREAKOUT_SHORT":     "🚫 FAKE BREAKOUT SHORT",
        "FAILED_LONG":             "❌ FAILED LONG",
        "FAILED_SHORT":            "❌ FAILED SHORT",
        "REVERSED_TO_LONG":        "🔄🟢 REVERSED TO LONG",
        "REVERSED_TO_SHORT":       "🔄🔴 REVERSED TO SHORT",
        "OVEREXTENDED_NO_ENTRY":   "⚡ OVEREXTENDED – NO ENTRY",
        "WAIT_NEXT_BREAK":         "🔒 WAIT NEXT BREAK",
        "NO_TRADE":                "⛔ NO TRADE",
        "DISTRIBUTION":            "🚫 DISTRIBUTION DETECTED",
        "ACCUMULATION":            "🟢 ACCUMULATION DETECTED",
    }
    label = emoji_map.get(new_state, new_state)

    msg = (
        f"{label} — {symbol}\n"
        f"Bias: {bias}  |  State: {old_state} → {new_state}\n"
        f"Ref: {ref}  |  Inv: {inv}\n"
        f"time: {now_local_iso()}"
    )
    if new_state == "CONFIRMED_LONG":
        tg_send(f"{msg}{get_real_window_warning_note()}")
        if _has_recent_pre_signal(symbol, PRE_SIGNAL_COOLDOWN_HOURS):
            tg_send(f"ℹ️ {symbol}: Bu coin daha önce PRE-SIGNAL vermişti.")
            # Keep existing Turkish message unchanged and append the requested v2 note.
            tg_send("ℹ️ Previously generated PRE-SIGNAL")
        try:
            klines_list = futures_get_klines(symbol, "15m", 120)
            current_price = float(klines_list[-1][4]) if klines_list else None
            if current_price:
                confidence = 70
                reason = "CONFIRMED_LONG signal — immediate entry at current price"
                signal_iso = _vt_now_iso()
                pre_signal_record = build_pre_signal_record(
                    symbol=symbol,
                    direction="LONG",
                    setup=setup,
                    klines_15m=klines_list,
                    signal_price=current_price,
                    signal_time_iso=signal_iso,
                )
                if pre_signal_record.get("pre_4h"):
                    append_pre_signal_context(pre_signal_record)

                # --- Momentum score & hybrid entry decision ---
                try:
                    df_kl = pd.DataFrame(
                        klines_list,
                        columns=["open_time","open","high","low","close","volume",
                                 "close_time","quote_vol","trades","taker_buy_base",
                                 "taker_buy_quote","ignore"]
                    )
                    for col in ("open","high","low","close","volume"):
                        df_kl[col] = pd.to_numeric(df_kl[col], errors="coerce")
                    pattern_for_score = _build_virtual_setup_context(setup)
                    m_score = calc_momentum_score(df_kl, pattern_for_score)
                except Exception:
                    m_score = 0

                # Include threshold score in hybrid mode (>=70 triggers hybrid entry).
                use_hybrid = m_score >= MOMENTUM_IMMEDIATE_THRESHOLD

                if use_hybrid:
                    # Hybrid mode: 35% immediate + 65% retest virtual positions
                    _create_hybrid_virtual_entries(
                        symbol, current_price, confidence, setup, m_score,
                        pre_signal_record=pre_signal_record,
                    )
                else:
                    setup_ctx = _build_virtual_setup_context(setup, momentum_score=m_score)
                    created = create_virtual_long(
                        symbol=symbol,
                        entry_level=current_price,
                        current_price=current_price,
                        confidence=confidence,
                        reason=reason,
                        setup_data=setup_ctx,
                        pre_signal_record=pre_signal_record,
                    )
                    if created:
                        tp_pct = _momentum_tp_pct(m_score)
                        tp_level = round(float(current_price) * (1 + tp_pct), 8)
                        tg_send(
                            f"🎯 VIRTUAL ENTRY — {symbol}\n"
                            f"Direction: LONG\n"
                            f"Entry: {current_price}\n"
                            f"TP +{round(tp_pct*100, 2)}%: {tp_level}\n"
                            f"Status: Açıldı{get_real_window_warning_note()}"
                        )
        except Exception as _ve_err:
            log(f"[VIRTUAL ENTRY ERROR] {symbol}: {_ve_err}")
    log(f"[SETUP STATE] {symbol}: {old_state} → {new_state}")


def update_symbol_setup_state(symbol: str, df) -> str:
    """
    Advance the setup state for *symbol* based on fresh 15m kline data.
    Returns the new state string.

    State machine transitions:
      TRACKING_LONG/SHORT
          → FAKE_BREAKOUT_*    if fake breakout detected
          → OVEREXTENDED_NO_ENTRY if price ran too far
          → BREAKOUT_PENDING   if candle closed above/below reference
          → FAILED_*           if invalidation hit
          (stays TRACKING if none of the above)

      BREAKOUT_PENDING
          → CONFIRMED_*        if n_candles closed above/below (confirmation)
          → RETEST_PENDING     if price accepted break then pulled back but still above inv
          → FAKE_BREAKOUT_*    if closed back inside
          → FAILED_*           if invalidation hit

      RETEST_PENDING
          → CONFIRMED_*        if retest acceptance confirmed
          → FAILED_*           if invalidation hit
          (stays RETEST if none of the above)

      CONFIRMED_*/FAILED_*/FAKE_*/OVEREXTENDED/WAIT_NEXT_BREAK
          → no further transition (terminal or handled by unlock logic)
    """
    setup = ACTIVE_SETUPS.get(symbol)
    if setup is None:
        return "IDLE"

    state     = setup.get("state", "IDLE")
    bias      = setup.get("bias", "")
    ref       = float(setup.get("reference_level", 0))
    inv       = float(setup.get("invalidation_level", 0))
    direction = "UP" if bias == "LONG" else "DOWN"

    # Terminal states – nothing to do
    terminal = {
        "CONFIRMED_LONG", "CONFIRMED_SHORT",
        "FAKE_BREAKOUT_LONG", "FAKE_BREAKOUT_SHORT",
        "FAILED_LONG", "FAILED_SHORT",
        "OVEREXTENDED_NO_ENTRY",
        "WAIT_NEXT_BREAK",
        "NO_TRADE",
        "DISTRIBUTION",
        "ACCUMULATION",
    }

    # ── Reversal opportunity from failed / fake states ─────────────────────────
    # Check BEFORE the terminal guard so we can escape failed states via reversal.
    # Only one reversal per setup is allowed (setup.get("reversal_from") guards replay).
    reversible = {
        "FAILED_LONG", "FAILED_SHORT",
        "FAKE_BREAKOUT_LONG", "FAKE_BREAKOUT_SHORT",
    }
    if state in reversible and not setup.get("reversal_from"):
        if df is not None and len(df) >= 5:
            if should_reverse_to_short(symbol, df):
                update_setup_direction(symbol, "SHORT", df)
                return setup.get("state", "TRACKING_SHORT")
            if should_reverse_to_long(symbol, df):
                update_setup_direction(symbol, "LONG", df)
                return setup.get("state", "TRACKING_LONG")

    if state in terminal:
        return state

    if df is None or len(df) < 5:
        return state

    closes = df["close"].astype(float).tolist()
    lows   = df["low"].astype(float).tolist()
    highs  = df["high"].astype(float).tolist()

    last_close = float(df.iloc[-2]["close"]) if len(df) >= 2 else closes[-1]  # last closed candle

    # ── Invalidation check (applies to all active tracking states) ────────────
    inv_hit = (bias == "LONG" and last_close < inv) or (bias == "SHORT" and last_close > inv)
    if inv_hit and state in ("TRACKING_LONG", "TRACKING_SHORT",
                              "BREAKOUT_PENDING", "RETEST_PENDING"):
        new_s = "FAILED_LONG" if bias == "LONG" else "FAILED_SHORT"
        _setup_transition(symbol, new_s)
        _apply_lock_after_setup(symbol, "FAILED")
        return new_s

    # ── Timed-out tracking ─────────────────────────────────────────────────────
    age_hours = _elapsed_minutes_since(setup.get("created_at", "")) / 60.0

    if age_hours > SETUP_MAX_TRACKING_HOURS and state in (
            "TRACKING_LONG", "TRACKING_SHORT", "BREAKOUT_PENDING", "RETEST_PENDING"):
        new_s = "FAILED_LONG" if bias == "LONG" else "FAILED_SHORT"
        _setup_transition(symbol, new_s, {"timeout": True})
        _apply_lock_after_setup(symbol, "TIMEOUT")
        return new_s

    # ── TRACKING state transitions ────────────────────────────────────────────
    if state in ("TRACKING_LONG", "TRACKING_SHORT"):

        # For LONG: detect_fake_breakout checks if price broke above ref then
        # closed back below (fake long breakout).
        # For SHORT: detect_fake_breakdown checks if price broke below ref then
        # closed back above (fake short breakdown / reclaim).
        fake_signal = (
            detect_fake_breakout(df, "LONG", ref) if bias == "LONG"
            else detect_fake_breakdown(df, ref)
        )
        if fake_signal:
            new_s = "FAKE_BREAKOUT_LONG" if bias == "LONG" else "FAKE_BREAKOUT_SHORT"
            _setup_transition(symbol, new_s)
            _apply_lock_after_setup(symbol, "FAKE_BREAKOUT")
            return new_s

        if is_overextended_breakout(df, bias, ref):
            _setup_transition(symbol, "OVEREXTENDED_NO_ENTRY")
            _apply_lock_after_setup(symbol, "OVEREXTENDED")
            return "OVEREXTENDED_NO_ENTRY"

        # First candle closed above/below reference → pending confirmation
        if bias == "LONG" and last_close > ref:
            _setup_transition(symbol, "BREAKOUT_PENDING")
            return "BREAKOUT_PENDING"
        elif bias == "SHORT" and last_close < ref:
            _setup_transition(symbol, "BREAKOUT_PENDING")
            return "BREAKOUT_PENDING"

    # ── BREAKOUT_PENDING state transitions ─────────────────────────────────────
    elif state == "BREAKOUT_PENDING":

        fake_signal = (
            detect_fake_breakout(df, "LONG", ref) if bias == "LONG"
            else detect_fake_breakdown(df, ref)
        )
        if fake_signal:
            new_s = "FAKE_BREAKOUT_LONG" if bias == "LONG" else "FAKE_BREAKOUT_SHORT"
            _setup_transition(symbol, new_s)
            _apply_lock_after_setup(symbol, "FAKE_BREAKOUT")
            return new_s

        if detect_confirmed_breakout(df, bias, ref, SETUP_CONFIRM_CANDLES):
            if is_overextended_breakout(df, bias, ref):
                _setup_transition(symbol, "OVEREXTENDED_NO_ENTRY")
                _apply_lock_after_setup(symbol, "OVEREXTENDED")
                return "OVEREXTENDED_NO_ENTRY"
            new_s = "CONFIRMED_LONG" if bias == "LONG" else "CONFIRMED_SHORT"
            _setup_transition(symbol, new_s, {"confirmed": True, "entry_allowed": True})
            return new_s

        # Price pulled back after breaking – potential healthy retest
        if bias == "LONG" and last_close <= ref * 1.001 and last_close > inv:
            _setup_transition(symbol, "RETEST_PENDING")
            return "RETEST_PENDING"
        elif bias == "SHORT" and last_close >= ref * 0.999 and last_close < inv:
            _setup_transition(symbol, "RETEST_PENDING")
            return "RETEST_PENDING"

    # ── RETEST_PENDING state transitions ──────────────────────────────────────
    elif state == "RETEST_PENDING":

        if detect_retest_acceptance(df, bias, ref, inv):
            if is_overextended_breakout(df, bias, ref):
                _setup_transition(symbol, "OVEREXTENDED_NO_ENTRY")
                _apply_lock_after_setup(symbol, "OVEREXTENDED")
                return "OVEREXTENDED_NO_ENTRY"
            new_s = "CONFIRMED_LONG" if bias == "LONG" else "CONFIRMED_SHORT"
            _setup_transition(symbol, new_s, {"confirmed": True, "entry_allowed": True,
                                               "retest_confirmed": True})
            return new_s

    return state


def _apply_lock_after_setup(symbol: str, reason: str):
    """Lock *symbol* after a setup resolves so it waits for new structure."""
    setup = ACTIVE_SETUPS.get(symbol, {})
    bias  = setup.get("bias", "UNKNOWN")
    SYMBOL_LOCKS[symbol] = {
        "direction":   bias,
        "reason":      reason,
        "lock_active": True,
        "locked_at":   now_local_iso(),
    }
    log(f"[SYMBOL LOCK] {symbol} locked — reason={reason} bias={bias}")


# ==============================================================================
# 🔄 DUAL-DIRECTION ANALYSIS & REVERSAL HELPERS
# ==============================================================================

# ---------------------------------------------------------------------------
# Momentum Continuation Score
# ---------------------------------------------------------------------------
MOMENTUM_IMMEDIATE_THRESHOLD = 70  # score at/above this triggers hybrid immediate+retest entry

def calc_momentum_score(df, pattern: dict) -> int:
    """
    Momentum continuation score (0-100).

    Components:
      volume_score       (0-30): recent volume vs 20-bar MA
      body_strength      (0-25): latest candle body ratio
      trend_acceleration (0-25): last-3-bars close acceleration vs prior 3 bars
      shallow_pullback   (0-20): retracement ratio — shallower is better

    Returns an integer 0-100. If score >= MOMENTUM_IMMEDIATE_THRESHOLD the
    caller may use a hybrid partial-immediate entry.
    """
    try:
        if df is None or len(df) < 10:
            return 0

        d = df.copy().reset_index(drop=True)
        last = d.iloc[-1]

        # --- volume_score (0-30) ---
        vol_ma = d["volume"].rolling(20).mean().iloc[-1]
        if pd.notna(vol_ma) and vol_ma > 0:
            vol_ratio = float(last["volume"]) / float(vol_ma)
            if vol_ratio >= 2.5:
                volume_score = 30
            elif vol_ratio >= 2.0:
                volume_score = 25
            elif vol_ratio >= 1.5:
                volume_score = 18
            elif vol_ratio >= 1.1:
                volume_score = 10
            else:
                volume_score = 0
        else:
            volume_score = 0

        # --- body_strength (0-25) ---
        h = float(last["high"]); l = float(last["low"])
        o = float(last["open"]); c = float(last["close"])
        total_range = h - l
        body = abs(c - o)
        if total_range > 0:
            br = body / total_range
            if br >= 0.75:
                body_strength = 25
            elif br >= 0.60:
                body_strength = 18
            elif br >= 0.45:
                body_strength = 10
            else:
                body_strength = 0
        else:
            body_strength = 0

        # --- trend_acceleration (0-25): avg close change last 3 bars vs prior 3 ---
        if len(d) >= 7:
            closes = d["close"].values
            recent_avg  = (closes[-1] - closes[-4]) / max(abs(closes[-4]), 1e-12)
            prior_avg   = (closes[-4] - closes[-7]) / max(abs(closes[-7]), 1e-12)
            accel = recent_avg - prior_avg
            if accel > 0.01:
                trend_acceleration = 25
            elif accel > 0.005:
                trend_acceleration = 18
            elif accel > 0.001:
                trend_acceleration = 10
            elif accel > 0:
                trend_acceleration = 5
            else:
                trend_acceleration = 0
        else:
            trend_acceleration = 0

        # --- shallow_pullback (0-20): from pattern retracement_ratio ---
        retracement = float(pattern.get("retracement_ratio", 0.5)) if pattern else 0.5
        if retracement <= 0.30:
            shallow_pullback_score = 20
        elif retracement <= 0.40:
            shallow_pullback_score = 15
        elif retracement <= 0.50:
            shallow_pullback_score = 10
        elif retracement <= 0.618:
            shallow_pullback_score = 5
        else:
            shallow_pullback_score = 0

        total = volume_score + body_strength + trend_acceleration + shallow_pullback_score
        return min(int(total), 100)
    except Exception as _me:
        log(f"[MOMENTUM SCORE ERR] {_me}")
        return 0


def analyze_long_setup(df) -> dict:
    """
    Analyze bullish (LONG) setup quality from a 15m klines DataFrame.

    Returns a dict with keys:
        valid   : bool  – True when signal is VALID or WATCHLIST
        score   : int   – 0-100 score
        signal  : str   – "VALID" | "WATCHLIST" | "NONE"
        pattern : dict  – full pattern dict from detect_support_bounce_pattern
    """
    if df is None or len(df) < 20:
        return {"valid": False, "score": 0, "signal": "NONE", "pattern": {}}
    try:
        pattern = detect_support_bounce_pattern(df)
        if pattern is None:
            return {"valid": False, "score": 0, "signal": "NONE", "pattern": {}}
        sig   = pattern.get("signal", "NONE")
        score = int(pattern.get("score", 0))
        valid = sig in ("VALID", "WATCHLIST")
        return {"valid": valid, "score": score, "signal": sig, "pattern": pattern}
    except Exception as e:
        log(f"[ANALYZE LONG SETUP ERR]: {e}")
        return {"valid": False, "score": 0, "signal": "NONE", "pattern": {}}


def analyze_short_setup(df) -> dict:
    """
    Analyze bearish (SHORT) setup quality from a 15m klines DataFrame.

    Returns a dict with keys:
        valid   : bool  – True when signal is VALID or WATCHLIST
        score   : int   – 0-100 score
        signal  : str   – "VALID" | "WATCHLIST" | "NONE"
        pattern : dict  – full pattern dict from detect_dead_cat_bounce_pattern
    """
    if df is None or len(df) < 20:
        return {"valid": False, "score": 0, "signal": "NONE", "pattern": {}}
    try:
        pattern = detect_dead_cat_bounce_pattern(df)
        if pattern is None:
            return {"valid": False, "score": 0, "signal": "NONE", "pattern": {}}
        sig   = pattern.get("signal", "NONE")
        score = int(pattern.get("score", 0))
        valid = sig in ("VALID", "WATCHLIST")
        return {"valid": valid, "score": score, "signal": sig, "pattern": pattern}
    except Exception as e:
        log(f"[ANALYZE SHORT SETUP ERR]: {e}")
        return {"valid": False, "score": 0, "signal": "NONE", "pattern": {}}


def score_long_setup(df) -> int:
    """Return a 0-100 score for a potential LONG setup from 15m klines."""
    return analyze_long_setup(df).get("score", 0)


def score_short_setup(df) -> int:
    """Return a 0-100 score for a potential SHORT setup from 15m klines."""
    return analyze_short_setup(df).get("score", 0)


def is_opposite_confirmation_valid(df, current_bias: str,
                                   ref: float, inv: float) -> bool:
    """
    Return True when opposite-direction confirmation exists.

    For LONG bias  → opposite is SHORT:
        last 2 closed 15m candles must have closed BELOW *ref*,
        and at least 1 of the last 3 closed candles must be bearish.
    For SHORT bias → opposite is LONG:
        last 2 closed 15m candles must have closed ABOVE *ref*,
        and at least 1 of the last 3 closed candles must be bullish.
    """
    if df is None or len(df) < 5:
        return False
    try:
        closed = df.iloc[:-1]          # exclude live candle
        if len(closed) < 3:
            return False

        closes = closed["close"].astype(float).tolist()
        opens  = closed["open"].astype(float).tolist()
        recent_closes = closes[-2:]    # last 2 closed candles
        recent_window = list(range(max(0, len(closed) - 3), len(closed)))

        if current_bias == "LONG":
            direction_closes = sum(1 for c in recent_closes if c < ref)
            directional_candles = sum(
                1 for i in recent_window
                if closes[i] < opens[i]          # bearish body
            )
        else:
            direction_closes = sum(1 for c in recent_closes if c > ref)
            directional_candles = sum(
                1 for i in recent_window
                if closes[i] > opens[i]          # bullish body
            )

        return direction_closes >= 2 and directional_candles >= 1
    except Exception as e:
        log(f"[OPP CONFIRM ERR]: {e}")
        return False


def should_keep_current_bias(symbol: str, df) -> bool:
    """
    Return True when the current setup bias still has structural support.

    LONG: last closed candle is above the invalidation level.
    SHORT: last closed candle is below the invalidation level.
    Returns True (keep bias) when data is unavailable.
    """
    setup = ACTIVE_SETUPS.get(symbol)
    if not setup:
        return False
    bias = setup.get("bias", "")
    inv  = float(setup.get("invalidation_level", 0))

    if df is None or len(df) < 5:
        return True
    try:
        last_close = float(df.iloc[-2]["close"])   # last closed candle
        if bias == "LONG":
            return last_close > inv
        else:
            return last_close < inv
    except Exception:
        return True


def should_reverse_to_short(symbol: str, df) -> bool:
    """
    Return True when a LONG-biased setup should reverse to SHORT.

    Conditions (all required):
    1. Current state is FAILED_LONG or FAKE_BREAKOUT_LONG.
    2. No prior reversal has already been attempted for this setup.
    3. Opposite (SHORT) confirmation: ≥2 closed candles below ref AND
       bearish candle body confirmed.
    4. SHORT setup score ≥ 30 (non-trivial signal).
    """
    setup = ACTIVE_SETUPS.get(symbol)
    if not setup:
        return False
    if setup.get("bias", "") != "LONG":
        return False
    if setup.get("state", "") not in ("FAILED_LONG", "FAKE_BREAKOUT_LONG"):
        return False
    if setup.get("reversal_from"):   # already reversed once – prevent infinite flip
        return False

    ref = float(setup.get("reference_level", 0))
    inv = float(setup.get("invalidation_level", 0))

    if not is_opposite_confirmation_valid(df, "LONG", ref, inv):
        return False

    return score_short_setup(df) >= 30


def should_reverse_to_long(symbol: str, df) -> bool:
    """
    Return True when a SHORT-biased setup should reverse to LONG.

    Conditions (all required):
    1. Current state is FAILED_SHORT or FAKE_BREAKOUT_SHORT.
    2. No prior reversal has already been attempted for this setup.
    3. Opposite (LONG) confirmation: ≥2 closed candles above ref AND
       bullish candle body confirmed.
    4. LONG setup score ≥ 30 (non-trivial signal).
    """
    setup = ACTIVE_SETUPS.get(symbol)
    if not setup:
        return False
    if setup.get("bias", "") != "SHORT":
        return False
    if setup.get("state", "") not in ("FAILED_SHORT", "FAKE_BREAKOUT_SHORT"):
        return False
    if setup.get("reversal_from"):
        return False

    ref = float(setup.get("reference_level", 0))
    inv = float(setup.get("invalidation_level", 0))

    if not is_opposite_confirmation_valid(df, "SHORT", ref, inv):
        return False

    return score_long_setup(df) >= 30


def update_setup_direction(symbol: str, new_bias: str, df) -> bool:
    """
    Transition an existing setup from its current bias to *new_bias*.

    This performs an in-place mutation of the ACTIVE_SETUPS entry so the
    symbol stays under management without creating a brand-new setup
    (which would be blocked by the symbol lock).

    Steps:
    1. Run fresh pattern analysis for the new direction.
    2. Derive new reference and invalidation levels.
    3. Reset confirmation/trade flags.
    4. Update SYMBOL_LOCKS to reflect the new direction.
    5. Send a single Telegram reversal notification.
    6. Immediately advance state to TRACKING_<new_bias>.

    Returns True on success, False on any error.
    """
    setup = ACTIVE_SETUPS.get(symbol)
    if not setup:
        return False

    old_bias  = setup.get("bias", "")
    old_state = setup.get("state", "IDLE")
    now_str   = now_local_iso()

    # ── Derive new levels from fresh pattern analysis ─────────────────────────
    long_score  = 0
    short_score = 0
    new_pattern = {}
    new_ref     = 0.0
    new_inv     = 0.0
    new_sw_high = float(setup.get("swing_high", 0))
    new_sw_low  = float(setup.get("swing_low",  0))

    if df is not None and len(df) >= 20:
        if new_bias == "LONG":
            analysis    = analyze_long_setup(df)
            new_pattern = analysis.get("pattern") or {}
            long_score  = analysis.get("score", 0)
            short_score = score_short_setup(df)
        else:
            analysis    = analyze_short_setup(df)
            new_pattern = analysis.get("pattern") or {}
            short_score = analysis.get("score", 0)
            long_score  = score_long_setup(df)

        if new_pattern:
            new_sw_high = float(new_pattern.get("swing_high", new_sw_high))
            new_sw_low  = float(new_pattern.get("swing_low",  new_sw_low))

    # ── Compute reference & invalidation for new direction ────────────────────
    if new_bias == "LONG":
        new_ref = new_sw_high if new_sw_high > 0 else float(setup.get("swing_high", 0))
        fallback_pullback = float(setup.get("swing_low", new_sw_low)) if new_sw_low <= 0 else new_sw_low
        pullback = float(new_pattern.get("pullback_low", fallback_pullback))
        if pullback <= 0:
            pullback = fallback_pullback
        new_inv = pullback * (1 - SETUP_INVALIDATION_BUFFER_PCT)
    else:
        new_ref = new_sw_low if new_sw_low > 0 else float(setup.get("swing_low", 0))
        fallback_bounce = float(setup.get("swing_high", new_sw_high)) if new_sw_high <= 0 else new_sw_high
        bounce_h = float(new_pattern.get("bounce_high", fallback_bounce))
        if bounce_h <= 0:
            bounce_h = fallback_bounce
        new_inv = bounce_h * (1 + SETUP_INVALIDATION_BUFFER_PCT)

    # ── TP zone ───────────────────────────────────────────────────────────────
    tp_zone = None
    if new_sw_high > 0 and new_sw_low > 0:
        if new_bias == "LONG":
            tp_zone = [round(new_sw_high, 8),
                       round(new_sw_high + (new_sw_high - new_sw_low) * 0.382, 8)]
        else:
            tp_zone = [round(new_sw_low, 8),
                       round(new_sw_low - (new_sw_high - new_sw_low) * 0.382, 8)]

    # ── Reversal transition state (sent once for the notification) ────────────
    rev_state     = "REVERSED_TO_LONG" if new_bias == "LONG" else "REVERSED_TO_SHORT"
    track_state   = "TRACKING_LONG"    if new_bias == "LONG" else "TRACKING_SHORT"

    # ── Mutate the existing setup entry ───────────────────────────────────────
    setup.update({
        "state":               rev_state,
        "last_state":          old_state,
        "bias":                new_bias,
        "swing_high":          new_sw_high,
        "swing_low":           new_sw_low,
        "reference_level":     new_ref,
        "invalidation_level":  new_inv,
        "tp_zone":             tp_zone,
        "confirmed":           False,
        "entry_allowed":       False,
        "trade_opened":        False,
        "retest_confirmed":    False,
        "long_score":          long_score,
        "short_score":         short_score,
        "pattern":             new_pattern if new_pattern else setup.get("pattern", {}),
        "reversal_from":       old_bias,
        "last_transition":     now_str,
        "last_update":         now_str,
    })

    # ── Update symbol lock to new direction ───────────────────────────────────
    SYMBOL_LOCKS[symbol] = {
        "direction":   new_bias,
        "reason":      f"REVERSED_FROM_{old_bias}",
        "lock_active": True,
        "locked_at":   now_str,
    }

    # ── Reversal alert suppressed: only CONFIRMED_LONG is sent to Telegram ───────
    log(f"[SETUP REVERSAL] {symbol}: {old_bias} → {new_bias} | {old_state} → {rev_state}")

    # ── Immediately advance to TRACKING state ─────────────────────────────────
    setup["state"]       = track_state
    setup["last_update"] = now_str
    return True


def should_open_trade_from_setup(symbol: str) -> bool:
    """
    Return True when a setup is CONFIRMED and trade has not yet been opened.
    """
    setup = ACTIVE_SETUPS.get(symbol)
    if not setup:
        return False
    state = setup.get("state", "")
    confirmed_states = {"CONFIRMED_LONG", "CONFIRMED_SHORT"}
    return (
        state in confirmed_states
        and setup.get("entry_allowed", False)
        and not setup.get("trade_opened", False)
    )


# ── Main per-cycle function ───────────────────────────────────────────────────

def process_active_setups():
    """
    Called every main-loop cycle (every ~30 s).

    For each symbol in ACTIVE_SETUPS:
    1. Fetch fresh 15m candles.
    2. Try to unlock the symbol if conditions are met.
    3. Advance the setup state machine.
    4. If CONFIRMED and entry allowed, execute a real trade via execute_real_trade().
    5. Clean up fully finished setups where trade has been opened or setup was
       WAIT_NEXT_BREAK for > 60 min.
    """
    global ACTIVE_SETUPS, SYMBOL_LOCKS

    if not ACTIVE_SETUPS:
        return

    to_remove = []

    for symbol, setup in list(ACTIVE_SETUPS.items()):
        try:
            df = _setup_get_klines_15m(symbol, limit=50)

            # ── Update virtual trade tracking ───────────────────────────────
            if df is not None and len(df) > 0:
                try:
                    update_virtual_trades(symbol, float(df.iloc[-1]["close"]))
                except Exception as _vt_err:
                    log(f"[VIRTUAL TRACK ERROR] {symbol}: {_vt_err}")

            # ── Attempt unlock ─────────────────────────────────────────────
            if should_unlock_symbol(symbol, df):
                log(f"[SETUP UNLOCK] {symbol}: new structure detected, clearing lock")
                SYMBOL_LOCKS.pop(symbol, None)
                to_remove.append(symbol)
                continue

            # ── Advance state machine ──────────────────────────────────────
            new_state = update_symbol_setup_state(symbol, df)

            # ── Retest hold validation (post-impulse) ─────────────────────
            # When price has pulled back to the breakout level after an impulse,
            # run the detailed retest-hold scorer.  Entry stays blocked until
            # either RETEST_HOLD (score >= 70) or the existing retest_acceptance
            # logic (in update_symbol_setup_state) confirms the break.
            # A FAILED_RETEST routes into the FAKE_BREAKOUT flow to cancel the long.
            if new_state == "RETEST_PENDING" and setup.get("bias") == "LONG":
                try:
                    klines_list = (
                        df[["open_time", "open", "high", "low", "close", "volume"]]
                        .values.tolist()
                    )
                    ref_level = float(setup.get("reference_level", 0))
                    rth = detect_retest_hold_after_impulse(
                        klines_list,
                        breakout_level=ref_level,
                        symbol=symbol,
                        tf="15m",
                    )
                    rth_state = rth.get("state", "NONE")

                    if rth_state == "RETEST_HOLD":
                        # Retest held — open entry permission
                        _setup_transition(
                            symbol,
                            "CONFIRMED_LONG",
                            {
                                "confirmed":       True,
                                "entry_allowed":   True,
                                "retest_confirmed": True,
                                "retest_hold":     rth,
                            },
                        )
                        new_state = setup.get("state", "CONFIRMED_LONG")
                        log(
                            f"[PROCESS SETUPS] {symbol}: RETEST_HOLD confirmed "
                            f"(score={rth['hold_score']} bounce={rth['bounce_pct']}%) "
                            f"→ CONFIRMED_LONG"
                        )

                    elif rth_state == "FAILED_RETEST":
                        # Retest failed — cancel long, link to fake-breakout flow
                        new_s = "FAKE_BREAKOUT_LONG"
                        _setup_transition(
                            symbol,
                            new_s,
                            {"failed_retest": True, "retest_data": rth},
                        )
                        _apply_lock_after_setup(symbol, "FAILED_RETEST")
                        new_state = new_s
                        log(
                            f"[PROCESS SETUPS] {symbol}: FAILED_RETEST "
                            f"(retest_low={rth['retest_low']}) → {new_s}"
                        )
                        continue

                    # RETEST_PENDING or NONE: keep waiting — entry stays blocked

                except Exception as _rth_err:
                    log(f"[RETEST HOLD ERR] {symbol}: {_rth_err}")

            # ── Distribution gate: block LONG entry when pump→distribution ──
            if new_state in ("CONFIRMED_LONG", "BREAKOUT_PENDING") and setup.get("bias") == "LONG":
                try:
                    dist = detect_distribution_pattern(df, symbol=symbol)
                    if dist and dist.get("detected"):
                        _setup_transition(symbol, "DISTRIBUTION", {
                            "distribution_score":     dist["score"],
                            "distribution_action":    dist["action"],
                            "distribution_impulse":   dist["impulse_pct"],
                            "distribution_rejection": dist["rejection_pct"],
                        })
                        _apply_lock_after_setup(symbol, "DISTRIBUTION")
                        log(
                            f"[PROCESS SETUPS] {symbol}: LONG blocked by DISTRIBUTION "
                            f"(score={dist['score']} impulse={dist['impulse_pct']}% "
                            f"rejection={dist['rejection_pct']}%)"
                        )
                        continue
                except Exception as _dist_err:
                    log(f"[DISTRIBUTION CHECK ERR] {symbol}: {_dist_err}")

            # ── Accumulation gate: block SHORT entry when dump→accumulation ──
            if new_state in ("CONFIRMED_SHORT", "BREAKOUT_PENDING") and setup.get("bias") == "SHORT":
                try:
                    accum = detect_accumulation_pattern(df, symbol=symbol)
                    if accum and accum.get("detected"):
                        _setup_transition(symbol, "ACCUMULATION", {
                            "accumulation_score":    accum["score"],
                            "accumulation_action":   accum["action"],
                            "accumulation_drop":     accum["drop_pct"],
                            "accumulation_recovery": accum["recovery_pct"],
                        })
                        _apply_lock_after_setup(symbol, "ACCUMULATION")
                        log(
                            f"[PROCESS SETUPS] {symbol}: SHORT blocked by ACCUMULATION "
                            f"(score={accum['score']} drop={accum['drop_pct']}% "
                            f"recovery={accum['recovery_pct']}%)"
                        )
                        continue
                except Exception as _accum_err:
                    log(f"[ACCUMULATION CHECK ERR] {symbol}: {_accum_err}")

            # ── Trigger trade when confirmed ───────────────────────────────
            if should_open_trade_from_setup(symbol):
                pattern  = setup.get("pattern", {})
                bias     = setup.get("bias", "")
                direction = "UP" if bias == "LONG" else "DOWN"
                ref      = float(setup.get("reference_level", 0))
                tp_zone  = setup.get("tp_zone")
                inv      = float(setup.get("invalidation_level", 0))

                # ── Entry Engine: determine safest entry after confirmed breakout ──
                entry_decision = None
                try:
                    klines_list = (
                        df[["open_time", "open", "high", "low", "close", "volume"]]
                        .values.tolist()
                    )
                    vol_spike, _ = detect_volume_spike(
                        [[k[0], k[1], k[2], k[3], k[4], k[5]] for k in klines_list]
                    )
                    entry_decision = evaluate_breakout_entry(
                        klines_list,
                        direction    = bias,
                        breakout_level = ref,
                        swing_low    = float(setup.get("swing_low", 0)) or None,
                        swing_high   = float(setup.get("swing_high", 0)) or None,
                        volume_spike = vol_spike,
                    )
                    log(f"[ENTRY ENGINE] {symbol} {bias}: "
                        f"signal={entry_decision['signal']} "
                        f"type={entry_decision['entry_type']} "
                        f"confidence={entry_decision['confidence']} "
                        f"reason={entry_decision['reason']}")
                except Exception as _ee_err:
                    log(f"[ENTRY ENGINE ERR] {symbol}: {_ee_err}")
                    log(f"[ENTRY ENGINE TRACE] {traceback.format_exc()}")

                # ── Gate on entry engine result ────────────────────────────
                if entry_decision is not None:
                    ee_signal = entry_decision.get("signal", "")

                    if ee_signal == "FAKE_BREAKOUT":
                        new_s = "FAKE_BREAKOUT_LONG" if bias == "LONG" else "FAKE_BREAKOUT_SHORT"
                        _setup_transition(symbol, new_s)
                        _apply_lock_after_setup(symbol, "FAKE_BREAKOUT")
                        log(f"[ENTRY ENGINE] {symbol}: fake breakout detected, skipping trade")
                        continue

                    if ee_signal == "OVEREXTENDED_NO_ENTRY":
                        _setup_transition(symbol, "OVEREXTENDED_NO_ENTRY")
                        _apply_lock_after_setup(symbol, "OVEREXTENDED")
                        log(f"[ENTRY ENGINE] {symbol}: overextended, skipping trade")
                        continue

                    if ee_signal not in ("ENTRY_READY",):
                        # WAIT_FOR_RETEST or NO_ENTRY: skip this cycle, try again next loop
                        log(f"[ENTRY ENGINE] {symbol}: {ee_signal} — waiting for better entry")
                        continue

                    # ENTRY_READY: use engine-calculated levels
                    entry    = entry_decision.get("best_entry") or ref
                    sl       = entry_decision.get("stop_loss") or inv
                    ee_tp    = entry_decision.get("take_profit") or []
                    tp_price = ee_tp[0] if ee_tp else (tp_zone[0] if tp_zone else 0.0)
                    power    = float(entry_decision.get("confidence", pattern.get("score", 70)))
                    entry_type_tag = entry_decision.get("entry_type") or "BREAKOUT_SETUP"
                else:
                    # evaluate_breakout_entry raised an exception: fall back to raw levels
                    entry    = ref
                    sl       = inv
                    tp_price = tp_zone[0] if tp_zone else 0.0
                    power    = float(pattern.get("score", 70))
                    entry_type_tag = "BREAKOUT_SETUP"

                sig = {
                    "symbol":       symbol,
                    "dir":          direction,
                    "power":        power,
                    "kind":         "BREAKOUT_SETUP",
                    "tag":          f"🎯 {entry_type_tag} {bias}",
                    "entry":        entry,
                    "tp":           tp_price,
                    "sl":           sl,
                    "market_state": pattern.get("pattern", ""),
                    "conditions":   {"confirmed": True,
                                     "retest": setup.get("retest_confirmed", False),
                                     "entry_type": entry_type_tag},
                }

                opened = execute_real_trade(sig)
                setup["trade_opened"] = True
                if opened:
                    log(f"[SETUP TRADE] {symbol} {bias} trade opened from confirmed setup")
                    _setup_transition(symbol, "WAIT_NEXT_BREAK")
                    _apply_lock_after_setup(symbol, "TRADE_OPENED")

            # ── Mark WAIT_NEXT_BREAK entries for cleanup after 60 min ──────
            state = setup.get("state", "")
            cleanup_states = {
                "WAIT_NEXT_BREAK", "FAKE_BREAKOUT_LONG", "FAKE_BREAKOUT_SHORT",
                "FAILED_LONG", "FAILED_SHORT", "OVEREXTENDED_NO_ENTRY", "NO_TRADE",
                "DISTRIBUTION", "ACCUMULATION",
            }
            if state in cleanup_states:
                age_min = _elapsed_minutes_since(setup.get("last_update", ""))
                if age_min > SETUP_CLEANUP_MINUTES:
                    to_remove.append(symbol)

        except Exception as e:
            log(f"[PROCESS SETUPS ERR] {symbol}: {e}")
            log(f"[PROCESS SETUPS TRACE] {traceback.format_exc()}")

    for sym in to_remove:
        ACTIVE_SETUPS.pop(sym, None)
        log(f"[SETUP CLEANUP] {sym} setup removed from ACTIVE_SETUPS")


def create_breakout_setup(symbol: str, bias: str, pattern: dict, change_24h: float = 0.0,
                          candidate_source: str = "UNKNOWN",
                          long_score: int = 0, short_score: int = 0):
    """
    Create a new setup in ACTIVE_SETUPS for *symbol* with the given *bias*
    (``"LONG"`` or ``"SHORT"``) from a detected *pattern* dict.

    This is called from ``scan_top_gainers_and_alert()`` in place of the old
    immediate-alert logic.

    Returns True if setup was created, False if the symbol is already locked.
    """
    if should_lock_symbol(symbol, bias):
        log(f"[SETUP SKIP] {symbol} already locked or has active setup")
        return False

    swing_high      = float(pattern.get("swing_high", 0))
    swing_low       = float(pattern.get("swing_low",  0))
    pullback_low    = float(pattern.get("pullback_low", swing_low))
    bounce_high     = float(pattern.get("bounce_high", swing_high))
    reference_level = swing_high if bias == "LONG" else swing_low
    # Invalidation: below pullback_dip for LONG, above bounce_high for SHORT
    invalidation    = (pullback_low * (1 - SETUP_INVALIDATION_BUFFER_PCT)) if bias == "LONG" else (bounce_high * (1 + SETUP_INVALIDATION_BUFFER_PCT))

    tp_zone = None
    if bias == "LONG" and swing_high > 0 and swing_low > 0:
        tp1 = swing_high
        tp2 = swing_high + (swing_high - swing_low) * 0.382
        tp_zone = [round(tp1, 8), round(tp2, 8)]
    elif bias == "SHORT" and swing_high > 0 and swing_low > 0:
        tp1 = swing_low
        tp2 = swing_low - (swing_high - swing_low) * 0.382
        tp_zone = [round(tp1, 8), round(tp2, 8)]

    state = "TRACKING_LONG" if bias == "LONG" else "TRACKING_SHORT"
    now_str = now_local_iso()

    ACTIVE_SETUPS[symbol] = {
        "state":               state,
        "bias":                bias,
        "candidate_source":    candidate_source,
        "long_score":          long_score,
        "short_score":         short_score,
        "swing_high":          swing_high,
        "swing_low":           swing_low,
        "reference_level":     reference_level,
        "pullback_dip":        pullback_low,
        "invalidation_level":  invalidation,
        "tp_zone":             tp_zone,
        "created_at":          now_str,
        "last_update":         now_str,
        "confirmed":           False,
        "locked":              True,
        "entry_allowed":       False,
        "trade_opened":        False,
        "retest_confirmed":    False,
        "reversal_from":       None,
        "pattern":             pattern,
        "change_24h":          change_24h,
        "last_state":          None,
    }

    # Lock symbol immediately
    SYMBOL_LOCKS[symbol] = {
        "direction":   bias,
        "reason":      "TRACKING_SETUP",
        "lock_active": True,
        "locked_at":   now_str,
    }

    log(f"[SETUP CREATED] {symbol} {bias} state={state} ref={reference_level} inv={invalidation}")
    return True


def check_spot_pattern_followups():
    """
    For each coin previously detected with a pattern, fetch the latest 15m candles
    and report whether the setup is still intact or has broken down.
    Removes coins after SPOT_FOLLOWUP_CHECKS follow-up cycles.
    """
    global SPOT_PATTERN_FOLLOWUP
    if not SPOT_PATTERN_FOLLOWUP:
        return

    finished = []
    for symbol, info in list(SPOT_PATTERN_FOLLOWUP.items()):
        try:
            df = get_spot_klines(symbol, SPOT_INTERVAL, SPOT_KLINE_LIMIT)
            if df is None or len(df) < 5:
                log(f"[SPOT FOLLOWUP] {symbol}: veri alınamadı, atlanıyor")
                continue

            last_close = float(df.iloc[-1]["close"])
            orig = info["pattern"]
            fib_382 = orig["fib_382"]
            fib_618 = orig["fib_618"]
            fib_500 = orig["fib_500"]
            swing_high = orig["swing_high"]
            pullback_low = orig["pullback_low"]
            check_no = SPOT_FOLLOWUP_CHECKS - info["remaining"] + 1  # 1 or 2

            # Determine status
            if last_close >= swing_high:
                status = "🚀 Swing High kırıldı! Güçlü yükseliş devam ediyor."
                emoji = "🟢"
            elif last_close >= fib_382:
                status = "✅ Fib 38.2 üzerinde — yapı koruyor."
                emoji = "🟢"
            elif last_close >= fib_500:
                status = "🟡 Fib 38.2 altına düştü, 50.0 üzerinde — dikkatli takip."
                emoji = "🟡"
            elif last_close >= fib_618:
                status = "🟠 Fib 50.0 altına düştü, 61.8 üzerinde — zayıflama var."
                emoji = "🟠"
            elif last_close >= pullback_low:
                status = "🔴 Fib 61.8 altında — destek bölgesinin altı, dikkat!"
                emoji = "🔴"
            else:
                status = "⛔ Pullback dibi kırıldı — pattern geçersiz, setup çöktü."
                emoji = "⛔"

            change_24h = info.get("change_24h", 0)
            msg = (
                f"{emoji} TAKIP #{check_no}/{SPOT_FOLLOWUP_CHECKS} — {symbol}\n"
                f"📈 24s Değişim: %{change_24h}\n"
                f"💰 Güncel Kapanış: {last_close}\n"
                f"📐 Durum: {status}\n"
                f"Fib 38.2: {fib_382} | 50.0: {fib_500} | 61.8: {fib_618}\n"
                f"🔺 Swing High: {swing_high} | 🎯 Pullback Dip: {pullback_low}"
            )
            log(f"[SPOT FOLLOWUP] {symbol} check#{check_no}: last_close={last_close} — {status}")

            info["remaining"] -= 1
            if info["remaining"] <= 0:
                finished.append(symbol)

        except Exception as e:
            log(f"[SPOT FOLLOWUP ERR] {symbol}: {e}")

    for sym in finished:
        del SPOT_PATTERN_FOLLOWUP[sym]
        log(f"[SPOT FOLLOWUP] {sym} takipten çıkarıldı (2 kontrol tamamlandı)")


def scan_top_gainers_and_alert():
    """
    Scan top USDT gainers and losers for breakout setups.

    Both gainers AND losers are treated as **volatility/opportunity pools** only.
    Direction (LONG vs SHORT) is determined by comparing actual pattern scores,
    not by whether a symbol appeared in the gainers or losers list.

    For each candidate symbol:
      1. Evaluate LONG setup score  (detect_support_bounce_pattern)
      2. Evaluate SHORT setup score (detect_dead_cat_bounce_pattern)
      3. Choose the stronger valid direction; skip if neither qualifies.
      4. Create setup with candidate_source so context is preserved.

    Runs at most once every 15 minutes.
    """
    global SPOT_SCANNER_LAST_RUN
    now = time.time()
    if now - SPOT_SCANNER_LAST_RUN < 900:  # 15 minutes
        return
    SPOT_SCANNER_LAST_RUN = now

    # Check follow-ups first so we process the previous scan's tracked coins
    check_spot_pattern_followups()
    check_spot_loser_followups()

    coord = _get_scan_coord()

    # ── Skip everything if REST is banned ────────────────────────────
    if coord.mode == "COOLDOWN":
        log("[SPOT SCAN SKIPPED] REST cooldown active — skipping this cycle")
        return

    def _evaluate_and_create(symbol, change_24h, candidate_source):
        """
        Dual-direction evaluation for a single candidate symbol.

        Runs both long and short pattern detection, picks the stronger
        valid direction, and creates a setup (or logs why it was skipped).
        Routes the legacy follow-up entry to the correct follow-up dict
        based on the chosen bias.
        """
        try:
            df = get_spot_klines(symbol, SPOT_INTERVAL, SPOT_KLINE_LIMIT)
            if df is None:
                log(f"[SPOT SCAN] {symbol}: kline verisi alınamadı, atlanıyor")
                return

            long_result  = analyze_long_setup(df)
            short_result = analyze_short_setup(df)
            ls = long_result.get("score", 0)
            ss = short_result.get("score", 0)
            lv = long_result.get("valid", False)
            sv = short_result.get("valid", False)

            log(f"[SPOT SCAN] {symbol} ({candidate_source} %{change_24h}) "
                f"long_score={ls} short_score={ss} "
                f"long_valid={lv} short_valid={sv}")

            # Neither direction qualifies
            if not lv and not sv:
                lp = long_result.get("pattern") or {}
                sp = short_result.get("pattern") or {}
                for pat in [lp, sp]:
                    if pat:
                        m = pat.get("metrics", {})
                        log(
                            f"[SCAN DEBUG] {symbol} score={pat.get('score')} "
                            f"impulse_ok={m.get('impulse_ok')} fib_ok={m.get('fib_ok')} "
                            f"bounce_ok={m.get('bounce_ok')} volume_ok={m.get('volume_ok')} "
                            f"reasons={','.join(pat.get('reasons', []))}"
                        )
                log(f"[SPOT SCAN] ⬜ {symbol} — valid pattern bulunamadı (long={ls} short={ss})")
                return

            # Choose the stronger valid direction
            if lv and sv:
                if ls >= ss:
                    bias, chosen_pattern = "LONG",  long_result["pattern"]
                    log(f"[SPOT SCAN] {symbol} — LONG wins ({ls} vs {ss})")
                else:
                    bias, chosen_pattern = "SHORT", short_result["pattern"]
                    log(f"[SPOT SCAN] {symbol} — SHORT wins ({ss} vs {ls})")
            elif lv:
                bias, chosen_pattern = "LONG",  long_result["pattern"]
                log(f"[SPOT SCAN] {symbol} — only LONG valid (score={ls})")
            else:
                bias, chosen_pattern = "SHORT", short_result["pattern"]
                log(f"[SPOT SCAN] {symbol} — only SHORT valid (score={ss})")

            # ── Distribution gate: suppress LONG if pump→distribution detected ─
            if bias == "LONG":
                try:
                    dist = detect_distribution_pattern(df, symbol=symbol)
                    if dist and dist.get("detected"):
                        log(
                            f"[SPOT SCAN] 🚫 {symbol} — LONG suppressed by DISTRIBUTION "
                            f"(score={dist['score']} impulse={dist['impulse_pct']}% "
                            f"rejection={dist['rejection_pct']}% action={dist['action']})"
                        )
                        return
                except Exception as _dist_err:
                    log(f"[DISTRIBUTION CHECK ERR] {symbol}: {_dist_err}")

            # ── Accumulation gate: suppress SHORT if dump→accumulation detected ─
            if bias == "SHORT":
                try:
                    accum = detect_accumulation_pattern(df, symbol=symbol)
                    if accum and accum.get("detected"):
                        log(
                            f"[SPOT SCAN] 🟢 {symbol} — SHORT suppressed by ACCUMULATION "
                            f"(score={accum['score']} drop={accum['drop_pct']}% "
                            f"recovery={accum['recovery_pct']}% action={accum['action']})"
                        )
                        return
                except Exception as _accum_err:
                    log(f"[ACCUMULATION CHECK ERR] {symbol}: {_accum_err}")


            if should_lock_symbol(symbol, bias):
                log(f"[SPOT SCAN] {symbol} locked — skipping repeated {bias} signal")
                return

            created = create_breakout_setup(
                symbol, bias, chosen_pattern, change_24h,
                candidate_source=candidate_source,
                long_score=ls, short_score=ss,
            )

            if created:
                sig_emoji = "✅" if chosen_pattern.get("signal") == "VALID" else "👁"
                log(f"[SPOT SCAN] {sig_emoji} {symbol} — {bias} setup created "
                    f"(score={chosen_pattern.get('score')}/100 source={candidate_source})")
                # Register in the appropriate legacy follow-up dict
                followup_entry = {
                    "detected_ts": now,
                    "remaining":   SPOT_FOLLOWUP_CHECKS,
                    "pattern":     chosen_pattern,
                    "change_24h":  change_24h,
                }
                if bias == "LONG":
                    SPOT_PATTERN_FOLLOWUP[symbol] = followup_entry
                else:
                    SPOT_LOSER_FOLLOWUP[symbol] = followup_entry
            else:
                log(f"[SPOT SCAN] {symbol} already has active setup, skipping duplicate {bias} signal")

        except Exception as e:
            log(f"[SPOT SCAN ERR] {symbol}: {e}")

    # ── Gainers ───────────────────────────────────────────────────────
    try:
        top = get_top_gainers_usdt(SPOT_TOP_N)
        coin_list = ", ".join(
            f"{row['symbol']}(%{round(float(row['priceChangePercent']), 2)})"
            for _, row in top.iterrows()
        )
        log(f"[SPOT SCAN] Taranan coinler (GAINERS): {coin_list}")

        for _, row in top.iterrows():
            if BinanceRateLimiter.is_banned():
                log("[SPOT SCAN SKIPPED] REST cooldown activated mid-scan — aborting gainers loop")
                break
            _evaluate_and_create(
                row["symbol"],
                round(float(row["priceChangePercent"]), 2),
                "GAINERS",
            )

    except Exception as e:
        log(f"[SPOT SCAN ERR] {e}")

    # ── Skip losers scan if REST banned mid-cycle ─────────────────────
    if BinanceRateLimiter.is_banned():
        log("[SPOT SCAN SKIPPED] REST cooldown active — skipping losers scan")
        return

    # ── Losers ────────────────────────────────────────────────────────
    try:
        losers = get_top_losers_usdt(10)
        loser_list = ", ".join(
            f"{row['symbol']}(%{round(float(row['priceChangePercent']), 2)})"
            for _, row in losers.iterrows()
        )
        log(f"[SPOT SCAN] En çok düşen 10 coin (LOSERS): {loser_list}")

        for _, row in losers.iterrows():
            if BinanceRateLimiter.is_banned():
                log("[SPOT SCAN SKIPPED] REST cooldown activated mid-scan — aborting losers loop")
                break
            _evaluate_and_create(
                row["symbol"],
                round(float(row["priceChangePercent"]), 2),
                "LOSERS",
            )

    except Exception as e:
        log(f"[SPOT SCAN LOSERS ERR] {e}")


def main():
    # Independent public-data signal workers; legacy trading is not started.
    global _crash_cooldown_until
    if os.path.exists(CRASH_BOUNCE_REST_STATE_FILE):
        with open(CRASH_BOUNCE_REST_STATE_FILE, encoding="utf-8") as handle:
            until = float(json.load(handle)["until"])
        if not math.isfinite(until):
            raise ValueError("Invalid persisted REST cooldown")
        _crash_cooldown_until = until
    _crash_start_services()
    # Temporary, non-trading R2 research archive pilot.
    try:
        from r2_parquet_pilot import start as _start_r2_parquet_pilot
        _start_r2_parquet_pilot(DATA_DIR)
    except Exception as exc:
        log("[R2 PARQUET PILOT] startup disabled: " + type(exc).__name__)
    # Separate CB2 real executor. NO modification to Crash Bounce entry/TP logic.
    # Starts only with explicit opt-in. Holds its own ledger, lock and order IDs.
    _cb2_real_dir = os.path.join(
        globals().get("DATA_DIR") or os.getenv("DATA_DIR", "/data"),
        "cb2_real_execution")
    # Existing CB2 positions must still be protected after disabling new BUYs.
    if (os.getenv("CB2_REAL_TRADING_ENABLED", "0") == "1"
            or os.path.exists(os.path.join(_cb2_real_dir, "cb2_real_orders.json"))
            or os.path.exists(os.path.join(_cb2_real_dir, "cb2_real_orders.initialized"))):
        try:
            from crash_night import BinanceBroker as _CB2BinanceBroker
            from cb2_real_executor import start_executor as _start_cb2_real
            _cb2_real = _start_cb2_real(
                _cb2_real_dir,
                os.path.abspath(os.getenv("CRASH_NIGHT_STATE_DIR", "").strip()
                                or os.path.join(DATA_DIR, "night_execution")),
                _CB2BinanceBroker(BINANCE_KEY, BINANCE_SECRET),
                _crash_telegram_receipt)
            if _cb2_real is not None:
                log("[CB2 REAL] isolated LIMIT executor started; Crash executor untouched")
        except Exception as exc:
            log("[CB2 REAL START ERR] " + type(exc).__name__
                + "; no CB2 orders will be submitted")
    # HBREAK/API2 public Binance calls use the SAME process-wide IP weight
    # accounting, in a lower priority band than Crash history and live TP.
    # A fresh V2 signal/history deadline or live BUY pending blocks paper REST,
    # not the Crash worker, existing positions, or protective account checks.
    try:
        from crash_paper_rest_priority import set_crash_priority_checker
        def _paper_must_yield_to_crash():
            if _crash_live_entry_priority_active():
                return True
            collector = globals().get('_CRASH_HISTORY_COLLECTOR')
            if collector is None:
                return False
            now = time.time()
            with collector.lock:
                return any(
                    job.get('phase') == 'signal'
                    and 0 <= now-float(job.get('as_of', 0)) < 280
                    for job in collector.jobs.values()
                    if isinstance(job, dict))
        set_crash_priority_checker(_paper_must_yield_to_crash)
        log("[CRASH REST PRIORITY] live TP/account > Crash V2 signal/history > "
            "API2 paper; paper budget 120 weight/min; "
            "paper requests deferred on fresh Crash signals")
    except Exception as exc:
        log("[CRASH REST PRIORITY ERROR] " + type(exc).__name__
            + "; paper Binance calls retain independent low budget")
    # TickerDB daily US stock paper research; independent, opt-in, no trading.
    log("[STOCK BULL FLAG PAPER] disabled")
    # Bull Flag paper-only research; no broker imports or real orders.
    if os.getenv("BULL_FLAG_PAPER_ENABLED", "0") == "1":
        try:
            from bull_flag_paper import start as _bull_flag_paper_start
            log("[BULL FLAG PAPER] started=%s" % _bull_flag_paper_start())
        except Exception as exc:
            log("[BULL FLAG PAPER START ERR] " + type(exc).__name__)
    # Hammer/Morning Star independent 8h paper observer; no broker imports.
    if os.getenv("CANDLESTICK_PAPER_ENABLED", "0") == "1":
        try:
            from candlestick_paper import start as _candlestick_paper_start
            log("[CANDLESTICK PAPER] started=%s" % _candlestick_paper_start())
        except Exception as exc:
            log("[CANDLESTICK PAPER START ERR] " + type(exc).__name__)
    # BTC hourly direction observer: read-only research, not part of trading decisions.
    # Feature is opt-in (BTC_DIRECTION_OBSERVER_ENABLED=1) and yields to live TP/entry.
    try:
        from btc_hourly_direction import start as _btc_direction_start
        _btc_direction_start(priority_checker=lambda: (
            _crash_live_entry_priority_active()
            or BinanceRateLimiter.is_banned()
            or time.time() < _crash_cooldown_until))
        log("[BTC DIRECTION] optional hourly read-only observer initialized")
    except Exception as exc:
        log(f"[BTC DIRECTION START ERR] {type(exc).__name__}: {str(exc)[:160]}")
    # BTC AI SCALP SHEETS: read-only Gemini paper research, no orders/Telegram.
    # Isolated daemon is opt-in and errors never propagate into Crash/CB2.
    if os.getenv("BTC_AI_SCALP_SHEETS_ENABLED", "0") == "1":
        try:
            from btc_ai_scalp_scheduler import start as _btc_ai_scalp_start
            _btc_ai_scalp_start()
            log("[BTC AI SCALP SHEETS] optional paper scheduler initialized")
        except Exception as exc:
            log(f"[BTC AI SCALP SHEETS START ERR] {type(exc).__name__}: {str(exc)[:160]}")
    # Daily profit high-water paper OBSERVER: only signed account/position GET
    # and public orderbook GET. No real buy/TP/cancel actions or trading locks.
    if os.getenv("DAILY_PROFIT_PAPER_ENABLED", "0") == "1":
        try:
            from daily_profit_lock_paper import start as _daily_profit_paper_start
            _daily_profit_paper_start()
            log("[PROFIT-PAPER] high-water observer started; NO REAL ORDERS")
        except Exception as exc:
            log(f"[PROFIT-PAPER START ERR] {type(exc).__name__}: {str(exc)[:160]}")
    # CoinBeacon API2: six isolated PAPER-ONLY strategies. Never imports or
    # calls the real Binance broker; No HBREAK data source required.
    # An import check is useful even when the monitor is disabled.
    try:
        import coinbeacon_six_paper as _cb2_paper
        log("[CB-API2] paper module import OK")
        if os.getenv("COINBEACON_SIX_PAPER_ENABLED", "0") == "1":
            _cb2_paper.start()
            log("[CB-API2] six independent paper-only monitors started")
    except Exception as exc:
        log(f"[CB-API2 START ERR] {type(exc).__name__}: {str(exc)[:180]}")
    if os.getenv("CRASH_RESEARCH_REST_ENABLED", "1") != "1":
        log("[CRASH REST PRIORITY] non-history research Binance REST disabled; "
            "WS/cache/archive -> Bybit/Coinbase -> scoped 15m Binance REST last resort="
            + os.getenv("CRASH_HISTORY_REST_LAST_RESORT_ENABLED", "1") + "; "
            "account, orders and TP REST UNCHANGED")
    global _CRASH_DAY_TRADER_WS_FEED
    # A single existing Binance Futures WS socket feeds both V2 and the
    # read-only crypto Day Trader dataset. No extra REST or WS subscription.
    if os.getenv("CRASH_DAY_TRADER_WS_ENABLED", "1") != "0":
        try:
            from day_trader_ws_feed import DayTraderWsFeed
            feed_dir = os.path.join(DATA_DIR, "day_trader_ws")
            _CRASH_DAY_TRADER_WS_FEED = DayTraderWsFeed(feed_dir, log=log)
            _CRASH_DAY_TRADER_WS_FEED.start()
            log(f"[DAY TRADER WS] ACTIVE | 15m closed only | file={feed_dir} | no REST")
        except Exception as error:
            _CRASH_DAY_TRADER_WS_FEED = None
            log(f"[DAY TRADER WS START ERR] {type(error).__name__}; V2 unaffected")
    log(f"[START] CRASH BOUNCE V2 ONLY; Fibonacci disabled; executor={_CRASH_NIGHT.summary() if _CRASH_NIGHT else 'off'}")
    # REST cooldown applies only to metadata/history; WS may start immediately.
    try:
        import threading as _st_threading
        for tf in ('15m','1h','4h','1d'):
            _st_threading.Thread(target=_bybit25_watch,args=(tf,),daemon=True,name='bybit-st25-'+tf).start()
        _st_threading.Thread(target=_btc_st_watch, daemon=True, name="btc-st15").start()
        import eth_pattern_context
        _st_threading.Thread(target=eth_pattern_context.run,args=(_btc_st_signal,log),daemon=True,name="eth-st15").start()
        _st_threading.Thread(target=_btc_higher_watch, daemon=True, name="btc-higher").start()
        from supertrend_paper import run as _st_run
        _st_threading.Thread(target=_st_run, args=(DATA_DIR, log), daemon=True, name="st-paper").start()
    except Exception as exc:
        log(f"[ST PAPER] startup error {type(exc).__name__}")
    _crash_bounce_worker()

# SuperTrend STRATEGY adapted from © KivancOzbilgic
# This source code is subject to the Mozilla Public License 2.0 https://mozilla.org/MPL/2.0/
def _btc_st_signal(rows, boundary, ma=False, period=900000, bands=None):
    history = []
    ema = None
    bars = [b for b in rows if int(b[6]) < boundary]
    if len(bars) < 200 or any(int(b[0]) != boundary - i*period or
                              int(b[6]) != int(b[0])+period-1
                              for i,b in enumerate(reversed(bars),1)):
        raise ValueError("missing closed candle")
    prev = lower = upper = None
    atr = 0.0
    side = "BUY"
    for i, b in enumerate(bars):
        h,l,c = map(float,b[2:5])
        ema = c if ema is None else ema + (c-ema)*2/101
        tr = h-l if prev is None else max(h-l,abs(h-prev),abs(l-prev))
        atr = atr + tr/10 if i < 10 else 0.9*atr + 0.1*tr
        if i >= 9:
            lo,hi = (h+l)/2-3*atr, (h+l)/2+3*atr
            if ma:
                lo,hi = ema-0.5*atr,ema+0.5*atr
            old = side
            if lower is not None:
                if side == "SELL" and c > upper:
                    side = "BUY"
                elif side == "BUY" and c < lower:
                    side = "SELL"
                if prev > lower:
                    lo = max(lo,lower)
                if prev < upper:
                    hi = min(hi,upper)
            lower,upper = lo,hi
            history.append((int(b[6])+1,old,side,c))
            if bands is not None:
                bands.append((int(b[6])+1,side,c,upper if side=="SELL" else lower,atr))
        prev = c
    return history


def _btc_st_rows(st, ma):
    from datetime import datetime, timezone, timedelta
    def label(s):
        return "🟢 BUY" if s == "BUY" else "🔴 SELL"
    def change(a,b):
        return a+" → "+b if a != b else "—"
    result = []
    for (t,a,b,p),(u,x,y,q) in zip(st,ma):
        if t != u or p != q:
            raise ValueError("unaligned candles")
        stamp = datetime.fromtimestamp(t/1000,timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M")
        result.append([stamp,p,label(b),label(y),"İkisi de "+b if b==y else "Ayrışıyor",
                       change(a,b),change(x,y)])
    return result[::-1]


def _btc_flip_scores(rows, refs=None):
    refs = list(refs or [None, None])
    scores = []
    for row in reversed(rows):
        price = float(row[1])
        outcomes = []
        for k in range(2):
            if "→" in row[5+k]:
                refs[k] = price
                outcome = "Yeni sinyal"
            elif refs[k] is None:
                outcome = "Referans yok"
            elif price == refs[k]:
                outcome = "Yatay"
            else:
                correct = (price > refs[k]) == row[2+k].endswith("BUY")
                outcome = "Doğru" if correct else "Yanlış"
            outcomes.append(outcome)
        scores.append([v if v is not None else "" for v in refs] + outcomes)
    return scores[::-1]


def _btc_st_publish(rows, title="BTCUSDT 15 dk", metrics=None):
    from gspread.exceptions import WorksheetNotFound
    header = ["Kapanış (TSİ)","Spot USDT","SuperTrend 10×3","ST MA · EMA100 / 10×0,5",
              "Ortak durum","SuperTrend değişimi","ST MA değişimi", "Sonraki kapanış", "15 dk değişim (%)", "ST · 15 dk sonuç", "ST MA · 15 dk sonuç"]
    legacy = header
    header = legacy[:7] + ["ST son dönüş fiyatı","ST MA son dönüş fiyatı","ST sonuç","ST MA sonuç"]
    base = previous_header = header
    span = "A1:K1"
    if metrics:
        import btc_flag_context
        import btc_virtual_direction as virtual
        previous_header = base + btc_flag_context.HEADERS
        header = previous_header + virtual.HISTORY
        span = "A1:AI1"
    seed = _btc_flip_scores(rows)
    rows = rows[:96]
    client = _get_gspread_client()
    if hasattr(client,"set_timeout"):
        client.set_timeout(12)
    book = client.open_by_key(GOOGLE_SHEETS_ID)
    try:
        tab = book.worksheet(title)
    except WorksheetNotFound:
        tab = book.add_worksheet(title=title,rows=100,cols=11)
    current = tab.row_values(1)
    if current and current not in (header,header[:7],legacy,base,previous_header):
        raise ValueError("unexpected BTC header")
    if tab.col_count < len(header):
        tab.resize(cols=len(header))
    if current != header:
        tab.freeze(rows=1)
        tab.format(span,{"backgroundColor":{"red":0.07,"green":0.19,"blue":0.31},
                            "textFormat":{"bold":True,"foregroundColor":{"red":1,"green":1,"blue":1}},
                            "wrapStrategy":"WRAP"})
        book.batch_update({"requests":[{"updateDimensionProperties":{
            "range":{"sheetId":tab.id,"dimension":"COLUMNS","startIndex":i,"endIndex":i+1},
            "properties":{"pixelSize":width},"fields":"pixelSize"}}
            for i,width in enumerate([165,110,155,210,130,175,155,145,145,145,165])]})
        tab.update(range_name=span,values=[header],raw=True)
    latest = tab.row_values(2)
    fresh = [row for row in rows if not latest or row[0]>latest[0]]
    if fresh:
        tab.insert_rows(fresh,row=2,value_input_option="RAW")
    # Rebuild from recorded flips, including history predating the scoring change.
    recorded = tab.get("A2:G", value_render_option="UNFORMATTED_VALUE")
    if [r[0] for r in recorded[:len(rows)]] != [r[0] for r in rows]:
        raise ValueError("unexpected BTC time series")
    refs = [None, None]
    if len(recorded) <= len(seed):
        refs = [v or None for v in seed[len(recorded)-1][:2]]
    first = []
    if current in (header,base,previous_header):
        first = tab.row_values(len(recorded)+1, value_render_option="UNFORMATTED_VALUE")
        for k in range(2):
            if len(first)>7+k and first[7+k] != "":
                refs[k] = float(first[7+k])
    values = _btc_flip_scores(recorded, refs)
    count = len(values) if current != header or len(first)<11 or first[9:11] != values[-1][2:] else max(2,len(fresh))
    tab.update(range_name="H2:K"+str(count+1),values=values[:count],raw=True)
    if metrics:
        n = len(rows) if current != header else min(len(rows),len(fresh)+21)
        area = "L2:AC"+str(n+1)
        prior = tab.get(area, value_render_option="UNFORMATTED_VALUE")
        output = []
        for i, computed in enumerate(metrics[:n]):
            saved = list(prior[i]) if i<len(prior) else []
            if len(saved)==18 and saved[-1]==computed[-1]:
                for k in (6,7,14,15,16):
                    if saved[k]=="":
                        saved[k]=computed[k]
                output.append(saved)
            else:
                output.append(computed)
        tab.update(range_name=area,values=output,raw=True)
        # Backfill the initial history once. Only fill inserted rows subsequently.
        history_n = len(recorded) if current != header or len(first)<35 else max(1,len(fresh))
        history = virtual.history_values(recorded, history_n)
        tab.update(range_name="AD2:AI"+str(history_n+1),values=history,raw=True)
    check = tab.row_values(2, value_render_option="UNFORMATTED_VALUE")
    if check[:7] != rows[0] or check[7:11] != values[0] or (metrics and len(check)<29):
        raise ValueError("BTC sheet readback")
    if metrics:
        if check[29:35] != history[0]:
            raise ValueError("BTC direction readback")
        log(f"[BTC DIRECTION] {check[0]} {check[29]} bull={check[30]} bear={check[31]} rows={history_n}")
    log(f"[BTC ST15] verified {check[0]} results={check[9:11]} distance={check[11:13]}")
    log(f"[{title}] Sheets OK tab={tab.id} added={len(fresh)} {check[0]} {check[2:5]}")


def _btc_higher_watch():
    import time, requests, btc_flag_context
    done, pending = {}, {}
    btc_flag_context.higher_st = cache = {}
    while True:
        now = int(time.time()*1000) - 6000
        for tf, period, title in (("1h",3600000,"BTCUSDT 1 saat"),
                                  ("4h",14400000,"BTCUSDT 4 saat"),
                                  ("1d",86400000,"BTCUSDT 1 gün")):
            end = now//period*period
            if done.get(tf) == end or pending.get(tf,(None,))[0] == end:
                continue
            for host in ("data-api.binance.vision","api.binance.com"):
                try:
                    r = requests.get("https://"+host+"/api/v3/klines",params={
                        "symbol":"BTCUSDT","interval":tf,"limit":1000,"endTime":end-1},timeout=5)
                    r.raise_for_status()
                    bars = r.json()
                    st = _btc_st_signal(bars,end,False,period)
                    ma = _btc_st_signal(bars,end,True,period)
                    cache[tf,end] = st[-1][2]
                    cache.pop((tf,end-2*period),None)
                    pending[tf] = (end,title,_btc_st_rows(st,ma))
                    break
                except Exception as exc:
                    log(f"[BTC HTF] {tf} data {type(exc).__name__}")
        for tf,(end,title,rows) in list(pending.items()):
            try:
                _btc_st_publish(rows,title)
                done[tf] = end
                del pending[tf]
            except Exception as exc:
                log(f"[BTC HTF] {tf} Sheets {type(exc).__name__}")
        delay = (now//3600000+1)*3600+6-time.time()
        time.sleep(max(1,min(90,delay)))



def _bybit25_notify(db, data, end):
    import re
    from datetime import datetime, timezone, timedelta
    if data.get('source') != 'Bybit' or data.get('end') != end:
        raise ValueError('Stale feed')
    coins = data['coins']
    if not 1 <= len(coins) <= 25:
        raise ValueError('Incomplete universe')
    known = {c['symbol']:c for c in coins if re.fullmatch(r'[^\W_]{1,30}USDT',c['symbol'])}
    if len(known) != len(coins):
        raise ValueError('Invalid universe')
    changes = {}
    for row in data['rows']:
        if row.get('time') != end:
            continue
        sym = row['symbol']
        old, new = row['from'], row['to']
        if sym in known and {old,new} == {'BUY','SELL'} and known[sym]['side']==new:
            changes[sym] = (old,new)
    with db:
        db.execute('delete from delivered where bar < ?', (end-7*86400000,))
        pending = [s for s in sorted(changes,key=lambda s:known[s]['rank'])
                   if db.execute('insert or ignore into delivered values (?,?)',(end,s)).rowcount]
    if pending:
        stamp=datetime.fromtimestamp(end/1000,timezone(timedelta(hours=3))).strftime('%d.%m.%Y %H:%M')
        label={'15m':'15 dk','1h':'1 saat','4h':'4 saat','1d':'1 gün'}[data.get('tf','15m')]
        lines=[f'Bybit İlk 25 | Supertrend {label}',f'{stamp} TSİ · Mum kapanışı']
        for sym in pending:
            old,new=changes[sym]
            lines.append(('🟢' if new=='BUY' else '🔴')+f' {sym}  {old} → {new}')
        sent=tg_send('\n'.join(lines),source='BYBIT_ST25')
        log(f'[BYBIT ST25] bar={end} changes={len(pending)} telegram={sent}')
        if not sent:
            with db:
                db.executemany('delete from delivered where bar=? and symbol=?',[(end,s) for s in pending])
            return False
    return data.get('status')=='ok' and not data.get('errors')


def bybit25_candidates(data, end, now):
    import re
    if (type(end) is not int or end % 900000 or not 0 <= now-end/1000 <= 120
            or data.get('end') != end or data.get('source') != 'Bybit'
            or data.get('ws') is not True or data.get('status') != 'ok'
            or data.get('errors') != 0 or not 0 <= now-data['rank_ts'] <= 22200):
        return []
    coins = data['coins']
    if not 1 <= len(coins) <= 25:
        return []
    selected = {c['symbol']:c for c in coins}
    if len(selected) != len(coins):
        return []
    seen = set()
    result = []
    for row in data['rows']:
        if row.get('time') != end:
            continue
        sym = row['symbol']
        if sym in seen:
            return []
        seen.add(sym)
        coin = selected.get(sym)
        if (coin and re.fullmatch(r'[A-Z0-9]{1,30}USDT',sym) and coin['rank']==row['rank']
                and row['from']=='SELL' and row['to']=='BUY' and coin['side']=='BUY'):
            result.append((coin['rank'],sym))
    return sorted(result)

import threading as _st25_threads
_st25_lock = _st25_threads.Lock()
_st25_claims = {}

def _bybit25_offer(data,end):
    import time
    import bull_pattern_entry_policy as policy
    executor=globals().get('_CRASH_NIGHT')
    if executor is None or not policy.BYBIT25_ENABLED or end//1000 < executor.started:
        return
    tf=data.get('tf','15m')
    if tf not in policy.BYBIT25_RULES:
        return
    seconds,divisor=policy.BYBIT25_RULES[tf]
    if end%(seconds*1000):
        return
    for rank,symbol in bybit25_candidates(data,end,time.time()):
        t=end//1000
        record=dict(strategy=policy.BYBIT25,symbol=symbol,created_at=t,source='Bybit',
                    tf=tf,signal_id=f'st25:{t}:{symbol}',initial_status='SELL_TO_BUY',initial_position=1/divisor)
        with _st25_lock:
            if _st25_claims.get(symbol,0)>=end:
                continue
            accepted=executor.submit_bull(record)
            if accepted:
                _st25_claims[symbol]=end
        log(f'[BYBIT ST25 ENTRY] {symbol} bar={end} queued={accepted}')

def _bybit25_watch(tf="15m"):
    import os, sqlite3, time, requests
    os.makedirs(DATA_DIR,exist_ok=True)
    seconds={'15m':900,'1h':3600,'4h':14400,'1d':86400}[tf]
    suffix='' if tf=='15m' else '/'+tf
    filename='bybit25_notify.sqlite' if tf=='15m' else f'bybit25_notify_{tf}.sqlite'
    db=sqlite3.connect(os.path.join(DATA_DIR,filename))
    db.execute('create table if not exists delivered (bar integer, symbol text, primary key(bar,symbol))')
    offered=None
    log(f'[BYBIT ST25] {tf} Telegram watcher started')
    first_close=int(time.time()//seconds+1)*seconds
    if tf!='15m':
        time.sleep(max(0,first_close+12-time.time()))
    while True:
        now=time.time()
        end=int(now//seconds)*seconds*1000
        # First eligible close after the operator requested notifications.
        if end < 1797795900000 or now-end/1000 < 12:
            time.sleep(max(1,min(60,max(1797795900,end/1000)+12-now)))
            continue
        try:
            r=requests.get('https://mrp-pattern-feed.onrender.com/supertrend'+suffix,timeout=(6,75),allow_redirects=False)
            r.raise_for_status()
            if int(time.time()//seconds)*seconds*1000 != end:
                continue
            data=r.json()
            if data.get('tf','15m')!=tf:
                raise ValueError('Wrong timeframe')
            if tf!='1d' and offered!=end and data.get('end')==end and data.get('status')=='ok' and data.get('ws') is True:
                offered=end
                try:
                    _bybit25_offer(data,end)
                except Exception as exc:
                    log('[BYBIT ST25 ENTRY] skipped '+type(exc).__name__)
            if _bybit25_notify(db,data,end):
                log(f'[BYBIT ST25] checked {tf} bar={end}')
                time.sleep(max(1,end/1000+seconds+12-time.time()))
                continue
        except Exception as exc:
            log(f'[BYBIT ST25] feed error {type(exc).__name__}')
        time.sleep(45)

def _btc_st_watch():
    import sqlite3, time, requests, os
    from datetime import datetime, timezone, timedelta
    os.makedirs(DATA_DIR,exist_ok=True)
    db = sqlite3.connect(os.path.join(DATA_DIR,"btc_st_alert.sqlite"))
    db.execute("create table if not exists seen (bar integer primary key)")
    log("[BTC ST15] started spot ATR10 x3")
    published = None
    while True:
        boundary = int((time.time()-6)//900)*900000
        try:
            if published != boundary:
                for host in ("data-api.binance.vision","api.binance.com"):
                    try:
                        r = requests.get("https://"+host+"/api/v3/klines",params={
                            "symbol":"BTCUSDT","interval":"15m","limit":1000,
                            "endTime":boundary-1},timeout=12)
                        r.raise_for_status()
                        bars = r.json()
                        bands, ma_bands = [], []
                        st = _btc_st_signal(bars,boundary,bands=bands)
                        ma = _btc_st_signal(bars,boundary,True,bands=ma_bands)
                        _,old,side,price = st[-1]
                        _,before,now,_ = ma[-1]
                        import btc_flag_context
                        series = btc_flag_context.build(st,ma,bands,ma_bands)
                        btc_flag_context.publish(boundary, side, now, series, bars=bars)
                        import eth_pattern_context
                        eth_pattern_context.publish_btc(boundary,st,ma)
                        break
                    except Exception:
                        if host == "api.binance.com":
                            raise
                with db:
                    claimed = db.execute("insert or ignore into seen values (?)",(boundary,)).rowcount
                stamp = datetime.fromtimestamp(boundary/1000,timezone(timedelta(hours=3))).strftime("%d.%m.%Y %H:%M")
                log(f"[BTC ST15] {stamp} TSİ {old}->{side} close={price}")
                changes = [f"{name} {a} → {b}" for name,a,b in
                           [("SuperTrend",old,side),("ST MA",before,now)] if a!=b]
                retry = False
                if claimed and changes:
                    body = "\n".join(changes)
                    sent = tg_send(f"BTCUSDT Spot | 15 dk\n{body}\nSuperTrend {side} · ST MA {now}\nKapanış {price:.2f} USDT | {stamp} TSİ\nYalnızca bildirim",source="BTC_ST15")
                    log(f"[BTC ST15] telegram={sent}")
                    if not sent:
                        with db:
                            db.execute("delete from seen where bar=?",(boundary,))
                        retry = True
                _btc_st_publish(_btc_st_rows(st,ma),metrics=list(series.values())[::-1])
                if retry:
                    time.sleep(60)
                    continue
                published = boundary
            time.sleep(max(2,boundary/1000+906-time.time()))
        except Exception as exc:
            log(f"[BTC ST15] error {type(exc).__name__} {getattr(getattr(exc,'response',None),'status_code','')}")
            time.sleep(90)


# ===================== ENTRY =====================

if __name__=="__main__":
    try:
        import threading as _ew_threading
        from elliott_archive import run as _archive_waves
        _ew_threading.Thread(target=_archive_waves, daemon=True, name="elliott-archive").start()
    except Exception as _ew_error:
        print('EW_ARCHIVE disabled', type(_ew_error).__name__, flush=True)
    # Independent paper-only study; never passes decisions into the broker.
    if os.getenv("BTC_SCALP_V2_ENABLED","0")=="1":
        try:
            import threading as _scalp_v2_threading
            from btc_ai_scalp_v2 import run as _scalp_v2_run
            _scalp_v2_threading.Thread(target=_scalp_v2_run,daemon=True,name="btc-scalp-v2-paper").start()
        except Exception as _scalp_v2_error:
            print("BTC_SCALP_V2 disabled",type(_scalp_v2_error).__name__,flush=True)
    main()

                         


    





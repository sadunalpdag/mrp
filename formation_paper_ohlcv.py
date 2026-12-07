"""Read-only Binance USD-M candles for paper outcomes, off the signal path.

A single bounded worker reuses genuine Binance WS/history cache and fills only
missing closed bars. All REST requests use the shared lowest-priority IP budget.
Callers never wait for network or pacing: unfinished windows remain pending.
"""
import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from crash_rest_budget import BUDGET, RateDeferred, estimated_weight

STEP = 900_000
PATH = "/fapi/v1/klines"
SOURCE = "BINANCE_FUTURES"
LOG = logging.getLogger(__name__)
MAX_PENDING = 512
MAX_SYMBOLS = 300
MAX_BARS = 1000
NATIVE_TAGS = {"BINANCE_CACHE_WS", "BINANCE_ARCHIVE", "BINANCE_REST", "BINANCE_FUTURES_WS"}


def _valid(rows, start, end):
    found = {}
    for row in rows if isinstance(rows, list) else []:
        try:
            if len(row) > 12 and row[12] not in NATIVE_TAGS:
                continue
            t = int(row[0])
            o, h, l, c, v = map(float, row[1:6])
            if (start <= t < end and t % STEP == 0 and int(row[6]) == t + STEP - 1
                    and all(math.isfinite(x) for x in (o, h, l, c, v))
                    and min(o, h, l, c) > 0 and v >= 0 and l <= min(o, c) <= max(o, c) <= h):
                found[t] = [t, o, h, l, c, v]
        except (ValueError, TypeError, IndexError, OverflowError):
            continue
    return found


def _read(path):
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class PaperCandles:
    def __init__(self, budget=BUDGET, clock=time.time, get=urlopen, root=None):
        self.budget, self.clock, self.get = budget, clock, get
        self.root = Path(root or os.getenv("DATA_DIR", "/data"))
        self.lock = threading.Condition()
        self.pending = OrderedDict()
        self.cache = OrderedDict()
        self.worker = None
        self.ws_stamp = None
        self.ws = {}

    def window(self, symbol, start, end):
        """Return a complete exact window or ([], False), enqueueing missing data."""
        if (not isinstance(symbol, str) or not symbol.endswith("USDT") or
                not symbol.isalnum() or len(symbol) > 40 or start % STEP or end % STEP
                or not 0 < (end - start) // STEP <= 192
                or end > int(self.clock()*1000)//STEP*STEP):
            return [], False
        key = (symbol, start, end)
        with self.lock:
            rows = self.cache.get(symbol, {})
            if all(t in rows for t in range(start, end, STEP)):
                self.cache.move_to_end(symbol)
                return [list(rows[t]) for t in range(start, end, STEP)], True
            if key not in self.pending and len(self.pending) < MAX_PENDING:
                self.pending[key] = 0
            if self.pending and (self.worker is None or not self.worker.is_alive()):
                self.worker = threading.Thread(target=self._run, name="formation-paper-binance", daemon=True)
                self.worker.start()
            self.lock.notify()
        return [], False

    def _remember(self, symbol, rows):
        with self.lock:
            saved = self.cache.setdefault(symbol, {})
            saved.update(rows)
            # Retain most recent insertion, not newest timestamp: old backlog must finish too.
            for t in rows:
                saved[t] = saved.pop(t)
            while len(saved) > MAX_BARS:
                del saved[next(iter(saved))]
            self.cache.move_to_end(symbol)
            while len(self.cache) > MAX_SYMBOLS:
                self.cache.popitem(last=False)

    def _disk(self, symbol, start, end):
        path = self.root / "crash_bounce_ws_candles.json"
        try:
            stamp = path.stat().st_mtime_ns
            if stamp != self.ws_stamp:
                value = _read(path)
                if isinstance(value, dict):
                    self.ws, self.ws_stamp = value, stamp
        except OSError:
            pass
        history = _read(self.root / "crash_research" / "history_cache" / (symbol + ".json"))
        rows = _valid(history, start, end)
        rows.update(_valid(self.ws.get(symbol), start, end))
        return rows

    def _rest(self, symbol, start, end):
        params = dict(symbol=symbol, interval="15m", startTime=start, endTime=end-1,
                      limit=(end-start)//STEP)
        self.budget.reserve("paper", estimated_weight(PATH, params, "GET"), endpoint="GET:"+PATH)
        try:
            with self.get("https://fapi.binance.com" + PATH + "?" + urlencode(params), timeout=10) as r:
                self.budget.observe(r.headers, r.status, r.headers.get("Retry-After", 0))
                return _valid(json.load(r), start, end)
        except HTTPError as exc:
            self.budget.observe(exc.headers, exc.code, exc.headers.get("Retry-After", 0))
            exc.close()
            raise

    def _fill(self, key):
        symbol, start, end = key
        self._remember(symbol, self._disk(symbol, start, end))
        with self.lock:
            rows = dict(self.cache.get(symbol, {}))
        missing = [t for t in range(start, end, STEP) if t not in rows]
        if not missing:
            return True
        # One contiguous gap per admission. Never refetch cache-covered bars.
        first = missing[0]
        finish = first + STEP
        while finish < end and finish not in rows:
            finish += STEP
        new = self._rest(symbol, first, finish)
        self._remember(symbol, new)
        if not all(t in new for t in range(first, finish, STEP)):
            return False  # listing/data gap: try later, never invent a result
        with self.lock:
            return all(t in self.cache.get(symbol, {}) for t in range(start, end, STEP))

    def _run(self):
        print("[FORMATION PAPER OHLCV] Binance USD-M cache + low-priority REST; detection unchanged", flush=True)
        while True:
            with self.lock:
                now = self.clock()
                key = next((k for k, due in self.pending.items() if due <= now), None)
                if key is None:
                    self.lock.wait(timeout=5)
                    continue
                # Keep the in-flight key in the queue, so scans don't duplicate it.
                self.pending[key] = float("inf")
            delay = 0
            try:
                self._fill(key)  # incomplete windows are requested again by the next scan
            except RateDeferred as exc:
                delay = max(5, exc.seconds)
            except Exception as exc:
                LOG.warning("Formation paper candles pending %s: %s", key[0], type(exc).__name__)
            with self.lock:
                if delay:
                    self.pending[key] = self.clock() + delay
                    self.pending.move_to_end(key)
                else:
                    self.pending.pop(key, None)


_READER = PaperCandles()


def window(symbol, start, end):
    return _READER.window(symbol, start, end)

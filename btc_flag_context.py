"""Shared closed BTC spot candle from the existing 15m worker."""
import time

_snapshot = None

def publish(boundary, st, ma):
    global _snapshot
    _snapshot = (boundary, st, ma)

def direction(ms):
    boundary = ms // 900000 * 900000
    deadline = time.monotonic() + 22
    while True:
        snap = _snapshot
        if snap and snap[0] == boundary:
            _, st, ma = snap
            return st, ma, st if st == ma else "AYRIŞIYOR"
        if time.monotonic() >= deadline:
            return ("VERİ YOK",) * 3
        time.sleep(0.25)

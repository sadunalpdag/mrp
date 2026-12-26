"""Counterfactual market TP after external real closes; reporting only.

Use the actual entry fill timestamp and order TP price, not the signal price.
Reuse the existing bounded, low-priority Binance futures 15m candle reader.
A target touch in a partial boundary candle alone is not a proven hit or miss.
"""
import json
import math
import sqlite3
from pathlib import Path

from formation_paper_ohlcv import STEP, window
from formation_filters_v2 import VERSION

TITLE = "FORMASYON_HARICI_SANAL"
HEADERS = ["ID", "Coin", "Pattern", "TF", "Actual fill UTC ms", "External close UTC ms",
           "Entry", "Target", "8h market TP", "24h market TP"]
WINDOW = 21 * 86400000
LEGACY = {"MORNING_STAR_1H_V1": ("Morning Star", "1h"),
          "MORNING_STAR_15M_24H_V1": ("Morning Star", "15m"),
          "BULL_FLAG_15M_V1": ("Bull Flag (eski)", "15m"),
          "BULL_FLAG_1H_FORMING_V1": ("Bull Flag (eski)", "1h")}


def positive(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def evaluate(symbol, entry, target, hours, now, reader=window):
    stop = entry + hours * 3600000
    start = entry // STEP * STEP
    end = (stop + STEP - 1) // STEP * STEP
    if now < end:
        return "PENDING"
    bars, complete = reader(symbol, start, end)
    # A missing bar can't be interpreted as a failed TP.
    if not complete or [bar[0] for bar in bars] != list(range(start, end, STEP)):
        return "NO_DATA"
    partial = False
    for t, _, high, _, *_ in bars:
        if high >= target:
            if t >= entry and t + STEP <= stop:
                return "TP"
            partial = True
    return "AMBIGUOUS" if partial else "NO_TP"


def rows(root, ledger, now, reader=window):
    if not Path(ledger).exists():
        return [HEADERS]
    with open(ledger, encoding="utf8") as f:
        orders = json.load(f)["orders"]
    out = []
    with sqlite3.connect(Path(root) / "external_formation_followup.sqlite3", timeout=10) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS outcomes(
            id TEXT, entry INTEGER, target REAL, hours INTEGER, outcome TEXT,
            PRIMARY KEY(id, entry, target, hours))""")
        for ident, o in orders.items():
            strategy = o.get("strategy")
            if o.get("phase") != "CLOSED_EXTERNALLY" or not positive(o.get("filled_qty")):
                continue
            if strategy == VERSION:
                kind, tf = o.get("pattern"), o.get("tf")
                if kind not in ("bull-flag", "bull-pennant", "Hammer", "Morning Star"):
                    continue
            elif strategy in LEGACY:
                kind, tf = LEGACY[strategy]
            else:
                continue
            entry, price, target = (positive(o.get(key)) for key in ("entry_filled_at", "entry_avg_price", "tp"))
            closed = positive(o.get("flat_confirmed_at"))
            if not entry or not now-WINDOW <= entry*1000 <= now:
                continue
            entry = int(entry*1000)
            symbol = o.get("symbol", "")
            outcomes = []
            for h in (8, 24):
                if not price or not target or target <= price:
                    outcomes.append("NO_DATA")
                    continue
                key = (ident, entry, target, h)
                old = db.execute("SELECT outcome FROM outcomes WHERE id=? AND entry=? AND target=? AND hours=?", key).fetchone()
                result = old[0] if old else evaluate(symbol, entry, target, h, now, reader)
                if not old and result in ("TP", "NO_TP", "AMBIGUOUS"):
                    db.execute("INSERT OR REPLACE INTO outcomes VALUES(?,?,?,?,?)", (*key,result))
                outcomes.append(result)
            out.append([ident,symbol,kind,tf,entry,int(closed*1000) if closed else "",price or "",target or "",*outcomes])
    return [HEADERS]+sorted(out, key=lambda r:(r[4],r[0]), reverse=True)

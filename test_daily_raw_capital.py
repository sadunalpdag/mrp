import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import crash_daily_performance as p
from profit_lock_live import LiveProfitLock
from fixed_profit_target import initial_state
from test_profit_lock_live import FakeExecutor

class RawDailyCapital(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        env = patch.dict(os.environ, {"DATA_DIR": str(self.root),
                                     "CRASH_FIXED_PROFIT_RAW_EQUITY": "1",
                                     "DAILY_PROFIT_PAPER_ENABLED": "0"})
        env.start()
        self.addCleanup(env.stop)
        self.at = datetime(2026,12,8,21,44,tzinfo=timezone.utc)

    def put(self, filename, mode, equity, at, definition=None):
        data = {"mode":mode, "last_equity":str(equity), "sampled_at":at.isoformat()}
        if definition:
            data["definition"] = definition
        (self.root / filename).write_text(json.dumps(data))

    def update(self, at, price=100000):
        return p.update(self.root, [{"symbol":"BTCUSDT","lastPrice":str(price)}],
                        SimpleNamespace(state={"orders":{}}), at.timestamp())

    def test_raw_equity_replaces_adjusted_on_same_day_without_fake_profit(self):
        self.put(p.LIVE_OBSERVER,"LIVE_VERIFIED","200.01",self.at)
        old = self.update(self.at)
        self.assertEqual(old[1][3],200.01)
        later = self.at + timedelta(minutes=2)
        self.put(p.RAW_OBSERVER,"LIVE_RAW","1947.35",later,"TOTAL_MARGIN_BALANCE")
        rows = self.update(later)
        self.assertEqual(rows[1][1:6],[1947.35,1947.35,1947.35,0.0,0.0])
        self.assertIn("geçiş",rows[1][-1])
        stored = json.loads((self.root/p.FILE_NAME).read_text())
        self.assertEqual(stored["days"]["2026-12-08"]["prior_observation"]["last_equity"],"200.01")
        later += timedelta(minutes=2)
        self.put(p.RAW_OBSERVER,"LIVE_RAW","1950",later,"TOTAL_MARGIN_BALANCE")
        rows = self.update(later)
        self.assertEqual(rows[1][1:5],[1947.35,1950.0,1950.0,2.65])

    def test_previous_day_is_preserved(self):
        yesterday = self.at-timedelta(days=1)
        self.put(p.LIVE_OBSERVER,"LIVE_VERIFIED","151.67",yesterday)
        self.update(yesterday)
        self.put(p.RAW_OBSERVER,"LIVE_RAW","1950",self.at,"TOTAL_MARGIN_BALANCE")
        rows=self.update(self.at)
        self.assertEqual(rows[1][3],1950)
        self.assertEqual(rows[2][3],151.67)
        self.assertIn("Eski yöntem",rows[2][-1])

    def test_stale_raw_does_not_fall_back_to_adjusted(self):
        self.put(p.RAW_OBSERVER,"LIVE_RAW","1950",self.at-timedelta(hours=2),"TOTAL_MARGIN_BALANCE")
        self.put(p.LIVE_OBSERVER,"LIVE_VERIFIED","200",self.at)
        self.assertIsNone(self.update(self.at))

    def test_raw_snapshot_written_even_if_cashflow_reconciliation_fails(self):
        ex=FakeExecutor([self.at.timestamp()])
        ctrl=LiveProfitLock(ex)
        ex.broker.balance=Decimal("1947.51")
        state = initial_state(Decimal("1900"),Decimal("1"),self.at)
        state.update(target="1963.75",cashflow_total="1747.498",
                     cashflow_from_ms=int((self.at.timestamp()-700)*1000),
                     cashflow_checked_ms=int((self.at.timestamp()-650)*1000))
        ex.state["profit_lock_live"]=state
        with patch.object(ctrl,"_sample_adjusted",side_effect=RuntimeError("test")):
            equity,_,_,_=ctrl._sample()
        self.assertEqual(equity,Decimal("1947.51"))
        raw=json.loads((self.root/p.RAW_OBSERVER).read_text())
        self.assertEqual(raw["last_equity"],"1947.51")
        self.assertEqual(raw["definition"],"TOTAL_MARGIN_BALANCE")
        self.assertEqual(ex.broker.writes,[])

if __name__=="__main__":
    unittest.main()

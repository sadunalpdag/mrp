"""Raw fixed-target tests, using a fake exchange and no live orders."""
import json
import os
import unittest
from decimal import Decimal
from unittest.mock import patch

from test_profit_lock_live import FakeExecutor
from profit_lock_live import LiveProfitLock
from fixed_profit_target import initial_state
from datetime import datetime, timezone
from tempfile import TemporaryDirectory


class RawEquityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict(os.environ, {"DATA_DIR": self.temp.name,
                                     "CRASH_FIXED_PROFIT_LOCK_ENABLED": "1",
                                     "CRASH_FIXED_PROFIT_RAW_EQUITY": "1",
                                     "CRASH_PROFIT_CYCLE_ENABLED": "0"})
        env.start()
        self.addCleanup(env.stop)
        self.clock = [datetime(2026, 12, 8, 6, tzinfo=timezone.utc).timestamp()]
        self.ex = FakeExecutor(self.clock)
        self.ctrl = LiveProfitLock(self.ex)
        self.logs = []
        self.ex.log = self.logs.append
        now = datetime.fromtimestamp(self.clock[0], timezone.utc)
        self.ex.state["profit_lock_live"] = initial_state(Decimal("1900"), Decimal("1"), now)
        self.ex.state["profit_lock_live"].update(
            target="1906", cashflow_total="1747.498",
            cashflow_from_ms=int((self.clock[0]-60)*1000),
            cashflow_checked_ms=int(self.clock[0]*1000), cashflow_seen=[],
            completed_cycles=23, cycle_mode=True)

    def test_existing_transfer_does_not_prevent_raw_target(self):
        self.ex.broker.balance = Decimal("1918.69")
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "CLOSING")
        self.assertEqual(self.ctrl.state["target"], "1906")
        self.assertEqual(self.ctrl.state["completed_cycles"], 23)
        self.assertEqual(self.ctrl.state["cashflow_total"], "1747.498")
        self.assertEqual(self.ex.broker.writes, [])
        self.assertTrue(any("basis=TOTAL_MARGIN_BALANCE" in s for s in self.logs))
        self.assertTrue(any("raw_equity=1918.69" in s and "hit=1" in s for s in self.logs))

    def test_below_raw_target_waits_even_with_negative_transfers(self):
        self.ex.broker.balance = Decimal("1905")
        self.ctrl.state["cashflow_total"] = "-1000"
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "WAIT_TARGET")
        self.assertEqual(self.ex.broker.writes, [])

    def test_income_failure_does_not_block_raw_target(self):
        self.ex.broker.balance = Decimal("1918.69")
        self.ctrl.state["cashflow_checked_ms"] = int((self.clock[0]-700)*1000)
        self.ctrl.state["cashflow_from_ms"] = int((self.clock[0]-800)*1000)
        old = self.ex.broker.request
        def fail_income(method, path, params=None, budget_priority=None):
            if path == "/fapi/v1/income":
                raise RuntimeError("unavailable")
            return old(method, path, params, budget_priority)
        self.ex.broker.request = fail_income
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "CLOSING")
        self.assertTrue(any("PROFIT REPORT CASHFLOW DEFERRED" in s for s in self.logs))

    def test_daily_report_keeps_legacy_definition(self):
        self.ex.broker.balance = Decimal("1918.69")
        self.ctrl._sample()
        with open(os.path.join(self.temp.name,"crash_live_equity_observation.json")) as f:
            report = json.load(f)
        self.assertEqual(report["last_equity"], "171.192")
        self.assertEqual(report["definition"], "TOTAL_MARGIN_BALANCE_MINUS_VERIFIED_USDT_TRANSFERS")

    def test_next_cycle_one_percent_and_existing_history(self):
        os.environ["CRASH_PROFIT_CYCLE_ENABLED"] = "1"
        self.ex.state["profit_cycle_settings"] = {"pct": "5"}
        self.ex.broker.balance = Decimal("1918.69")
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "CLOSING")
        self.assertEqual(self.ctrl.cycle_settings()["pct"], "1")
        self.ctrl.state["phase"] = "DONE_DAY"  # fake confirmed flat
        self.ex.alert = lambda msg, **kwargs: self.ex.messages.append(msg)
        instant = datetime.fromtimestamp(self.clock[0], timezone.utc)
        self.assertTrue(self.ctrl._cycle_arm(Decimal("1918.69"), instant))
        self.assertEqual(self.ctrl.state["target"], "1925.06")
        self.assertEqual(self.ctrl.state["completed_cycles"], 24)

    def test_raw_trigger_limit_close_then_next_target(self):
        import sys
        from types import SimpleNamespace
        from decimal import ROUND_UP, ROUND_DOWN
        def rounded(value, step, up=False):
            return (Decimal(str(value))/Decimal(str(step))).to_integral_value(
                rounding=ROUND_UP if up else ROUND_DOWN)*Decimal(str(step))
        os.environ["CRASH_PROFIT_CYCLE_ENABLED"] = "1"
        os.environ["CRASH_PROFIT_ONE_SHOT_V2"] = "1"
        self.ex.broker.balance = Decimal("1918.69")
        self.ex.broker.positions_data = [{"symbol": "ETHUSDT", "positionSide": "BOTH",
                                          "positionAmt": "1.123", "markPrice": "100.01"}]
        self.ex.alert = lambda msg, **kwargs: self.ex.messages.append(msg)
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "CLOSING")
        self.assertEqual(self.ex.broker.writes, [])
        self.clock[0] += 130
        with patch.dict(sys.modules, {"crash_night": SimpleNamespace(rounded=rounded)}):
            self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "WATCH_EXITS")
        self.assertEqual(len(self.ex.broker.writes), 1)
        order = self.ex.broker.writes[0][2]
        self.assertEqual(order["type"], "LIMIT")
        self.assertEqual(order["reduceOnly"], "true")
        self.assertEqual(order["side"], "SELL")
        self.clock[0] += 130
        self.ctrl.step()
        self.assertEqual(len(self.ex.broker.writes), 1)
        self.assertEqual(self.ctrl.state["target"], "1906")
        self.ex.broker.positions_data = []
        self.ex.broker.regular = []
        self.clock[0] += 130
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "WAIT_TARGET")
        self.assertEqual(self.ctrl.state["target"], "1925.06")
        self.assertEqual(self.ctrl.state["completed_cycles"], 24)

    def test_legacy_mode_unchanged(self):
        os.environ["CRASH_FIXED_PROFIT_RAW_EQUITY"] = "0"
        self.ex.broker.balance = Decimal("1918.69")
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "WAIT_TARGET")
        self.assertEqual(self.ex.broker.writes, [])

if __name__ == "__main__":
    unittest.main()

"""Offline regression: recurring live target never doubles or bypasses verified exits."""
import os
import tempfile
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch

from profit_lock_live import LiveProfitLock
from test_profit_lock_live import FakeExecutor


class RecurringProfitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {
            "DATA_DIR": tmp.name,
            "CRASH_FIXED_PROFIT_LOCK_ENABLED": "1",
            "CRASH_PROFIT_ONE_SHOT_V2": "1",
            "CRASH_PROFIT_CYCLE_ENABLED": "1",
            "CRASH_PROFIT_CYCLE_START": "1185",
            "CRASH_PROFIT_CYCLE_PCT": "1",
            "CRASH_FIXED_TARGET_ONCE": "2026-11-30:1170",
        })
        env.start()
        self.addCleanup(env.stop)
        self.clock = [datetime(2026, 11, 30, 12, tzinfo=timezone.utc).timestamp()]
        self.ex = FakeExecutor(self.clock)
        self.ex.log = lambda msg: None
        self.ex.alert = lambda msg, blocks_entries=True: self.ex.messages.append(msg)
        self.ctrl = LiveProfitLock(self.ex)

    def advance(self):
        self.clock[0] += 130

    def position(self, symbol="ETHUSDT"):
        return {"symbol": symbol, "positionSide": "BOTH",
                "positionAmt": "1", "markPrice": "100"}

    def complete_cycle(self, target, symbol="ETHUSDT"):
        broker = self.ex.broker
        broker.positions_data = [self.position(symbol)]
        broker.balance = Decimal(str(target))
        self.advance()
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "CLOSING")
        self.advance()
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "WATCH_EXITS")
        self.advance()
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "WATCH_EXITS")
        broker.positions_data = []
        broker.regular = []
        self.advance()
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "WAIT_TARGET")

    def test_multiple_cycles_same_day_and_restart_idempotent(self):
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["target"], "1185.00")
        self.assertEqual(self.ctrl.state["completed_cycles"], 0)
        self.complete_cycle("1185")
        self.assertEqual(self.ctrl.state["target"], "1196.85")
        self.assertEqual(self.ctrl.state["completed_cycles"], 1)
        self.ctrl = LiveProfitLock(self.ex)
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["target"], "1196.85")
        self.assertEqual(self.ctrl.state["completed_cycles"], 1)
        self.complete_cycle("1196.85", symbol="SOLUSDT")
        self.assertEqual(self.ctrl.state["target"], "1208.82")
        self.assertEqual(self.ctrl.state["completed_cycles"], 2)

    def test_percent_changes_only_next_target(self):
        self.ctrl.step()
        self.assertEqual(self.ctrl.cycle_control("pct", "1.5")[:1], "✅")
        self.assertEqual(self.ctrl.state["target"], "1185.00")
        self.complete_cycle("1185")
        self.assertEqual(self.ctrl.state["target"], "1202.78")
        self.assertEqual(self.ctrl.cycle_status()["pct"], "1.5")

    def test_live_goal_edit_rejects_closing_phase(self):
        self.ctrl.step()
        self.ex.broker.balance = Decimal("1185")
        self.ex.broker.positions_data = [self.position()]
        self.advance()
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "CLOSING")
        with self.assertRaisesRegex(ValueError, "Kapanis devam"):
            self.ctrl.cycle_control("target", "1300")
        self.assertEqual(self.ctrl.state["target"], "1185.00")

    def test_restart_after_trigger_preserves_single_completed_cycle(self):
        self.ctrl.step()
        self.ex.broker.balance = Decimal("1185")
        self.ex.broker.positions_data = [self.position()]
        self.advance()
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "CLOSING")
        # Broker may already be flat after a restart. The durable trigger must
        # not be discarded or counted more than once.
        self.ex.broker.positions_data = []
        self.ctrl = LiveProfitLock(self.ex)
        self.advance()
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["phase"], "WATCH_EXITS")
        self.advance()
        self.ctrl.step()
        self.assertEqual(self.ctrl.state["target"], "1196.85")
        self.assertEqual(self.ctrl.state["completed_cycles"], 1)

    def test_target_can_be_adjusted_during_wait_only(self):
        self.ctrl.step()
        self.assertIn("1200", self.ctrl.cycle_control("target", "1200"))
        self.assertEqual(self.ctrl.state["target"], "1200")
        self.assertEqual(self.ctrl.cycle_status()["target"], "1200")


if __name__ == "__main__":
    unittest.main()

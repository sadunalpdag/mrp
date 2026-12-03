"""Offline tests: no order API, no live trading."""
import unittest
from unittest.mock import patch, Mock
from decimal import Decimal
import bull_pattern_entry_policy as policy
from closed_trades_report import STRATEGIES


class HourlyBullPolicyTests(unittest.TestCase):
    def setUp(self):
        self.now = 1800000000
        self.record = policy.hourly_candidate("a"*32, "BTCUSDT", "bull-flag",
                                              "1h", "forming", .20, self.now)

    def test_exact_bounds_and_invalid_inputs(self):
        for pos, expected in [(0.1999,None),(.20,Decimal(".5")),(.45,Decimal(".5")),
                              (.79,Decimal(".5")),(.7901,None),(.8,None),
                              (None,None),(float("nan"),None),(True,None)]:
            with self.subTest(pos=pos):
                self.assertEqual(policy.fraction(dict(self.record, initial_position=pos), self.now), expected)
        for changes in ({"tf":"15m"},{"pattern":"bull-pennant"},{"initial_status":"near"},
                        {"initial_status":"broken"},{"created_at":self.now-121},{"symbol":"INVALID"}):
            self.assertIsNone(policy.fraction(dict(self.record, **changes), self.now))

    def test_switch_independent_and_off(self):
        cb = Mock(return_value=True)
        with patch.object(policy,"BULL_REAL_TRADING_ENABLED",1), patch.object(policy,"BULL_1H_REAL_TRADING_ENABLED",0), patch.object(policy,"_SUBMITTER",cb):
            self.assertFalse(policy.offer(self.record,self.now))
            cb.assert_not_called()
            old = policy.new_candidate("b"*32,"BTCUSDT","bull-flag","15m","near",.8,self.now)
            self.assertTrue(policy.strategy_enabled(old))
            self.assertEqual(policy.fraction(old,self.now),Decimal("1"))

    def test_non_ascii_symbols_rejected_for_both_bull_timeframes(self):
        cb = Mock(return_value=True)
        with patch.object(policy, "BULL_REAL_TRADING_ENABLED", 1), patch.object(policy, "BULL_1H_REAL_TRADING_ENABLED", 1), patch.object(policy, "_SUBMITTER", cb):
            for symbol in ("币安人生USDT", "ＣＯＩＮUSDT", "TÜRKUSDT", "COIN🚀USDT"):
                hourly = dict(self.record, symbol=symbol)
                old = policy.new_candidate("b"*32, symbol, "bull-flag", "15m", "near", .85, self.now)
                self.assertIsNone(policy.fraction(hourly, self.now))
                self.assertIsNone(policy.fraction(old, self.now))
                self.assertFalse(policy.offer(hourly, self.now))
                self.assertFalse(policy.offer(old, self.now))
            cb.assert_not_called()

    def test_reporting_identity(self):
        self.assertEqual(STRATEGIES[policy.BULL_1H_STRATEGY], ("Bull Flag","1h"))

if __name__ == "__main__":
    unittest.main()

"""Offline diagnostics tests; never call an exchange or real executor."""
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import bull_pattern_entry_policy as policy


class FormationOfferLoggingTests(unittest.TestCase):
    def setUp(self):
        self.now = 1800000000.0
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(patch.object(policy, "BULL_REAL_TRADING_ENABLED", 1))
        self.enterContext(patch.object(policy, "BULL_1H_REAL_TRADING_ENABLED", 1))

    def near(self, pos=.8):
        return policy.new_candidate("a"*32, "MEGAUSDT", "bull-flag", "15m", "near", pos, self.now)

    def test_exact_threshold_and_no_double_submit(self):
        callback = Mock(return_value=True)
        with patch.object(policy, "_SUBMITTER", callback):
            self.assertTrue(policy.offer(self.near(), self.now))
        callback.assert_called_once_with(self.near())
        logs = self.output.getvalue()
        self.assertIn("position=0.8", logs)
        self.assertIn("result=FILTER_PASSED detail=fraction=1", logs)
        self.assertIn("result=QUEUED detail=QUEUE_ACCEPTED", logs)

    def test_filter_and_missing_callback(self):
        cb = Mock()
        hourly = policy.hourly_candidate("b"*32, "MERLUSDT", "bull-flag", "1h", "near", .56, self.now)
        with patch.object(policy, "_SUBMITTER", cb):
            self.assertFalse(policy.offer(hourly, self.now))
            self.assertFalse(policy.offer(self.near(.79), self.now))
        cb.assert_not_called()
        with patch.object(policy, "_SUBMITTER", None):
            self.assertFalse(policy.offer(self.near(), self.now))
        logs = self.output.getvalue()
        self.assertEqual(logs.count("detail=POLICY_FILTER"), 2)
        self.assertIn("detail=NO_SUBMITTER", logs)

    def test_multiple_candidates_are_offered_independently(self):
        cb = Mock(side_effect=[False, True])
        hourly = policy.hourly_candidate("b"*32, "MERLUSDT", "bull-flag", "1h", "forming", .56, self.now)
        with patch.object(policy, "_SUBMITTER", cb):
            self.assertFalse(policy.offer(self.near(), self.now))
            self.assertTrue(policy.offer(hourly, self.now))
        self.assertEqual(cb.call_count, 2)
        logs = self.output.getvalue()
        self.assertIn("detail=SUBMITTER_REJECTED", logs)
        self.assertIn("detail=QUEUE_ACCEPTED", logs)

    def test_disabled_never_submits(self):
        cb = Mock()
        with patch.object(policy, "_SUBMITTER", cb), patch.object(policy, "BULL_REAL_TRADING_ENABLED", 0):
            self.assertFalse(policy.offer(self.near(), self.now))
        cb.assert_not_called()
        self.assertIn("detail=STRATEGY_DISABLED", self.output.getvalue())

    def test_callback_error_propagates_as_before(self):
        cb = Mock(side_effect=RuntimeError("test"))
        with patch.object(policy, "_SUBMITTER", cb):
            with self.assertRaises(RuntimeError):
                policy.offer(self.near(), self.now)
        cb.assert_called_once()
        self.assertIn("result=SUBMIT_ERROR detail=RuntimeError", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()

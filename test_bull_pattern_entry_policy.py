"""Offline Bull candidate tests. FakeBroker only; no signed API or live orders."""
import tempfile
import unittest
from unittest.mock import Mock, patch
from decimal import Decimal
import bull_pattern_entry_policy as policy
from crash_night import NightExecutor, BinanceBroker, market_plan
from test_crash_services import FakeBroker


class MarketFakeBroker(FakeBroker):
    def info(self, symbol):
        data = super().info(symbol)
        data['filters'].append(dict(filterType='MARKET_LOT_SIZE', stepSize='0.2', minQty='0.2', maxQty='100000'))
        return data

    def buy(self, symbol, p, client_id):
        answer = super().buy(symbol, p, client_id)
        answer.update(avgPrice='10.02', symbol=symbol, clientOrderId=client_id,
                      side='BUY', type=p.get('entry_kind', 'LIMIT'))
        return answer


class BullExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.now = 1800000000.0
        self.broker = MarketFakeBroker()
        self.broker.request = Mock(return_value={"symbol": "AUSDT", "askPrice": "10"})
        self.executor = NightExecutor(self.temp.name, self.broker, Mock(return_value={"ok": True}), Mock(), clock=lambda: self.now, enabled=True)
        self.addCleanup(self.executor.guard.close)

    def cand(self, status="near", position=.8, kind="bull-flag", tf="15m", age=0, ident="a"*32):
        return policy.new_candidate(ident, "AUSDT", kind, tf, status, position, self.now-age)

    def test_switch_off_never_submits(self):
        with patch.object(policy, "BULL_REAL_TRADING_ENABLED", 0):
            cb = Mock()
            policy.set_submitter(cb)
            self.assertFalse(policy.offer(self.cand(), self.now))
            cb.assert_not_called()
            self.executor.enter(self.cand(), self.now)
            self.assertEqual(self.broker.buys, [])

    def test_first_signal_filter(self):
        for status, pos, kind, tf, age, expect in [
            ("near", .8, "bull-flag", "15m", 0, Decimal("1")),
            ("near", .799, "bull-flag", "15m", 0, None),
            ("near", None, "bull-flag", "15m", 0, None),
            ("forming", 0., "bull-flag", "15m", 0, Decimal(".5")),
            ("broken", .9, "bull-flag", "15m", 0, None),
            ("near", .9, "bull-pennant", "15m", 0, None),
            ("near", .9, "bull-flag", "1h", 0, None),
            ("near", .9, "bull-flag", "15m", 121, None),
        ]:
            with self.subTest(status=status, pos=pos, tf=tf, age=age):
                self.assertEqual(policy.fraction(self.cand(status, pos, kind, tf, age), self.now), expect)

    def _run_fake(self, status, amount):
        r = self.cand(status)
        with patch.object(policy, "BULL_REAL_TRADING_ENABLED", 1):
            self.assertTrue(self.executor.submit_bull(r))
            candidate, observed = self.executor.queue.get_nowait()
            self.executor.enter(candidate, observed)
            self.executor.enter(candidate, observed)
        self.assertEqual(len(self.broker.buys), 1)
        self.assertEqual(len(self.broker.tps), 1)
        order = self.executor.state["orders"][r["signal_id"]]
        self.assertEqual(order["phase"], "PROTECTED")
        self.assertEqual(Decimal(order["risk_target_usdt"]), Decimal(amount))
        self.assertEqual(order["entry_kind"], "MARKET")
        self.assertEqual(Decimal(order["tp"]), Decimal("10.121"))
        self.assertEqual(self.broker.buys[0][1]["entry_kind"], "MARKET")
        self.assertEqual(order["initial_status"], status)

    def test_near_full_size(self):
        self._run_fake("near", 500)

    def test_forming_half_size_one_percent_tp(self):
        self._run_fake("forming", 250)

    def test_market_payload_does_not_send_price_or_time_in_force(self):
        broker = BinanceBroker("fake", "fake")
        broker.request = Mock()
        broker.buy("AUSDT", dict(entry_kind="MARKET", quantity="5", price="10",
                                  position_side="LONG"), "id")
        kwargs = broker.request.call_args.args[2]
        self.assertEqual(kwargs["type"], "MARKET")
        self.assertNotIn("price", kwargs)
        self.assertNotIn("timeInForce", kwargs)
        self.assertEqual(kwargs["positionSide"], "LONG")
        broker.buy("AUSDT", dict(quantity="5", price="10"), "id2")
        kwargs = broker.request.call_args.args[2]
        self.assertEqual((kwargs["type"], kwargs["timeInForce"]), ("LIMIT", "GTC"))

    def test_market_lot_size_is_used(self):
        p = market_plan(dict(entry="10", tp="10.1"), self.broker.info("AUSDT"), "51")
        self.assertEqual(Decimal(p["quantity"]), Decimal("5.0"))

    def test_hourly_bull_and_morning_star_market(self):
        with patch.object(policy, "BULL_1H_REAL_TRADING_ENABLED", 1), patch.object(policy, "MORNING_STAR_REAL_TRADING_ENABLED", 1):
            for r in (policy.hourly_candidate("b"*32, "AUSDT", "bull-flag", "1h", "forming", .39, self.now),
                      policy.morning_candidate("c"*24, "BUSDT", "1h", "Morning Star", self.now, self.now-3600)):
                self.broker.request.return_value = {"symbol": r["symbol"], "askPrice": "10"}
                self.executor.enter(r, self.now)
                self.assertEqual(self.executor.state["orders"][r["signal_id"]]["entry_kind"], "MARKET")
        self.assertEqual(len(self.broker.buys), 2)
        self.assertEqual(len(self.broker.tps), 2)

    def test_missing_market_average_does_not_guess_a_tp(self):
        original_buy = self.broker.buy
        def no_average(*args):
            answer = original_buy(*args)
            answer.pop("avgPrice", None)
            return answer
        self.broker.buy = no_average
        r = self.cand()
        with patch.object(policy, "BULL_REAL_TRADING_ENABLED", 1):
            self.executor.enter(r, self.now)
            self.executor.enter(r, self.now)
        self.assertEqual(len(self.broker.buys), 1)
        self.assertEqual(self.broker.tps, [])
        order = self.executor.state["orders"][r["signal_id"]]
        self.assertEqual(order["phase"], "ENTRY_UNKNOWN")

    def test_failed_telegram_does_not_prevent_buy_or_tp(self):
        self.executor.deliver.return_value = {"ok": False, "error": "HTTP_429"}
        with patch.object(policy, "BULL_REAL_TRADING_ENABLED", 1):
            self.assertTrue(self.executor.submit_bull(self.cand()))
            self.executor.deliver.assert_not_called()
            candidate, observed = self.executor.queue.get_nowait()
            self.executor.enter(candidate, observed)
            self.assertEqual(len(self.broker.buys), 1)
            self.assertEqual(len(self.broker.tps), 1)
            self.executor.deliver_pending()
            self.assertTrue(self.executor.state["outbox"])
            self.assertFalse(any(x.get("blocks_entries", True) for x in self.executor.state["outbox"]))

    def test_real_safety_alert_still_blocks(self):
        self.executor.alert("Safety TP unverified")
        self.executor.deliver.return_value = {"ok": False}
        with patch.object(policy, "BULL_REAL_TRADING_ENABLED", 1):
            self.assertTrue(self.executor.submit_bull(self.cand()))
            candidate, observed = self.executor.queue.get_nowait()
            self.executor.enter(candidate, observed)
        self.assertEqual(self.broker.buys, [])

    def test_profit_lock_blocks(self):
        self.executor.profit_lock.entries_blocked = Mock(return_value=True)
        with patch.object(policy, "BULL_REAL_TRADING_ENABLED", 1):
            self.executor.enter(dict(self.cand(), bull_notification_delivered=True), self.now)
        self.assertEqual(self.broker.buys, [])


if __name__ == "__main__":
    unittest.main()

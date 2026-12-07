import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from crash_rest_budget import IpBudget, RateDeferred
from formation_paper_ohlcv import PaperCandles, STEP, _valid


def row(t, tag=None):
    value = [t, "10", "11", "9", "10.5", "1", t+STEP-1, 0, 0, 0, 0, 0]
    return value if tag is None else value+[tag]


class Response(io.BytesIO):
    status = 200
    headers = {"X-MBX-USED-WEIGHT-1M": "25"}


class PaperTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.budget = Mock()
        self.get = Mock()
        self.reader = PaperCandles(budget=self.budget, clock=lambda: 1000*STEP/1000,
                                   get=self.get, root=self.root)

    def test_native_cache_only(self):
        (self.root/"crash_bounce_ws_candles.json").write_text(json.dumps({
            "BTCUSDT": [row(0), row(STEP, "BINANCE_REST")]}))
        self.assertTrue(self.reader._fill(("BTCUSDT",0,2*STEP)))
        bars, ok = self.reader.window("BTCUSDT",0,2*STEP)
        self.assertTrue(ok)
        self.assertEqual(len(bars),2)
        self.get.assert_not_called()

    def test_only_missing_gap_and_correct_weight(self):
        (self.root/"crash_bounce_ws_candles.json").write_text(json.dumps({
            "BTCUSDT": [row(0), row(STEP,"BYBIT_LINEAR"), row(2*STEP)]}))
        self.get.return_value = Response(json.dumps([row(STEP)]).encode())
        self.assertTrue(self.reader._fill(("BTCUSDT",0,3*STEP)))
        args = parse_qs(urlsplit(self.get.call_args.args[0]).query)
        self.assertEqual(args["startTime"],[str(STEP)])
        self.assertEqual(args["endTime"],[str(2*STEP-1)])
        self.assertEqual(args["limit"],["1"])
        self.budget.reserve.assert_called_once_with("paper",1,endpoint="GET:/fapi/v1/klines")
        self.budget.observe.assert_called_once()
        self.assertTrue(self.reader.window("BTCUSDT",0,3*STEP)[1])

    def test_24h_96_bars_weight_one(self):
        self.get.return_value = Response(json.dumps([row(t) for t in range(0,96*STEP,STEP)]).encode())
        self.assertTrue(self.reader._fill(("BTCUSDT",0,96*STEP)))
        self.budget.reserve.assert_called_once_with("paper",1,endpoint="GET:/fapi/v1/klines")
        self.assertEqual(len(self.reader.window("BTCUSDT",0,32*STEP)[0]),32)

    def test_budget_deferred_no_http(self):
        self.budget.reserve.side_effect = RateDeferred("paper", 30, "IP_WEIGHT_SOFT_CEILING")
        with self.assertRaises(RateDeferred):
            self.reader._fill(("BTCUSDT",0,STEP))
        self.get.assert_not_called()

    def test_partial_or_wrong_market_never_complete(self):
        self.get.return_value = Response(json.dumps([row(0), row(STEP,"COINBASE_SPOT")]).encode())
        self.assertFalse(self.reader._fill(("BTCUSDT",0,2*STEP)))
        self.assertEqual(len(self.reader.cache["BTCUSDT"]),1)
        incomplete = row(STEP)
        incomplete[6] -= 1
        self.assertEqual(_valid([incomplete],0,2*STEP),{})

    def test_caller_enqueues_without_http_or_wait(self):
        with patch("formation_paper_ohlcv.threading.Thread") as thread:
            self.assertEqual(self.reader.window("BTCUSDT",0,STEP),([],False))
            self.assertEqual(self.reader.window("BTCUSDT",0,STEP),([],False))
            self.assertEqual(len(self.reader.pending),1)
            thread.return_value.start.assert_called_once()
        self.get.assert_not_called()

    def test_developing_window_rejected(self):
        self.assertEqual(self.reader.window("BTCUSDT",1000*STEP,1001*STEP),([],False))
        self.assertFalse(self.reader.pending)

    def test_shared_budget_protects_real_capacity(self):
        b = IpBudget(clock=lambda: 10, sleep=lambda _: None)
        b.observe({"X-MBX-USED-WEIGHT-1M":"500"},200)
        with self.assertRaises(RateDeferred):
            b.reserve("paper",1)
        b.reserve("protect",1)

if __name__ == "__main__":
    unittest.main()

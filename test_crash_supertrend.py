import json
import tempfile
import unittest
from unittest.mock import Mock, patch

from crash_history import HistoryCollector
from crash_supertrend import snapshot, STEP_MS, COUNT


def candles(closes):
    return [[i*STEP_MS, c, c+0.5, c-0.5, c, 10, (i+1)*STEP_MS-1]
            for i, c in enumerate(closes)]


AS_OF = COUNT*STEP_MS/1000


class SupertrendTests(unittest.TestCase):
    def test_constant_market(self):
        result = snapshot(candles([100]*COUNT), AS_OF)
        self.assertEqual(result['status'], 'OK')
        self.assertEqual(result['direction'], 'DOWN')
        self.assertEqual(result['line'], 103)
        self.assertEqual(result['atr'], 1)
        self.assertIsNone(result['last_flip_open_ms'])
        json.dumps(result, allow_nan=False)

    def test_uptrend_and_flip_then_down(self):
        rising = [100+i*0.2 for i in range(COUNT)]
        up = snapshot(candles(rising), AS_OF)
        self.assertEqual(up['direction'], 'UP')
        self.assertLess(up['line'], up['close'])
        self.assertFalse(up['flipped_on_last_candle'])
        down = snapshot(candles(rising[:-1]+[150]), AS_OF)
        self.assertEqual(down['direction'], 'DOWN')
        self.assertTrue(down['flipped_on_last_candle'])
        self.assertEqual(down['bars_since_flip'], 0)
        self.assertGreater(down['line'], down['close'])

    def test_gaps_and_future_candles_not_used(self):
        full = candles([100]*COUNT)
        self.assertEqual(snapshot(full[:-1], AS_OF)['status'], 'INCOMPLETE_HISTORY')
        self.assertEqual(snapshot(full, AS_OF-900)['status'], 'INCOMPLETE_HISTORY')
        self.assertEqual(snapshot(full[:10]+full[9:], AS_OF)['status'], 'INCOMPLETE_HISTORY')

    def test_history_emits_even_if_observation_fails(self):
        for phase in ('signal', 'entry', 'warmup'):
            for fail in (False, True):
                with self.subTest(phase=phase, fail=fail), tempfile.TemporaryDirectory() as path:
                    fetch, emit = Mock(return_value=candles([100]*COUNT)), Mock()
                    worker = HistoryCollector(path, fetch, emit, lambda: False, Mock())
                    worker.submit({'symbol':'TESTUSDT', 'signal_id':'test'}, phase, AS_OF)
                    with patch('crash_supertrend.snapshot', wraps=snapshot,
                               side_effect=RuntimeError('test') if fail else None) as calc:
                        worker.step(now=AS_OF+1)
                    self.assertFalse(worker.jobs)
                    fetch.assert_called_once()
                    if phase == 'warmup':
                        emit.assert_not_called()
                        calc.assert_not_called()
                    else:
                        emit.assert_called_once()
                        event = emit.call_args.args[0]
                        self.assertEqual(event['type'], 'history_5d')
                        self.assertEqual(event['supertrend_15m']['status'],
                                         'CALCULATION_ERROR' if fail else 'OK')
                        self.assertEqual(len(event['closed_15m_ohlcv']), COUNT)

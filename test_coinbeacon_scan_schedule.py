import sqlite3
import unittest
from unittest.mock import patch
import coinbeacon_scan_schedule as cb

class CloseSchedule(unittest.TestCase):
    def test_full_day(self):
        frames=[f for at in range(0,86_400_000,900_000) for f in cb.due_frames(at)]
        self.assertEqual({f:frames.count(f) for f in cb.PERIOD_MS},{"15m":96,"1h":24,"4h":6,"1d":1})
        self.assertEqual(cb.due_frames(900_000+30_000),("15m",))
        self.assertEqual(cb.due_frames(900_000+120_000),())
    def test_persistent_no_replay(self):
        db=sqlite3.connect(":memory:")
        for f in cb.PERIOD_MS:
            self.assertTrue(cb.claim_frame(db,f,86_400_000,86_400_001))
            self.assertFalse(cb.claim_frame(db,f,86_400_000+10,86_400_011))
        self.assertFalse(cb.claim_frame(db,"15m",86_400_000,86_520_000))
        self.assertTrue(cb.claim_frame(db,"15m",87_300_000,87_300_001))
    def test_quota_shared(self):
        with patch.object(cb,"_usage",None),patch.object(cb,"_block_until",0),patch.object(cb,"_get",side_effect=[{"today":{"creditsLeft":160},"thisMinute":{"creditsLeft":60}},{"ok":1},{"ok":2}]) as get:
            cb.board("candlesticks",{},reserve=150,minute_min=10)
            cb.board("patterns",{})
            with self.assertRaises(cb.QuotaDeferred):cb.board("candlesticks",{},reserve=150)
            self.assertEqual(get.call_count,3)
    def test_quota_exhausted(self):
        with patch.object(cb,"_usage",None),patch.object(cb,"_block_until",0),patch.object(cb,"_get",return_value={"today":{"creditsLeft":0},"thisMinute":{"creditsLeft":60}}) as get:
            for _ in range(2):
                with self.assertRaises(cb.QuotaDeferred):cb.board("patterns",{})
            self.assertEqual(get.call_count,1)

if __name__=="__main__":unittest.main()

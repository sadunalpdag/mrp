import gzip
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from llm_auto_archive import DailyArchive, PARIS
from llm_auto_paper import indicators

class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.puts=[];self.reviews=[]
        def review(p):
            self.reviews.append(p)
            return {"summary":"Gemini günlük yorum"}
        def put(k,b):
            self.puts.append((k,json.loads(gzip.decompress(b))))
        self.archive=DailyArchive(Path(self.tmp.name),lambda x:None,review,put)
        self.start=datetime(2026,11,29,23,55,tzinfo=PARIS).timestamp()
        self.midnight=datetime(2026,11,30,0,5,tzinfo=PARIS).timestamp()
        self.events=[{"id":"open:1","kind":"OPEN","at":self.start,"trade":{"symbol":"A","reason":"AI long"}},
                     {"id":"close:1","kind":"CLOSE","at":self.start+1,"trade":{"symbol":"A","pnl":2,"exit_reason":"TP"}},
                     {"id":"decision:1","kind":"DECISION","at":self.start,"status":"OK","answer":{"assessment":"Yükseliş","actions":[]}}]
    def test_daily_after_midnight_only_duplicate_safe(self):
        self.archive.record(self.events);self.archive.record(self.events)
        self.assertFalse(self.archive.sync(self.start))
        self.assertFalse(self.archive.sync(self.midnight-60))
        self.assertTrue(self.archive.sync(self.midnight))
        self.assertFalse(self.archive.sync(self.midnight+600))
        key,body=self.puts[0]
        self.assertIn("2026/11/llm_auto_paper_2026-11-29.json.gz",key)
        self.assertEqual(len(body["events"]),3)
        self.assertEqual(body["summary"]["realized_pnl_usdt"],2)
        self.assertEqual(body["gemini_daily_review"]["summary"],"Gemini günlük yorum")
    def test_upload_retry_does_not_repeat_review(self):
        self.archive.record(self.events)
        put=self.archive.put
        def fail(k,b):raise RuntimeError("R2")
        self.archive.put=fail
        with self.assertRaises(RuntimeError):
            self.archive.sync(self.midnight)
        self.assertFalse(self.archive.sync(self.midnight+60))
        self.archive.put=put
        self.assertTrue(self.archive.sync(self.midnight+301))
        self.assertEqual(len(self.reviews),1)
    def test_late_events_revise_same_key(self):
        self.archive.record(self.events)
        self.archive.sync(self.midnight)
        self.archive.record([{"id":"late","kind":"DECISION","at":self.start,"status":"NO_DATA"}])
        self.assertTrue(self.archive.sync(self.midnight+301))
        self.assertEqual(self.puts[0][0],self.puts[1][0])
        self.assertEqual(len(self.puts[1][1]["events"]),4)
    def test_indicators_flat_series(self):
        bars=[[i*900000,100,101,99,100,10] for i in range(30)]
        x=indicators(bars)
        self.assertEqual(x["rsi14"],50)
        self.assertEqual(x["adx14"],0)
        self.assertEqual(x["atr14_pct"],2)
        self.assertEqual(x["volume_ratio"],1)

if __name__=="__main__":
    unittest.main()

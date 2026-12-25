import json
import tempfile
import unittest
from pathlib import Path
from formation_performance_v2 import actual_outcome
from formation_filters_v2 import VERSION
from external_formation_followup import STEP, evaluate, rows


class ExternalFollowupTests(unittest.TestCase):
    def test_real_external_never_counts_as_failure(self):
        for h in (1, 9, 25):
            o = dict(phase="CLOSED_EXTERNALLY", filled_qty="1", entry_filled_at=1000,
                     flat_confirmed_at=1000+h*3600)
            self.assertEqual(actual_outcome(o, 100_000_000)[:2], ("EXTERNAL","EXTERNAL"))

    def test_market_window_and_partial_bar(self):
        t=STEP*100+1234
        def reader(hit):
            return lambda sym,start,end: ([[i,100,102 if i==hit else 100,99,100,1]
                                            for i in range(start,end,STEP)], True)
        end=t+25*3600000
        self.assertEqual(evaluate("ABCUSDT",t,101,8,end,reader(STEP*100)), "AMBIGUOUS")
        self.assertEqual(evaluate("ABCUSDT",t,101,8,end,reader(STEP*135)), "NO_TP")
        self.assertEqual(evaluate("ABCUSDT",t,101,24,end,reader(STEP*135)), "TP")
        self.assertEqual(evaluate("ABCUSDT",t,101,8,end,lambda *a:([],False)), "NO_DATA")
        self.assertEqual(evaluate("ABCUSDT",t,101,24,t+8*3600000,reader(0)), "PENDING")

    def test_track_external_only_by_actual_fill_and_cache(self):
        with tempfile.TemporaryDirectory() as root:
            t=STEP*100
            order=dict(strategy=VERSION,phase="CLOSED_EXTERNALLY",filled_qty="1",entry_filled_at=t/1000,
                       flat_confirmed_at=t/1000+100,entry_avg_price="100",tp="101",
                       pattern="Hammer",tf="1h",symbol="ABCUSDT")
            path=Path(root)/"orders.json"
            path.write_text(json.dumps({"orders":{"a":order,"b":dict(order,phase="DONE")}}))
            def reader(sym,start,end):
                return ([[i,100,102 if i==t+35*STEP else 100,99,100,1] for i in range(start,end,STEP)],True)
            out=rows(root,path,t+25*3600000,reader)
            self.assertEqual(len(out),2)
            self.assertEqual(out[1][-2:],["NO_TP","TP"])
            self.assertEqual(rows(root,path,t+25*3600000,lambda *a: self.fail("cache not used")),out)


if __name__=="__main__":
    unittest.main()

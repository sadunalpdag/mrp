import unittest
from unittest.mock import patch
import performance as p

class ExtendedPaperTest(unittest.TestCase):
    def test_outcomes_and_mae(self):
        rows=[["TP",-2],["NO_TP",-8],["PENDING",None],["NO_DATA",None]]
        x=p.long_summary(rows,0)
        self.assertEqual((x["hit"],x["n"],x["rate"],x["missing"],x["pending"],x["mae_avg"],x["mae_worst"]),(1,2,50,1,1,-5,-8))
    def test_feed_aggregates_by_tf_and_hides_id(self):
        now=1798195500000
        row=["Pattern","private-id","ABCUSDT","bull-flag","15m","BUY",str(now),"100","101","YES","BUY","BUY","BUY","BUY","near","1",str(now+900000),"TP","-2,5","TP","-2,5","TP","-2,5","TP","-2,5"]
        with patch.object(p.time,"time",return_value=now/1000+3600),patch.object(p,"read_sheet",return_value=[row,row]):
            out=p.extended_paper()
        self.assertEqual(out["total"],1)
        self.assertEqual(len(out["summaries"]),2)
        self.assertEqual(out["summaries"][0]["horizons"]["72"]["mae_worst"],-2.5)
        self.assertNotIn("private-id",str(out))
        self.assertEqual(out["rows"][0][1],"ABCUSDT")

if __name__=="__main__":unittest.main()

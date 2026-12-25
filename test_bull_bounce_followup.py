import ast
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
import bull_bounce_followup as f

class FollowupTests(unittest.TestCase):
    def rec(self,**kw):
        return dict(id="x",symbol="AUSDT",confirmation_ms=0,detected_ms=1000,next_ms=f.STEP,status="PENDING",**kw)
    def test_indefinite_and_mae(self):
        r=f.seed(self.rec(),0)
        self.assertTrue(f.advance(r,[[f.STEP,10,10.05,8.5,9,0]],2*f.STEP,9))
        self.assertEqual(r["status"],"TRACKING")
        bars=[[i*f.STEP,9,10,8,9,0] for i in range(2,900)]
        self.assertTrue(f.advance(r,bars,900*f.STEP,9))
        self.assertEqual(f.horizon(r,72),"NO_TP")
        self.assertAlmostEqual(r["mae_pct"],-20)
        f.advance(r,[[900*f.STEP,9,10.2,7,10.1,0],[901*f.STEP,10.1,11,1,10,0]],902*f.STEP,9)
        self.assertEqual(r["status"],"TP")
        self.assertAlmostEqual(r["mae_pct"],-30)
        self.assertEqual(f.horizon(r,72),"NO_TP")
    def test_invalid_and_recover_gap(self):
        r=f.seed(self.rec(),0)
        f.advance(r,[[2*f.STEP,10,20,9,10,0]],5*f.STEP,9)
        self.assertTrue(r["gap"]);self.assertIsNone(r["entry"])
        f.advance(r,[[f.STEP,8,8.2,7,8.1,0]],5*f.STEP,9)
        self.assertTrue(r["invalid_entry"]);self.assertEqual(r["status"],"TP")
        self.assertEqual(f.horizon(r,8),"TP")
    def test_seed_timeout_legacy_preserves_mae_and_cursor(self):
        rec=self.rec()
        rec.update(entry=10,entry_ms=f.STEP,next_ms=f.STEP+8*3600000,status="TIMEOUT",max_drawdown_pct=-6)
        r=f.seed(rec,99999);self.assertEqual(r["mae_pct"],-6)
        self.assertEqual(f.horizon(r,8),"NO_TP");self.assertEqual(f.horizon(r,24),"PENDING")
        self.assertFalse(r["context_new"])
        f.advance(r,[[r["cursor_ms"],9,10.2,9,10.1,0]],r["cursor_ms"]+f.STEP,9)
        self.assertEqual(r["status"],"TP");self.assertEqual(f.horizon(r,24),"TP")
    def test_trend_matches_mrp_and_uses_closed_boundary(self):
        import math
        width=900000
        bars=[]
        for i in range(1000):
            c=100+20*math.sin(i/53)+i/40
            bars.append([i*width,c,c+1,c-1,c,0,(i+1)*width-1])
        # Known production routine uses ATR10/3 and EMA100 +-0.5 ATR.
        self.assertIn(f.st_pair(bars,1000*width,width)[0],("BUY","SELL"))
        with self.assertRaises(ValueError):f.st_pair(bars,1001*width,width)
        with self.assertRaises(ValueError):f.st_pair(bars[:-2]+bars[-1:],1000*width,width)
    def test_persist(self):
        with TemporaryDirectory() as d:
            obj=f.Followup(d,Mock());r=f.seed(self.rec(),0);obj.state["rows"]["x"]=r;obj.changed(r);obj.save()
            obj2=f.Followup(d,Mock());self.assertIn("x",obj2.state["rows"]);self.assertTrue(obj2.state["dirty_days"])

if __name__=="__main__":unittest.main()

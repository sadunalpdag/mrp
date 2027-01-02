import unittest, tempfile, sqlite3
from pathlib import Path
from unittest.mock import patch
import paper_horizon_v2 as p
import st_paper_v2 as st

class PaperHorizonTest(unittest.TestCase):
    def test_long_short_mae_and_tp_stop(self):
        bars=[[0,100,96],[p.STEP,101,97],[2*p.STEP,110,50]]
        self.assertEqual(p.evaluate(bars,"BUY",100,101),("TP",-4.0,2*p.STEP-1))
        self.assertEqual(p.evaluate([[0,104,100],[p.STEP,103,99],[2*p.STEP,150,90]],"SELL",100,99),("TP",-4.0,2*p.STEP-1))
        self.assertEqual(p.evaluate([[0,100,98]],"BUY",100,101),("NO_TP",-2.0,None))
        self.assertEqual(p.evaluate([[0,102,101]],"BUY",100,110)[1],0)
    def test_st_cache_and_72h(self):
        t=1_798_000_200_000//p.STEP*p.STEP
        now=t+72*p.HOUR
        with tempfile.TemporaryDirectory() as root:
            with st.db(root) as con:
                con.execute("INSERT INTO signals VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",("test","ABCUSDT","15m",t,"SELL",100,99,"BUY","BUY","SELL","SELL",None,None))
                # TP at 49 hours; later adverse extremes must not change the recorded MAE.
                data=[[i,110 if i<t+49*p.HOUR else 150 if i>t+49*p.HOUR else 105,99 if i>=t+49*p.HOUR else 100,100]
                      for i in range(t,t+72*p.HOUR,p.STEP)]
                st.remember_bars(con,{"ABCUSDT":data},t+72*p.HOUR)
            for _ in p.HOURS:
                out=p.rows(root,now,lambda *a:self.fail("ST cannot use Binance"))
            self.assertEqual(out[1][17:],["NO_TP",-10.0,"NO_TP",-10.0,"NO_TP",-10.0,"TP",-10.0,"NO_TP",-10.0])
    def test_incremental_binance_and_reuse_after_tp(self):
        t=1_798_000_200_000//p.STEP*p.STEP
        now=t+72*p.HOUR
        row=("Pattern","a","ABCUSDT","bull-flag","15m","BUY",t,100,101,"YES","BUY","BUY","BUY","BUY","near",1,None)
        calls=[]
        def reader(symbol,start,end):
            calls.append((start,end))
            return ([[i,100,101 if i>=t+30*p.HOUR else 100,95 if i<t+30*p.HOUR else 70 if i>t+30*p.HOUR else 98,100,1]
                     for i in range(start,end,p.STEP)],True)
        with tempfile.TemporaryDirectory() as root, patch.object(p,"source_rows",return_value=[row]):
            for _ in p.HOURS:out=p.rows(root,now,reader)
            self.assertEqual(out[1][17:],["NO_TP",-5,"NO_TP",-5,"TP",-5,"TP",-5,"TP",-5])
            self.assertEqual(len(calls),3)
    def test_backfill_36_preserves_legacy_final_results(self):
        t=1_798_000_200_000//p.STEP*p.STEP
        now=t+72*p.HOUR
        row=("Pattern","a","ABCUSDT","bull-flag","15m","BUY",t,100,101,"YES","BUY","BUY","BUY","BUY","near",1,None)
        calls=[]
        def reader(symbol,start,end):
            calls.append((start,end))
            return ([[i,100,101 if i>=t+40*p.HOUR else 100,95,100,1]
                     for i in range(start,end,p.STEP)],True)
        with tempfile.TemporaryDirectory() as root, patch.object(p,"source_rows",return_value=[row]):
            with patch.object(p,"HOURS",(8,24,48,72)):
                for _ in range(4):p.rows(root,now,reader)
            calls.clear()
            out=p.rows(root,now,reader)
            self.assertEqual(calls,[(t+24*p.HOUR,t+36*p.HOUR)])
            self.assertEqual(out[0][-2:],["TP 36h","MAE 36h %"])
            self.assertEqual(out[1][17:],["NO_TP",-5,"NO_TP",-5,"TP",-5,"TP",-5,"NO_TP",-5])
    def test_missing_never_counted_and_recovers(self):
        t=1_798_000_200_000//p.STEP*p.STEP
        row=("Candle","a","ABCUSDT","Hammer","1h","BUY",t,100,101,"YES","BUY","BUY","BUY","BUY","confirmed","",None)
        with tempfile.TemporaryDirectory() as root, patch.object(p,"source_rows",return_value=[row]):
            out=p.rows(root,t+9*p.HOUR,lambda *a:([],False))
            self.assertEqual(out[1][17:19],["NO_DATA",""])
            def read(sym,start,end):
                return ([[i,100,102,98,100,1] for i in range(start,end,p.STEP)],True)
            out=p.rows(root,t+10*p.HOUR,read)
            self.assertEqual(out[1][17:],["TP",-2,"TP",-2,"TP",-2,"TP",-2,"TP",-2])
    def test_known_partial_entry_tp_has_no_fabricated_mae(self):
        t=1_798_000_200_000//p.STEP*p.STEP+1000
        row=("Candle","a","ABCUSDT","Morning Star","1h","BUY",t,100,101,"YES","BUY","BUY","BUY","BUY","confirmed","",t+1000)
        with tempfile.TemporaryDirectory() as root, patch.object(p,"source_rows",return_value=[row]):
            out=p.rows(root,t+9*p.HOUR,lambda *a:self.fail("no full bars before TP"))
            self.assertEqual(out[1][17:],["TP","","TP","","TP","","TP","","TP",""])

if __name__=="__main__":unittest.main()

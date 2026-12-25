import unittest
from datetime import datetime,timezone,timedelta
from unittest.mock import Mock, patch
from decimal import Decimal
import formation_filters_v2 as p
import bull_pattern_entry_policy as policy
from formation_performance_v2 import actual_outcome
import stma_paper_v2 as stma
import tempfile
class Tests(unittest.TestCase):
 def setUp(self):
    self.t=datetime(2026,12,25,8,5,tzinfo=p.TR).timestamp()
    self.b=dict(st="BUY",ma="BUY",direction="Yukarı",close_ms=int(self.t//900)*900000)
 def test_long_bear_and_legacy(self):
    r=p.candidate("a"*32,"BTCUSDT","bull-flag","15m","near",.9,self.t,self.b)
    self.assertEqual(p.fraction(r,self.t+15,self.b),Decimal("1"))
    with patch("btc_virtual_direction.at",return_value=self.b):
        self.assertEqual(policy.fraction(r,self.t+15),Decimal("1"))
        self.assertTrue(policy.strategy_enabled(r))
    self.assertFalse(policy.strategy_enabled({"strategy":policy.BYBIT25}))
    self.assertFalse(policy.strategy_enabled({"strategy":policy.STRATEGY}))
    bear=p.candidate("a"*32,"BTCUSDT","bear-flag","15m","near",.9,self.t,self.b)
    self.assertTrue(p.match("bear-flag","15m","near",self.t,self.b))
    self.assertIsNone(p.fraction(bear,self.t,self.b))
    self.assertFalse(policy.strategy_enabled(bear))
 def test_near_060_inclusive_both_bull_patterns(self):
    for kind,hour in (("bull-flag",8),("bull-pennant",16)):
        t=datetime(2026,12,25,hour,5,tzinfo=p.TR).timestamp()
        b={**self.b,"close_ms":int(t//900)*900000}
        for pos in (.6,.63,.69,.7,.77,.8,1):
            r=p.candidate("c"*32,"WAXPUSDT",kind,"15m","near",pos,t,b)
            with patch("btc_virtual_direction.at",return_value=b):
                self.assertEqual(policy.fraction(r,t+1),Decimal("1"))
                self.assertIsNone(policy.fraction(r,t+121))
        for pos in (.5999,None,1.01):
            r=p.candidate("c"*32,"WAXPUSDT",kind,"15m","near",pos,t,b)
            self.assertIsNone(p.fraction(r,t,b))
        r=p.candidate("c"*32,"WAXPUSDT",kind,"15m","forming",.79,t,b)
        self.assertEqual(p.fraction(r,t,b),Decimal(".5"))
        self.assertIsNone(p.fraction({**r,"initial_position":.8},t,b))
    # BUY/BUY at 08:00 now allows both patterns; unrelated 12:00 stays blocked.
    r=p.candidate("c"*32,"WAXPUSDT","bull-pennant","15m","near",.6,self.t,self.b)
    self.assertEqual(p.fraction(r,self.t,self.b),Decimal("1"))
    t=datetime(2026,12,25,12,5,tzinfo=p.TR).timestamp()
    b={**self.b,"close_ms":int(t//900)*900000}
    r=p.candidate("c"*32,"WAXPUSDT","bull-pennant","15m","near",.6,t,b)
    self.assertIsNone(p.fraction(r,t,b))
 def test_near_060_offer_does_not_bypass_other_gates(self):
    callback=Mock(return_value=True)
    r=p.candidate("c"*32,"WAXPUSDT","bull-flag","15m","near",.6,self.t,self.b)
    with patch("btc_virtual_direction.at",return_value=self.b), patch.object(policy,"_SUBMITTER",callback):
        self.assertTrue(policy.offer(r,self.t+1))
        self.assertFalse(policy.offer({**r,"initial_position":.59},self.t+1))
        self.assertFalse(policy.offer(r,self.t+121))
        self.assertFalse(policy.offer({**r,"pattern":"bear-flag"},self.t+1))
    callback.assert_called_once_with(r)
 def test_mixed_filter_and_hammer(self):
    t=datetime(2026,12,25,4,5,tzinfo=p.TR).timestamp()
    b=dict(st="SELL",ma="SELL",direction="Aşağı",close_ms=int(t//900)*900000)
    r=p.candidate("a"*32,"ETHUSDT","bull-flag","1h","forming",.5,t,b)
    self.assertEqual(p.fraction(r,t,b),Decimal(".5"))
    self.assertIsNone(p.fraction(r,t,{**b,"close_ms":b["close_ms"]+900000}))
    h=p.candidate("b"*24,"BTCUSDT","Hammer","4h","confirmed",None,self.t,self.b,anchor=self.t-60)
    self.assertEqual(p.fraction(h,self.t,self.b),Decimal(1))
    self.assertIsNone(p.fraction({**h,"anchor_at":self.t-20000},self.t,self.b))
 def test_bull_85_scope(self):
    self.assertEqual(p.TARGETS,{"Bull":85,"Bear":95,"Hammer":96})
    self.assertEqual(len(p.BULL),22)
    t=datetime(2026,12,25,16,5,tzinfo=p.TR).timestamp()
    b={**self.b,"close_ms":int(t//900)*900000}
    # Weak former BUY/BUY flag window excluded after recalibration; pennant remains.
    self.assertFalse(p.match("bull-flag","15m","near",t,b))
    self.assertTrue(p.match("bull-pennant","15m","near",t,b))
    t=datetime(2026,12,25,20,5,tzinfo=p.TR).timestamp()
    b={**self.b,"close_ms":int(t//900)*900000}
    r=p.candidate("a"*32,"BTCUSDT","bull-flag","15m","near",.6,t,b)
    self.assertEqual(p.fraction(r,t,b),Decimal("1"))
    self.assertIsNone(p.fraction(r,t+121,b))
 def test_outcomes(self):
    o=dict(phase="DONE",filled_qty="1",entry_filled_at=1000,tp_filled_at=1000+9*3600)
    self.assertEqual(actual_outcome(o,0)[:2],("NO_TP","TP"))
    self.assertEqual(actual_outcome(dict(o,phase="CLOSED_EXTERNALLY",flat_confirmed_at=1010),0)[:2],("EXTERNAL","EXTERNAL"))
    self.assertIsNone(actual_outcome(dict(o,filled_qty=None),0))
 def test_stma_short_virtual(self):
    with tempfile.TemporaryDirectory() as root:
        coins=[dict(rank=i,symbol=("BTCUSDT" if i==1 else "ETHUSDT" if i==2 else f"C{i}USDT"),ma="SELL",side="BUY") for i in range(1,26)]
        end=900000
        data=dict(tf="15m",end=end,source="Bybit",coins=coins,ma_rows=[dict(symbol="C20USDT",time=end,from_side="BUY",to="SELL",price=100),dict(symbol="C21USDT",time=end,from_side="BUY",to="SELL",price=100)])
        stma.captures(root,data,end);stma.captures(root,data,end)
        self.assertEqual(len(stma.rows(root)),2)
        con=stma.db(root)
        with con:
            stma.settle(con,{"C20USDT":[[t,101,98,100] for t in range(end,end+96*900000,900000)]},end+96*900000)
        con.close()
        self.assertEqual(stma.rows(root)[1][-2:],["TP","TP"])
if __name__=="__main__":unittest.main()

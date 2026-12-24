import unittest
from datetime import datetime,timezone,timedelta
from unittest.mock import patch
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
 def test_mixed_filter_and_hammer(self):
    t=datetime(2026,12,25,4,5,tzinfo=p.TR).timestamp()
    b=dict(st="SELL",ma="SELL",direction="Aşağı",close_ms=int(t//900)*900000)
    r=p.candidate("a"*32,"ETHUSDT","bull-flag","1h","forming",.5,t,b)
    self.assertEqual(p.fraction(r,t,b),Decimal(".5"))
    self.assertIsNone(p.fraction(r,t,{**b,"close_ms":b["close_ms"]+900000}))
    h=p.candidate("b"*24,"BTCUSDT","Hammer","4h","confirmed",None,self.t,self.b,anchor=self.t-60)
    self.assertEqual(p.fraction(h,self.t,self.b),Decimal(1))
    self.assertIsNone(p.fraction({**h,"anchor_at":self.t-20000},self.t,self.b))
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

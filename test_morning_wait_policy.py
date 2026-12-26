"""Offline regression: only confirmed Morning Star 1h may enter on double-BUY or SELL/BUY Bekle."""
import unittest
from unittest.mock import patch, Mock
from decimal import Decimal
import bull_pattern_entry_policy as p

class MorningWaitTests(unittest.TestCase):
    def setUp(self):
        self.now=1800000000
        self.record=p.morning_candidate("a"*24,"BTCUSDT","1h","Morning Star",self.now,self.now-3600)
        self.record["btc_signal_bar"]=self.now*1000
        self.decision={"st":"BUY","ma":"BUY","direction":"Bekle","close_ms":self.now*1000}
    def test_wait_allowed_offer_and_executor_fraction(self):
        with patch.object(p.virtual,"at",return_value=self.decision),patch.object(p,"_SUBMITTER",Mock(return_value=True)),patch.object(p,"MORNING_STAR_REAL_TRADING_ENABLED",1):
            self.assertEqual(p.fraction(self.record,self.now),Decimal("1"))
            self.assertTrue(p.offer(self.record,self.now))
    def test_sell_buy_wait_exclusively_morning_1h(self):
        self.decision.update(st="SELL",ma="BUY",direction="Bekle")
        with patch.object(p.virtual,"at",return_value=self.decision),patch.object(p,"_SUBMITTER",Mock(return_value=True)),patch.object(p,"MORNING_STAR_REAL_TRADING_ENABLED",1):
            self.assertEqual(p.fraction(self.record,self.now),Decimal("1"))
            self.assertTrue(p.offer(self.record,self.now))
            self.assertIsNone(p.fraction(dict(self.record,tf="15m"),self.now))
            self.assertIsNone(p.fraction(dict(self.record,initial_status="forming"),self.now))
            self.assertIsNone(p.fraction(self.record,self.now+121))
            self.assertIsNone(p.fraction(dict(self.record,btc_signal_bar=0),self.now))
            other=p.new_candidate("b"*32,"BTCUSDT","bull-flag","15m","near",.9,self.now)
            self.assertEqual(p._btc_block(other),"BTC_ST15_DOUBLE_BUY_REQUIRED")
            for st,ma,direction in [("SELL","BUY","Yukarı"),("SELL","BUY","Aşağı"),("SELL","SELL","Bekle"),("BUY","SELL","Bekle")]:
                self.decision.update(st=st,ma=ma,direction=direction)
                self.assertIsNone(p.fraction(self.record,self.now))
    def test_scope_and_other_safety(self):
        with patch.object(p.virtual,"at",return_value=self.decision):
            self.assertIsNone(p.fraction(dict(self.record,tf="15m"),self.now))
            self.assertEqual(p._btc_block(p.new_candidate("b"*32,"BTCUSDT","bull-flag","15m","near",.9,self.now)),"BTC_ST15_BEKLE")
            self.assertIsNone(p.fraction(self.record,self.now+121))
            self.assertIsNone(p.fraction(dict(self.record,btc_signal_bar=0),self.now))
            self.decision["ma"]="SELL"
            self.assertIsNone(p.fraction(self.record,self.now))
            self.decision.update(ma="BUY",direction="Aşağı")
            self.assertIsNone(p.fraction(self.record,self.now))
            self.decision["direction"]="Yukarı"
            self.assertEqual(p.fraction(self.record,self.now),Decimal("1"))

if __name__=="__main__":unittest.main()

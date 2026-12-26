import unittest
from unittest.mock import patch, Mock
from decimal import Decimal
from datetime import datetime,timezone
import bull_pattern_entry_policy as p

class Morning15Policy(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2026,12,26,13,15,20,tzinfo=timezone.utc).timestamp()
        self.r=p.morning_candidate("a"*24,"BTCUSDT","15m","Morning Star",self.now,self.now-900)
        self.r["btc_signal_bar"]=int(self.now//900)*900000
        self.d={"st":"BUY","ma":"BUY","direction":"Bekle","close_ms":self.r["btc_signal_bar"]}
    def test_allowed_and_blocked(self):
        with patch.object(p.virtual,"at",return_value=self.d),patch.object(p.time,"time",return_value=self.now),patch.object(p,"_SUBMITTER",Mock(return_value=True)):
            for st,ma,direction,allowed in [("BUY","BUY","Bekle",True),("SELL","SELL","Bekle",True),("SELL","BUY","Bekle",False),("BUY","SELL","Bekle",False),("BUY","BUY","Yukarı",False),("SELL","SELL","Aşağı",False)]:
                self.d.update(st=st,ma=ma,direction=direction)
                self.assertEqual(p.fraction(self.r,self.now),Decimal("1") if allowed else None)
                self.assertEqual(p.offer(self.r,self.now),allowed)
    def test_freshness_and_time(self):
        with patch.object(p.virtual,"at",return_value=self.d),patch.object(p.time,"time",return_value=self.now):
            for r in [dict(self.r,anchor_at=self.now-1201),dict(self.r,tf="1h"),dict(self.r,btc_signal_bar=0),dict(self.r,initial_status="forming")]:
                self.assertIsNone(p.fraction(r,self.now))
            self.assertIsNone(p.fraction(self.r,self.now+121))
            for hour in (12,17):
                t=datetime(2026,12,26,hour,0,tzinfo=timezone.utc).timestamp()
                z=p.morning_candidate("a"*24,"BTCUSDT","15m","Morning Star",t,t-900)
                z["btc_signal_bar"]=int(t//900)*900000
                self.assertIsNone(p.morning15_fraction(z,t))
    def test_existing_hourly_policy_unchanged(self):
        record=p.morning_candidate("b"*24,"BTCUSDT","1h","Morning Star",self.now,self.now-3600)
        record["btc_signal_bar"]=self.d["close_ms"]
        with patch.object(p.virtual,"at",return_value=self.d),patch.object(p.time,"time",return_value=self.now):
            self.d.update(st="SELL",ma="BUY")
            self.assertEqual(p.fraction(record,self.now),Decimal("1"))
            self.d.update(st="SELL",ma="SELL")
            self.assertIsNone(p.fraction(record,self.now))
if __name__=="__main__":unittest.main()

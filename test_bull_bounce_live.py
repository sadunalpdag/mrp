import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from decimal import Decimal
import json
import bull_bounce as b
import bull_pattern_entry_policy as p

class BounceLiveTests(unittest.TestCase):
    def setUp(self):
        self.open_ms=300000*100
        self.rec=dict(id=f"BTCUSDT-{self.open_ms-900000}",symbol="BTCUSDT",
            setup_ms=self.open_ms-900000,confirmation_ms=self.open_ms-300000,
            detected_ms=self.open_ms-295000,next_ms=self.open_ms,
            status="PENDING",pullback_low=9.,impulse_high=12.,gain_pct=15.,rvol=6.)
        self.now=(self.open_ms+10000)/1000
    def test_policy_no_btc_filter_full_amount(self):
        with patch.object(p.virtual,"at",side_effect=AssertionError("BTC not required")),patch.object(p,"_SUBMITTER",Mock(return_value=True)):
            c=p.bounce_candidate(self.rec,10.,self.open_ms+1000)
            self.assertEqual(p.fraction(c,self.now),Decimal("1"))
            self.assertTrue(p.offer(c,self.now))
            p._SUBMITTER.assert_called_once()
            for bad in [dict(c,opening=9.),dict(c,rvol=4.99),dict(c,gain_pct=21.),dict(c,observed_ms=self.open_ms-1),dict(c,signal_id="wrong")]:
                self.assertIsNone(p.fraction(bad,self.now))
            self.assertIsNone(p.fraction(c,self.open_ms/1000+121))
            with patch.object(p,"BULL_BOUNCE_REAL_TRADING_ENABLED",False):
                self.assertIsNone(p.fraction(c,self.now))
    def test_open_event_once_and_no_historical(self):
        with TemporaryDirectory() as d:
            obs=b.Observer(d,lambda n:[],lambda:{},Mock())
            obs.started_ms=self.rec["detected_ms"]-1
            obs.state["records"][self.rec["id"]]=self.rec
            obs.socket.openings["BTCUSDT"]=(self.open_ms,10.,self.open_ms+1000)
            with patch.object(p,"offer",return_value=True) as offer:
                obs.offer_live(self.rec,int(self.now*1000))
                obs.offer_live(self.rec,int(self.now*1000))
                self.assertEqual(self.rec["live_dispatch"],"QUEUED")
                offer.assert_called_once()
                self.assertEqual(json.loads(obs.file.read_text())["records"][self.rec["id"]]["live_dispatch"],"QUEUED")
                old=dict(self.rec);old.pop("live_dispatch")
                obs.started_ms=self.rec["detected_ms"]+1
                obs.offer_live(old,int(self.now*1000))
                offer.assert_called_once()
    def test_socket_and_expiry(self):
        sock=b.CandleSocket(Mock());ws=object();sock.ws=ws;sock.wanted={"BTCUSDT"}
        with patch.object(b.time,"time",return_value=self.now):
            sock.message(ws,json.dumps({"s":"BTCUSDT","k":{"i":"5m","x":False,"t":self.open_ms,"o":"10"}}))
        self.assertEqual(sock.opening("BTCUSDT"),(self.open_ms,10.,int(self.now*1000)))
        with TemporaryDirectory() as d:
            obs=b.Observer(d,lambda n:[],lambda:{},Mock())
            obs.started_ms=self.rec["detected_ms"]-1
            with patch.object(p,"offer") as offer:
                obs.offer_live(self.rec,self.open_ms-1)
                obs.offer_live(self.rec,self.open_ms+120001)
                self.assertEqual(self.rec["live_dispatch"],"EXPIRED")
                offer.assert_not_called()
class BounceExecutorTests(unittest.TestCase):
    def setUp(self):
        from test_bull_pattern_entry_policy import MarketFakeBroker
        from crash_night import NightExecutor
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.now=1800000000.0
        self.broker=MarketFakeBroker()
        self.broker.request=Mock(return_value={"symbol":"AUSDT","askPrice":"10"})
        self.executor=NightExecutor(self.tmp.name,self.broker,Mock(return_value={"ok":True}),Mock(),clock=lambda:self.now,enabled=True)
        self.addCleanup(self.executor.guard.close)
        o=int(self.now*1000)
        rec=dict(id=f"AUSDT-{o-900000}",symbol="AUSDT",setup_ms=o-900000,
                 confirmation_ms=o-300000,detected_ms=o-295000,next_ms=o,
                 pullback_low=9.,impulse_high=12.,gain_pct=15.,rvol=6.)
        self.c=p.bounce_candidate(rec,10.,o)
    def test_market_full_and_tp_and_dedup(self):
        self.assertTrue(self.executor.submit_bull(self.c))
        r,observed=self.executor.queue.get_nowait()
        self.executor.enter(r,observed)
        self.executor.enter(r,observed)
        self.assertEqual(len(self.broker.buys),1)
        self.assertEqual(len(self.broker.tps),1)
        order=self.executor.state["orders"][r["signal_id"]]
        self.assertEqual(order["phase"],"PROTECTED")
        self.assertEqual(order["risk_position_fraction"],1.)
        self.assertEqual(Decimal(order["risk_target_usdt"]),self.executor.position_usdt)
        self.assertEqual(Decimal(order["tp"]),Decimal("10.121"))
    def test_profit_lock_and_support(self):
        self.executor.profit_lock.entries_blocked=Mock(return_value=True)
        self.executor.enter(self.c,self.now)
        self.assertFalse(self.broker.buys)
        self.executor.profit_lock.entries_blocked=Mock(return_value=False)
        self.broker.request.return_value={"symbol":"AUSDT","askPrice":"8.99"}
        self.executor.enter(self.c,self.now)
        self.assertFalse(self.broker.buys)

if __name__=="__main__":unittest.main()

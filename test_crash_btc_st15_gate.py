"""Offline-only test; no live exchange connection."""
import os
import tempfile
import unittest
from unittest.mock import Mock, patch
import btc_flag_context as ctx
import bull_pattern_entry_policy as bull
from crash_night import NightExecutor, crash_entry_gate
from crash_failure_shadow import assess
from test_crash_services import FakeBroker
from test_crash_failure_shadow import candidate


class CrashBTCGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now=1800000000.0
        self.bar=int(self.now//900)*900000
        self.broker=FakeBroker()
        self.executor=NightExecutor(self.tmp.name,self.broker,Mock(return_value={"ok":True}),
            Mock(),clock=lambda:self.now,enabled=True)
        self.addCleanup(self.executor.guard.close)
        self.rec=candidate(at=self.now)
        self.rec["failure_shadow"]=assess(self.rec,())
        p=patch.dict(os.environ,{"CRASH_BOUNCE_REAL_ST15_ENABLED":"1",
            "CRASH_AUTO_POSITION_SIZING_ENABLED":"0"})
        p.start()
        self.addCleanup(p.stop)
        p=patch.object(ctx,"_snapshot",(self.bar,"BUY","BUY",{}))
        p.start()
        self.addCleanup(p.stop)
    def test_only_latest_double_buy(self):
        for a,b in (("BUY","BUY"),("BUY","SELL"),("SELL","BUY"),("SELL","SELL")):
            with self.subTest(a=a,b=b):
                ctx._snapshot=(self.bar,a,b,{})
                self.assertEqual(crash_entry_gate(self.rec,self.now) is None,a==b=="BUY")
        for snap in (None,(self.bar-900000,"BUY","BUY",{}),(self.bar+900000,"BUY","BUY",{})):
            ctx._snapshot=snap
            self.assertEqual(crash_entry_gate(self.rec,self.now),"CRASH_BTC_ST15_DATA_MISSING")
    def test_disabled_and_unknown_strategy(self):
        with patch.dict(os.environ,{"CRASH_BOUNCE_REAL_ST15_ENABLED":"0"}):
            self.assertFalse(self.executor.submit(self.rec,self.now))
            self.executor.enter(self.rec,self.now)
        self.executor.enter(dict(self.rec,strategy="UNKNOWN"),self.now)
        self.assertFalse(self.broker.buys)
    def test_double_buy_uses_existing_entry(self):
        self.assertTrue(self.executor.submit(self.rec,self.now))
        r,t=self.executor.queue.get_nowait()
        self.executor.enter(r,t)
        self.assertEqual(len(self.broker.buys),1)
        self.assertEqual(self.broker.buys[0][1].get("entry_kind","GTC"),"GTC")
    def test_flip_after_queue(self):
        self.assertTrue(self.executor.submit(self.rec,self.now))
        ctx._snapshot=(self.bar,"BUY","SELL",{})
        self.executor.enter(*self.executor.queue.get_nowait())
        self.assertFalse(self.broker.buys)
    def test_flip_during_preflight(self):
        def flip(symbol):
            ctx._snapshot=(self.bar,"SELL","BUY",{})
        self.broker.preflight=flip
        self.executor.enter(self.rec,self.now)
        self.assertFalse(self.broker.buys)
    def test_flip_after_order_persist(self):
        save=self.executor.save
        def flip():
            save()
            ctx._snapshot=(self.bar,"SELL","BUY",{})
        self.executor.save=flip
        self.executor.enter(self.rec,self.now)
        self.assertFalse(self.broker.buys)
        order=self.executor.state["orders"][self.rec["signal_id"]]
        self.assertEqual(order["phase"],"NO_FILL")
        self.assertTrue(order["entry_never_sent"])
    def test_bull_not_blocked_by_crash_switch(self):
        r=bull.new_candidate("b"*32,"AUSDT","bull-flag","15m","near",.8,self.now)
        with patch.dict(os.environ,{"CRASH_BOUNCE_REAL_ST15_ENABLED":"0"}):
            self.assertTrue(self.executor.submit(r,self.now))


if __name__=="__main__":
    unittest.main()

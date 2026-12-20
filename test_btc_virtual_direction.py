"""Offline regression coverage for the BTC direction and paper-only features."""
from datetime import datetime
from unittest.mock import Mock, patch
from io import BytesIO
import json
import os
import sqlite3
import tempfile
import unittest
import btc_virtual_direction as v
import btc_flag_context as feed
import btc_research_features as research
import btc_st_ai_prediction as ai
import bull_pattern_entry_policy as pol
import bull_pattern_research as bp
import candlestick_paper as candle

T = int(datetime(2026,12,19,19,15,tzinfo=v.TR).timestamp()*1000)
CLOSES = [47315.42,47398.41,47389.82,47248.03,47192.47]


def snap(prices=CLOSES, st="BUY", ma="BUY", t=T):
    return (t, st, ma, {t-(4-i)*v.STEP:([1.,1.,.1,"Yaklaşıyor",99.,"Yakın","",""]*2+["",price]) for i,price in enumerate(prices)})


def bars():
    return [[T-(97-i)*v.STEP,0,0,0,100+i*.1,10,T-(96-i)*v.STEP-1,0,10,3+i%4] for i in range(97)]


class Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(feed,"_snapshot",snap()))
        self.enterContext(patch.object(pol.time,"time",return_value=T/1000+8))
        self.cb = Mock(return_value=True)
        self.enterContext(patch.object(pol,"_SUBMITTER",self.cb))
        now=T/1000
        self.orders=[pol.morning_candidate(key*24,coin,"1h","Morning Star",now,now-3600)
                     for key,coin in (("a","KASUSDT"),("b","ATOMUSDT"))]
        for kind in ("bull-flag","bull-pennant"):
            self.orders.extend([pol.new_candidate("a"*32,"SOLUSDT",kind,"15m","near",.85,now),
                                pol.hourly_candidate("b"*32,"ADAUSDT",kind,"1h","forming",.5,now)])

    def test_1915_both_morning_and_all_bulls_wait_then_fresh_up(self):
        d = v.at(T+8000)
        self.assertEqual((d["bull"],d["bear"],d["direction"]),(2,1,"Bekle"))
        for r in self.orders:
            self.assertFalse(pol.offer(r,T/1000+8))
            self.assertIsNone(pol.fraction(r,T/1000+8))
        self.cb.assert_not_called()
        feed._snapshot=snap([1,2,3,4,5])
        for r in self.orders:
            self.assertTrue(pol.offer(r,T/1000+8))

    def test_fail_closed(self):
        r=self.orders[0]
        for bad in (None,(T,"BUY","BUY",{}),snap(t=T-v.STEP),snap(t=T+v.STEP),
                    snap([1,2,3,4,float("nan")]),snap([1,2,3,4,5],"SELL","BUY"),
                    snap([1,2,3,4,5],"SELL","SELL"),snap([1,2,3,4,5],"BUY","SELL")):
            feed._snapshot=bad
            self.assertFalse(pol.offer(r,T/1000+8))
        feed._snapshot=snap([1,2,3,4,5])
        for old in (None,T-v.STEP):
            self.assertFalse(pol.offer(dict(r,btc_signal_bar=old),T/1000+8))
        self.cb.assert_not_called()

    def test_matrix(self):
        self.assertEqual(v.score("SELL","SELL",[1,2,3,4,5])["direction"],"Bekle")
        self.assertEqual(v.score("SELL","SELL",[5,4,3,2,1])["direction"],"Aşağı")
        self.assertEqual(v.score("BUY","SELL",[101,100,101,100,101])["direction"],"Yukarı")
        self.assertEqual(v.score("BUY","SELL",[99,100,99,100,99])["direction"],"Aşağı")
        self.assertEqual(v.score("BUY","BUY",[100]*5)["direction"],"Yukarı")

    def test_paper_both_sides_and_no_bear_submit(self):
        for label,prices,st in (("Bekle",CLOSES,"BUY"),("Aşağı",[5,4,3,2,1],"SELL"),("Yukarı",[1,2,3,4,5],"BUY")):
            feed._snapshot=snap(prices,st,st)
            with tempfile.TemporaryDirectory() as root, patch.dict(os.environ,{"DATA_DIR":root}), \
                 patch.object(bp,"FRAMES",("15m",)), patch.object(bp.legacy,"_telegram"), \
                 patch.object(bp,"_sheet"), patch.object(bp,"_paper_market_price",return_value=100), \
                 patch.object(feed,"higher_st",{(tf,T//period*period):st for tf,period in
                     (("1h",3600000),("4h",14400000),("1d",86400000))},create=True):
                items=[dict(id="id",exchange="binance-futures",tf="15m",symbol="BTCUSDT",
                       item=dict(type=kind,status="forming")) for kind in ("bear-flag","bear-pennant","bull-flag","bull-pennant")]
                cb=Mock(return_value=True)
                with patch.object(pol,"_SUBMITTER",cb),patch.object(bp.legacy,"_api",return_value=dict(kind="patterns",timeframe="15m",items=items)):
                    bp.step()
                self.assertEqual(cb.call_count,2 if label=="Yukarı" else 0)
                self.assertTrue(all(c.args[0]["pattern"].startswith("bull-") for c in cb.call_args_list))
                db=bp.database()
                rows=db.execute("SELECT kind,target,payload FROM patterns").fetchall()
                db.close()
                self.assertEqual(len(rows),4)
                for kind,target,payload in rows:
                    self.assertEqual(json.loads(payload)["btc_virtual"]["direction"],label)
                    self.assertEqual(target,99 if kind in bp.BEARS else 101)
                self.assertEqual(bp._outcome([[T,100,100,98,99,1]],100,99,T),"TP_1_PERCENT")

    def test_morning_with_wait_is_persisted(self):
        with tempfile.TemporaryDirectory() as root,patch.dict(os.environ,{"DATA_DIR":root}), \
             patch.object(candle,"FRAMES",("1h",)),patch.object(candle,"_archive"),patch.object(candle,"_notify"), \
             patch.object(candle,"_sheet"),patch.object(candle,"_scan_quota_ok",return_value=True), \
             patch.object(candle,"_api",return_value=dict(kind="candlesticks",timeframe="1h",items=[
                 dict(exchange="binance-futures",tf="1h",symbol=s,price=100,computedAt=T-3600000,
                      item=dict(name="Morning Star",state="complete")) for s in ("KASUSDT","ATOMUSDT")])):
            candle.step()
            db=candle._db()
            with db:
                rows=db.execute("SELECT btc_virtual FROM signals").fetchall()
            db.close()
            self.assertEqual([json.loads(x[0])["direction"] for x in rows],["Bekle","Bekle"])
            self.cb.assert_not_called()

    def test_replay(self):
        rows=[[datetime.fromtimestamp((T-i*v.STEP)/1000,v.TR).strftime(v.FMT),px,"🟢 BUY","🟢 BUY"]
              for i,px in enumerate(reversed(CLOSES))]
        book=Mock()
        book.worksheet.return_value.get.return_value=rows
        self.assertEqual(v.signal_values(v.replay(book)[T])[2:5],["Bekle",2,1])
        self.assertEqual(v.history_values(rows[0:2]+rows[3:],1)[0][0],v.MISSING)

    def test_offline_research(self):
        sample=bars()
        f=research.compute(T,sample,None)
        self.assertEqual(f,research.compute(T,sample+[[T,0,0,0,0,0,T+v.STEP-1]],None))
        self.assertAlmostEqual(f["kalman_15m"],109.7,places=3)
        self.assertLessEqual(abs(f["taker_imbalance"]),1)
        with self.assertRaises(ValueError):
            research.compute(T,sample[1:],None)

    def test_real_parquet_mock_storage(self):
        import pyarrow.parquet as pq
        db=sqlite3.connect(":memory:")
        ai.init(db)
        with patch.object(feed,"_research_bars",(T,bars())):
            ai.save_research(db,T)
        db.execute("INSERT INTO obs VALUES (?,?)",(T,ai.dump(ai.features(feed._snapshot))))
        ai.mark(db,T)
        client=Mock()
        def head(**kw):
            obj=client.put_object.call_args.kwargs
            return dict(ContentLength=len(obj["Body"]),Metadata=obj["Metadata"])
        client.head_object.side_effect=head
        ai.archive(db,client,"offline")
        blob=client.put_object.call_args.kwargs["Body"]
        r=pq.read_table(BytesIO(blob),use_threads=False).to_pylist()[0]
        self.assertEqual(r["virtual_direction"],"Bekle")
        self.assertGreater(r["kalman_price"],0)
        self.assertIn("hmm_up_state",json.loads(r["research_json"]))
        self.assertEqual(db.execute("SELECT count(*) FROM dirty").fetchone()[0],0)
        db.close()

    def test_fake_broker_final_recheck(self):
        from crash_night import NightExecutor
        from test_bull_pattern_entry_policy import MarketFakeBroker
        for stage in ("queue","preflight","after_save","allowed"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as root:
                feed._snapshot=snap([1,2,3,4,5])
                b=MarketFakeBroker()
                b.request=Mock(return_value={"symbol":"AUSDT","askPrice":"10"})
                ex=NightExecutor(root,b,Mock(return_value={"ok":True}),Mock(),clock=lambda:T/1000+8,enabled=True)
                try:
                    r=pol.new_candidate("a"*32,"AUSDT","bull-flag","15m","near",.9,T/1000+8)
                    self.assertTrue(ex.submit_bull(r))
                    def block(*args):
                        feed._snapshot=snap()
                    if stage=="queue":
                        block()
                    elif stage=="preflight":
                        b.preflight=block
                    elif stage=="after_save":
                        save=ex.save
                        def changed():
                            save()
                            block()
                        ex.save=changed
                    ex.enter(*ex.queue.get_nowait())
                    self.assertEqual(len(b.buys),int(stage=="allowed"))
                    self.assertEqual(len(b.tps),int(stage=="allowed"))
                    if stage=="after_save":
                        self.assertTrue(ex.state["orders"][r["signal_id"]]["entry_never_sent"])
                finally:
                    ex.guard.close()

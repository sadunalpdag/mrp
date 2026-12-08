import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
import bull_bounce as b

class BullBounceTests(unittest.TestCase):
    def test_select_gain_and_market_cap(self):
        ticks=[dict(symbol=f"C{i}USDT",priceChangePercent=10+i%11,quoteVolume=i+1) for i in range(25)]
        ticks += [dict(symbol="BADUSDT",priceChangePercent=21,quoteVolume=100)]
        selected=b.select(ticks,{t["symbol"] for t in ticks})
        self.assertEqual(len(selected),20)
        self.assertEqual(selected[0]["symbol"],"C24USDT")
        self.assertNotIn("BADUSDT",[r["symbol"] for r in selected])

    def test_daily_no_gaps_or_current_day(self):
        daily=[[i*b.DAY,10,12,9,11,100] for i in range(50)]
        self.assertEqual(b.daily_metrics(daily,50*b.DAY)["avg_volume"],100)
        self.assertIsNone(b.daily_metrics(daily[:-1],50*b.DAY))
        self.assertIsNone(b.daily_metrics(daily,51*b.DAY))

    def test_closed_bar_validation(self):
        self.assertEqual(b.bar([0,10,12,9,11,1,b.STEP-1],b.STEP,b.STEP),[0,10.,12.,9.,11.,1.])
        self.assertIsNone(b.bar([0,10,12,9,11,1,b.STEP-1],b.STEP,b.STEP-1))

    def test_setup(self):
        # two green 15m candles followed by red, then a later 5m red/green crossing
        prices=[(10,10.2),(10.2,10.5),(10.5,11),(11,11.3),(11.3,11.6),(11.6,12),
                (12,11.8),(11.8,11.6),(11.6,11.4),(11.4,11.3),(11.3,11.2),(11.2,11.6)]
        rows=[[i*b.STEP,o,max(o,c)+.01,min(o,c)-.01,c,100] for i,(o,c) in enumerate(prices)]
        result=b.setup(rows)
        self.assertIsNotNone(result)
        self.assertEqual(result["confirmation_ms"],12*b.STEP)
        self.assertIsNone(b.setup(rows[:4]+rows[5:]))
        self.assertIsNone(b.setup(rows[:-1]+[[11*b.STEP,11.2,11.6,11.1,11.25,100]]))

    def test_no_retroactive_or_gap_fill(self):
        r=dict(status="PENDING",next_ms=2*b.STEP,confirmation_ms=b.STEP,pullback_low=9)
        past=[b.STEP,10,20,9,11,1]
        future=[3*b.STEP,10,20,9,11,1]
        self.assertFalse(b.progress(r,[past,future],4*b.STEP))
        self.assertEqual(r["status"],"PENDING")
        nextbar=[2*b.STEP,10,10.2,9.5,10.1,1]
        self.assertTrue(b.progress(r,[past,nextbar],3*b.STEP))
        self.assertEqual(r["status"],"TP")
        self.assertEqual(r["entry"],10)
        self.assertEqual(r["return_pct"],1)

    def test_stop_observation_and_timeout_no_fabricated_loss(self):
        r=dict(status="PENDING",next_ms=b.STEP,confirmation_ms=0,pullback_low=9)
        self.assertTrue(b.progress(r,[[b.STEP,10,10.05,8.9,9.5,1]],2*b.STEP))
        self.assertTrue(r["stop_touched"])
        self.assertEqual(r["status"],"OPEN")
        self.assertTrue(b.progress(r,[],b.HORIZON+26*60_000))
        self.assertEqual(r["status"],"DATA_UNAVAILABLE")
        self.assertNotIn("return_pct",r)

    def test_gateway_deferral_no_requests(self):
        with TemporaryDirectory() as d:
            obs=b.Observer(d,lambda now:[],lambda:{},Mock())
            obs.selected=["C1USDT"]
            obs.next_select=float("inf")
            obs.next_publish=float("inf")
            with patch.object(b,"paper_rest_available",return_value=False), patch.object(obs,"get") as get:
                obs.tick(1000)
                get.assert_not_called()

    def test_paper_only_no_broker(self):
        with open(b.__file__) as f: source=f.read()
        for forbidden in ("BinanceBroker","/fapi/v1/order","API_KEY","api.coinbeacon"):
            self.assertNotIn(forbidden,source)

if __name__=="__main__":unittest.main()

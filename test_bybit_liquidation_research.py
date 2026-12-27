import json, tempfile, unittest
from pathlib import Path
import bybit_liquidation_research as m

class TestCapture(unittest.TestCase):
    def ticker(self,c,t,kind="snapshot",data=None):
        c.receive(json.dumps(dict(topic="tickers.BTCUSDT",type=kind,data=data or
            dict(markPrice="100",openInterest="12",fundingRate="0.0001"))),t)

    def test_side_and_partial(self):
        c=m.Capture()
        c.receive('{"op":"subscribe","success":true}',59)
        self.ticker(c,59)
        for t in (60,70,80,90,100,110,120):
            self.ticker(c,t,"delta",{"markPrice":"101"})
        c.receive(json.dumps(dict(topic="allLiquidation.BTCUSDT",data=[
            dict(s="BTCUSDT",S="Buy",p="90",v="2"),
            dict(s="BTCUSDT",S="Sell",p="110",v="3")])),96)
        btc,eth=c.finish(60,123)
        self.assertEqual((btc["long_usdt_est"],btc["short_usdt_est"]),(180,330))
        self.assertEqual((btc["oi"],btc["funding_pct"]),(12,0.01))
        self.assertTrue(btc["complete"])
        self.assertFalse(eth["complete"])
        c.reset()
        self.assertFalse(c.finish(120,183)[0]["complete"])

    def test_gap_and_delta_without_snapshot(self):
        c=m.Capture()
        c.receive('{"op":"subscribe","success":true}',59)
        self.ticker(c,60,"delta",{"markPrice":"101"})
        self.assertFalse(c.finish(60,123)[0]["complete"])

    def test_outcome_and_archive(self):
        with tempfile.TemporaryDirectory() as d:
            db=m.db_open(Path(d)/"data.sqlite")
            def row(t,price=100,complete=True):
                return dict(minute=t,pair="BTCUSDT",complete=complete,mark=price,
                  open=price,high=price*1.02,low=price*.99,oi=12,funding_pct=.01,
                  long_usdt_est=2,short_usdt_est=1,long_count=1,short_count=1,ticks=4)
            m.save(db,[row(t) for t in range(0,960,60)])
            x=m.outcome(db,"BTCUSDT",60,15)
            self.assertEqual(x["status"],"complete")
            self.assertTrue(x["tp1_long"])
            self.assertEqual(m.outcome(db,"ETHUSDT",60,15)["status"],"gap")
            self.assertEqual(m.summarize(m.read(db,"BTCUSDT",0,900),15,"BTCUSDT",900)["covered"],15)
            class Fake:
                def put_object(self,**kw): self.body=kw["Body"];self.key=kw["Key"]
                def head_object(self,**kw):return {"ContentLength":len(self.body)}
            client=Fake()
            m.archive(db,900,client,"test")
            import pyarrow.parquet as pq,io
            records=pq.read_table(io.BytesIO(client.body)).to_pylist()
            self.assertTrue(any(r["kind"]=="features" and r["covered"]==15 for r in records))
            self.assertTrue(any(r["kind"]=="minute" and r["mark"]==100 for r in records))
            self.assertTrue(client.key.endswith(".parquet"))
if __name__=="__main__":unittest.main()

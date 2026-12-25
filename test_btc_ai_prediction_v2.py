import json
import sqlite3
import unittest
from unittest.mock import Mock
from io import BytesIO
import btc_st_ai_prediction as v1
import btc_ai_prediction_v2 as v2

T=1800000000000
def f(st="BUY",ma="BUY",price=100,atr=.5):
    return dict(st=st,ma=ma,price=price,st_atr=atr,ma_atr=atr)

class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(":memory:")
        v1.init(self.db)
        v2.init(self.db)
    def tearDown(self):
        self.db.close()
    def add(self,t,obs):
        self.db.execute("INSERT INTO obs VALUES (?,?)",(t,json.dumps(obs)))
        for h in v2.HORIZONS:
            for k in v1.TARGETS:
                self.db.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
                                (t,h,k,.5,.8,None,.8,0,None,"v1"))
        self.db.commit()
    def test_intermediate_flip_and_wait_move(self):
        obs={T+i*v2.STEP:f("SELL" if i==1 else "BUY",price=101 if i==1 else 100) for i in range(5)}
        y=v2.actual_path(obs,T,4)
        self.assertTrue(y["st_flip"])
        self.assertTrue(y["st_endpoint_continues"])
        self.assertEqual(y["st_first_flip_min"],15)
        self.assertFalse(y["quiet"])
        self.assertIsNone(y["price_actual"])
        del obs[T+2*v2.STEP]
        self.assertIsNone(v2.actual_path(obs,T,4))
    def test_fresh_idempotent_and_exact_resolution(self):
        self.add(T,f())
        v2.step(self.db,T,T+1000)
        v2.step(self.db,T,T+2000)
        self.assertEqual(self.db.execute("SELECT count(*) FROM v2_forecasts").fetchone()[0],2)
        original=self.db.execute("SELECT payload FROM v2_forecasts WHERE h=1").fetchone()[0]
        for i in range(1,5):
            self.add(T+i*v2.STEP,f("SELL" if i==1 else "BUY",price=101 if i==1 else 100))
            v2.step(self.db,T+i*v2.STEP,T+i*v2.STEP+181000)
        r=self.db.execute("SELECT payload,result FROM v2_forecasts WHERE h=1").fetchone()
        self.assertEqual(r[0],original)
        self.assertTrue(json.loads(r[1])["st_flip"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM v2_forecasts WHERE result IS NOT NULL").fetchone()[0],2)
        self.assertEqual(v2.report(self.db,T+4*v2.STEP)[15]["wait_missed_move"],1)
    def test_future_data_cannot_change_forecast(self):
        obs={T+i*v2.STEP:f() for i in range(-120,5)}
        ps={(t,h):dict(st=.8,ma=.8,price=.6) for t in obs for h in v2.HORIZONS}
        p=v2.forecast(T,4,obs,ps,{})
        for i in range(1,5):
            obs[T+i*v2.STEP]=f("SELL","SELL",1)
        self.assertEqual(p,v2.forecast(T,4,obs,ps,{}))
    def test_threshold_requires_data(self):
        self.assertIsNone(v2.select_rule([({"near_atr":0},True)]))
        data=[({"near_atr":0 if i<10 else -3},i<10) for i in range(100)]
        d=v2.select_rule(data)
        self.assertEqual(d["feature"],"near_atr")
        self.assertEqual(d["threshold"],0)
    def test_weights_common_and_normalized(self):
        weights,n=v2.model_weights([({"a":.9,"b":.1},1)]*40,{"a":.6,"b":.6})
        self.assertEqual(n,40)
        self.assertGreater(weights["a"],weights["b"])
        self.assertAlmostEqual(sum(weights.values()),1)
    def test_r2_separate_prefix_and_checksum(self):
        self.add(T,f())
        v2.step(self.db,T,T+1000)
        client=Mock()
        client.head_object.side_effect=lambda **kw: dict(ContentLength=len(client.put_object.call_args.kwargs["Body"]),Metadata=client.put_object.call_args.kwargs["Metadata"])
        v2.archive(self.db,client,"test")
        blob=client.put_object.call_args.kwargs
        self.assertTrue(blob["Key"].startswith(v2.PREFIX+"/"))
        import pyarrow.parquet as pq
        self.assertEqual(len(pq.read_table(BytesIO(blob["Body"])).to_pylist()),2)
        self.assertEqual(self.db.execute("SELECT count(*) FROM v2_dirty").fetchone()[0],0)

if __name__=="__main__":
    unittest.main()

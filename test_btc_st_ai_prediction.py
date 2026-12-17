import sqlite3
import unittest
from unittest.mock import patch
import btc_st_ai_prediction as m

class TrendPredictionTests(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(":memory:")
        m.init(self.db)
        self.t=1800000000000
        self.f={"st":"BUY","ma":"SELL","price":100.0,"st_distance":1.2,
                "ma_distance":.2,"st_atr":2.0,"ma_atr":.5,"history":[]}
        with self.db:
            self.db.execute("INSERT INTO obs VALUES (?,?)",(self.t,m.dump(self.f)))
    def tearDown(self):
        self.db.close()
    def test_no_future_labels_in_features(self):
        v=[1,2,.1,"Yaklaşıyor",99,"Orta","FUTURE","FUTURE",
           .2,.3,.1,"Yaklaşıyor",101,"Kritik","FUTURE","FUTURE","FUTURE",100]
        f=m.features((self.t,"BUY","SELL",{self.t:v,self.t+m.STEP:v}))
        self.assertNotIn("FUTURE",m.dump(f))
        self.assertEqual(len(f["history"]),1)
    def test_one_call_and_exact_horizon_resolution(self):
        fake={f"{h}_{k}":.7 for h in m.HORIZONS for k in m.TARGETS}
        with patch.object(m.time,"time",return_value=self.t/1000+10),patch.dict(m.os.environ,{"BTC_ST_GEMINI_DAILY_LIMIT":"96"}),patch.object(m,"ask_gemini",return_value=(fake,"test")) as api:
            m.predict(self.db,self.t,self.f)
            m.predict(self.db,self.t,self.f)
            self.assertEqual(api.call_count,1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM predictions").fetchone()[0],6)
        future=dict(self.f,price=99,st="SELL")
        with self.db:
            m.resolve(self.db,self.t+m.STEP,future)
        self.assertEqual(self.db.execute("SELECT count(*) FROM predictions WHERE actual IS NOT NULL").fetchone()[0],3)
        self.assertEqual(self.db.execute("SELECT actual FROM predictions WHERE h=1 AND target='price'").fetchone()[0],0)
        self.assertEqual(len(m.training(self.db,self.t,1,"price")),0)
        self.assertEqual(len(m.training(self.db,self.t+m.STEP,1,"price")),1)
        with self.db:
            m.resolve(self.db,self.t+4*m.STEP,dict(future,price=101))
        self.assertEqual(self.db.execute("SELECT count(*) FROM predictions WHERE actual IS NOT NULL").fetchone()[0],6)
    def test_failed_gemini_falls_back(self):
        with patch.object(m.time,"time",return_value=self.t/1000+10),patch.dict(m.os.environ,{"BTC_ST_GEMINI_DAILY_LIMIT":"96"}),patch.object(m,"ask_gemini",side_effect=RuntimeError):
            m.predict(self.db,self.t,self.f)
        self.assertEqual(self.db.execute("SELECT count(*) FROM predictions WHERE ai IS NULL AND stat=hybrid AND weight=0").fetchone()[0],6)
    def test_no_stale_forecast(self):
        with patch.object(m.time,"time",return_value=self.t/1000+181),patch.object(m,"ask_gemini") as api:
            m.predict(self.db,self.t,self.f)
        api.assert_not_called()
        self.assertEqual(self.db.execute("SELECT count(*) FROM predictions").fetchone()[0],0)
if __name__=="__main__":
    unittest.main()

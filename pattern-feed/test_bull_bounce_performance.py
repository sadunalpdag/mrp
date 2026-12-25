import unittest
import performance as p

class BounceProjectionTests(unittest.TestCase):
    def test_groups_invalid_and_unknown(self):
        t=1798195500000
        def record(i,invalid,status,mae):
            row=dict(id=str(i),symbol="TESTUSDT",signal_ms=str(t),entry_ms=str(t+300000),status=status,
                     tp_ms=str(t+600000) if status=="TP" else "",invalid_entry=str(invalid),
                     gain_pct="15.2",entry="0.0123",rvol="6.5",mae_pct=str(mae),BTC_15m_ST="BUY",BTC_15m_STMA="SELL",
                     h8="TP" if status=="TP" else "PENDING")
            return [row.get(k,"") for k in p.BOUNCE_KEYS]
        d=p.bounce_projection([record(1,False,"TP",-3),record(2,False,"TRACKING",-8),record(3,True,"TP",-5)],t+1000000)
        a=d["groups"]["valid/all"]["summary"]
        self.assertEqual((a["total"],a["tp"],a["entered"],a["mae_worst"]),(2,1,2,-8))
        self.assertEqual(a["horizons"]["8"],{"hit":1,"n":1})
        self.assertEqual(d["groups"]["invalid/all"]["summary"]["tp"],1)
        self.assertEqual(d["rows"][0]["entry"],.0123)
        self.assertEqual(d["rows"][0]["ETH_1h_ST"],"?")
        slot=d["rows"][0]["slot"]
        self.assertEqual(d["groups"]["valid/all"]["matrices"]["BTC_15m"][slot][1]["entered"],2)

if __name__=="__main__":unittest.main()

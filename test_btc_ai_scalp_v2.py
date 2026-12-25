import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import btc_ai_scalp_v2 as m
class Tests(unittest.TestCase):
    def state(self):
        s=m.new_scenario(1800000000);s["last_bar"]=60
        s["pending"]={"side":"LONG","eligible":180,"confidence":.9,"regime":"test","reason":"test"}
        return s
    def test_no_fill_before_eligible(self):
        s=self.state();m.advance(s,[(120,100,100,100,100,1)])
        self.assertIsNone(s["position"]);self.assertIsNotNone(s["pending"])
    def test_both_hit_conservative(self):
        s=self.state();m.advance(s,[(120,100,100,100,100,1),(180,100,101,99,100,1)])
        self.assertEqual(s["events"][-1]["result"],"STOP_BOTH")
        self.assertLess(s["balance"],1000);self.assertEqual(s["closed"],1)
    def test_target_net_fee(self):
        s=self.state();m.advance(s,[(120,100,100,100,100,1),(180,100,100.5,100,100.3,1)])
        self.assertEqual(s["events"][-1]["result"],"TP");self.assertGreater(s["net"],0)
        self.assertLess(s["net"],s["balance"]*.002)
    def test_gap_freezes(self):
        s=self.state()
        with self.assertRaisesRegex(ValueError,"UNRESOLVED_PAPER_GAP"):m.advance(s,[(180,100,100,100,100,1)])
        self.assertIsNone(s["position"]);self.assertIsNotNone(s["pending"])
    def test_slot_claim_wait_when_no_data(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"s.json";s=m.new_state(1800000000)
            with patch.object(m,"market",side_effect=ValueError("STALE_OR_GAP")):m.step(s,p,1800000000)
            self.assertEqual(s["scenarios"]["S2"]["last"]["decision"],"WAIT");self.assertIn("STALE_OR_GAP",s["scenarios"]["S2"]["last"]["reason"])
            self.assertEqual(s["calls"],0);self.assertTrue(p.exists())
            with patch.object(m,"market") as call:m.step(s,p,1800000000);call.assert_not_called()
    def test_four_targets_independent(self):
        root=m.new_state(1800000000)
        for sid,sc in root["scenarios"].items():
            sc["last_bar"]=60
            sc["pending"]={"side":"LONG","eligible":120,"confidence":.9,"regime":"test","reason":"test"}
            m.advance(sc,[(120,100,100.35,100,100.3,1)])
        self.assertEqual([sc["closed"] for sc in root["scenarios"].values()],[1,1,0,0])
        self.assertEqual(root["scenarios"]["S4"]["balance"],1000)
        self.assertEqual(root["scenarios"]["S5"]["balance"],1000)
    def test_shared_calls_and_independent_gates(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"state.json";slot=1800000000
            s=m.new_state(slot)
            s["scenarios"]["S2"]["balance"]=1021
            response=dict(decision="LONG",p2=.95,p3=.91,p4=.85,p5=.79,reason="test",regime="test")
            with patch.object(m,"market",return_value=[(slot-60,100,101,99,100,1)]) as market,patch.object(m,"features",return_value={"3m":{"atr":1}}),patch.object(m,"ask",return_value=response) as ask,patch.object(m.time,"time",return_value=slot+10):
                m.step(s,path,slot)
                market.assert_called_once();ask.assert_called_once()
            self.assertEqual(s["calls"],1)
            self.assertEqual([bool(sc["pending"]) for sc in s["scenarios"].values()],[False,True,True,False])
            self.assertEqual(s["scenarios"]["S3"]["pending"]["eligible"],s["scenarios"]["S4"]["pending"]["eligible"])
            self.assertEqual(len(m.report(s)["scenarios"]),4)
            self.assertEqual(m.restore(path,None,None)["calls"],1)
    def test_migrate_preserves_s2_and_quota(self):
        old=m.new_scenario(1800000000)
        old.update(version=m.LEGACY_VERSION,calls=15,last_slot=1800000000,r2="ok",balance=1022,net=22,closed=2,wins=2)
        root=m.migrate(old)
        self.assertEqual(root["calls"],15)
        self.assertEqual(root["scenarios"]["S2"]["balance"],1022)
        self.assertEqual(root["scenarios"]["S3"]["balance"],1000)
        self.assertEqual(root["scenarios"]["S2"]["closed"],2)
if __name__=="__main__":unittest.main()

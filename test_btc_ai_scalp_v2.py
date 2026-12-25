import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import btc_ai_scalp_v2 as m
class Tests(unittest.TestCase):
    def state(self):
        s=m.new_state(1800000000);s["last_bar"]=60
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
            self.assertEqual(s["last"]["decision"],"WAIT");self.assertIn("STALE_OR_GAP",s["last"]["reason"])
            self.assertEqual(s["calls"],0);self.assertTrue(p.exists())
            with patch.object(m,"market") as call:m.step(s,p,1800000000);call.assert_not_called()
if __name__=="__main__":unittest.main()

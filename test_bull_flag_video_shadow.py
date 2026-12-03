import unittest
from unittest.mock import patch
import bull_flag_video_shadow as shadow
import bull_pattern_research as research

S=shadow.STEP


def history():
    # Quiet history, then 3 upward candles and 2 low-volume pullback candles.
    rows=[[i*S,100,100.2,99.9,100,10] for i in range(30)]
    rows += [[30*S,100,102.2,100,102,12],
             [31*S,102,104.2,102,104,15],
             [32*S,104,106,104,105.8,20],
             [33*S,105.8,105.9,104.8,105,6],
             [34*S,105,105.1,103,103.3,5]]
    return rows


class TestVideoShadow(unittest.TestCase):
    def test_setup_records_metrics(self):
        rows=history()
        m=shadow.setup(rows,"15m",35*S)
        self.assertIn(m["setup_status"], ("PASS","FILTERED"))
        self.assertEqual(m["pullback_count"],2)
        self.assertEqual(m["pole_green_count"],3)
        self.assertEqual(m["retracement"],.5)
        self.assertTrue(m["checks"]["lower_pullback_volume"])
        self.assertEqual(m["setup_source"],"LOCAL_CANDLE_SEQUENCE")

    def test_developing_bar_and_gap(self):
        rows=history()
        self.assertEqual(shadow.setup(rows+[ [35*S,100,200,90,150,99] ],"15m",35*S+10),
                         shadow.setup(rows,"15m",35*S+10))
        self.assertEqual(shadow.setup(rows[:10]+rows[11:],"15m",35*S)["setup_status"],"DATA_UNAVAILABLE")

    def test_hourly_aggregation_ignores_partial(self):
        rows=[[i*S,100,102,99,101,2] for i in range(7)]
        self.assertEqual(shadow.aggregate(rows,"1h",7*S),[[0,100,102,99,101,8]])

    def test_confirm_then_next_open_no_same_bar_tp(self):
        m={"setup_status":"PASS","trigger":105,"pullback_low":102,
           "pullback_mean_volume":5,"tf":"15m"}
        bars=[[35*S,104,110,103,106,10]]
        self.assertEqual(shadow.outcome(m,bars,35*S,8*S)["result"],"CONFIRMED_NO_FILL")
        bars.append([36*S,106,108,105,107,9])
        self.assertEqual(shadow.outcome(m,bars,35*S,8*S)["result"],"TP_1_PERCENT")
        bars[-1][3]=101
        self.assertEqual(shadow.outcome(m,bars,35*S,8*S)["result"],"AMBIGUOUS")

    def test_budget_and_disabled(self):
        obj={"payload":{"video_shadow_enabled":True},"first_ms":35*S,
             "symbol":"TESTUSDT","tf":"15m","outcome_24h":None}
        with patch.object(research.legacy,"_bars") as bars:
            research._video_shadow_followup(obj,[0])
            bars.assert_not_called()
        self.assertNotIn("video_shadow",obj["payload"])


if __name__=="__main__":
    unittest.main()

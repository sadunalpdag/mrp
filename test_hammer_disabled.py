import unittest
from unittest.mock import Mock, patch
import bull_pattern_entry_policy as p

class HammerDisabledTests(unittest.TestCase):
    def test_all_hammer_timeframes_no_live_offer(self):
        with patch.object(p,"_SUBMITTER",Mock()),patch.object(p.virtual,"at",Mock(side_effect=AssertionError("no live lookup"))):
            for tf in ("15m","1h","4h","1d"):
                r={"strategy":p.v2.VERSION,"pattern":"Hammer","tf":tf}
                self.assertFalse(p.strategy_enabled(r))
                self.assertIsNone(p.fraction(r,1800000000))
                self.assertFalse(p.offer(r,1800000000))
            p._SUBMITTER.assert_not_called()
    def test_other_strategies_unchanged(self):
        for r in [{"strategy":p.v2.VERSION,"pattern":"bull-flag"},{"strategy":p.v2.VERSION,"pattern":"bull-pennant"},
                  {"strategy":p.MORNING_STAR_STRATEGY},{"strategy":p.MORNING_STAR_15M_STRATEGY},
                  {"strategy":p.BULL_BOUNCE_STRATEGY}]:
            self.assertTrue(p.strategy_enabled(r))
        self.assertFalse(p.strategy_enabled({"strategy":p.v2.VERSION,"pattern":"bear-flag"}))

if __name__=="__main__":unittest.main()

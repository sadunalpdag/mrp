import unittest
import tempfile
from unittest.mock import patch
from stock_bull_flag_paper import levels, simulate, database, record_scan, key

class PaperTest(unittest.TestCase):
    def test_render_key_name(self):
        with patch.dict("os.environ",{"Tickerdb":"test-token"},clear=True):
            self.assertEqual(key(),"test-token")
    def test_levels(self):
        self.assertEqual(levels(100,120),[102.5,105,107.5,110])
    def test_no_fill(self):
        self.assertEqual(simulate(100,[("a",105,106,104,105)])[0],"NO_ENTRY")
    def test_tp_after_fill(self):
        self.assertEqual(simulate(100,[("a",102,102,99,100),("b",100,102,99,101)])[0],"TP")
    def test_ambiguous(self):
        self.assertEqual(simulate(100,[("a",102,102,99,100)])[0],"AMBIGUOUS")
    def test_gap(self):
        self.assertEqual(simulate(100,[("a",98,100,97,99)])[1],98)
    def test_scan_filters_and_four_rows(self):
        with tempfile.TemporaryDirectory() as d, patch.dict("os.environ",{"DATA_DIR":d}):
            db=database()
            base=dict(asset_class="stock",pattern_bull_flag_state="mature",
                      pattern_bull_flag_breakout=False,support_level_price=100,resistance_level_price=120)
            record_scan(db,"2026-12-04","2026-12-03",
                        [dict(base,ticker="AAPL"),dict(base,ticker="TEST"),
                         dict(base,ticker="MSFT",pattern_bull_flag_breakout=True)],
                        {"AAPL","MSFT"},"now")
            self.assertEqual([x[0] for x in db.execute("SELECT planned FROM paper ORDER BY level")],
                             [102.5,105,107.5,110])
            self.assertEqual(db.execute("SELECT matched FROM scans").fetchone()[0],1)
            db.close()
    def test_invalid(self):
        with self.assertRaises(ValueError): levels(100,99)

if __name__ == "__main__": unittest.main()

import unittest
import tempfile
from unittest.mock import patch
from stock_bull_flag_paper import levels, simulate, database, record_scan, key, scan_rows, tickerdb_snapshot, tickerdb_only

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
    def test_tickerdb_search_filter_and_pagination(self):
        day = "2026-12-03"
        with patch("stock_bull_flag_paper.get_json", side_effect=[
            {"plan":"Free", "usage":{"monthly_requests_remaining":200}},
            {"date":None,"row_dates_by_asset_class":{"stock":day},"results":[{"ticker":"AAPL"}],"has_more":True,"next_offset":1},
            {"date":day,"results":[{"ticker":"MSFT"}],"has_more":False}]) as call:
            self.assertEqual(len(scan_rows(day)),2)
            import json
            params = call.call_args_list[1].args[2]
            self.assertNotIn("asset_class",params)
            self.assertIn({"field":"asset_class","op":"eq","value":"stock"},json.loads(params["filters"]))
            self.assertEqual(call.call_args_list[2].args[2]["offset"],1)
    def test_tickerdb_snapshot_cached(self):
        with tempfile.TemporaryDirectory() as d, patch.dict("os.environ",{"DATA_DIR":d}):
            db=database()
            with patch("stock_bull_flag_paper.scan_rows",return_value=[{"ticker":"AAPL"}]) as call:
                self.assertEqual(tickerdb_snapshot(db,"2026-12-03"),tickerdb_snapshot(db,"2026-12-03"))
                call.assert_called_once()
            db.close()
    def test_tickerdb_only_step_does_not_call_binance(self):
        from datetime import datetime, timezone
        from types import SimpleNamespace
        from stock_bull_flag_paper import step, NY
        day = datetime(2026,12,4,7,tzinfo=NY)
        today_cal = SimpleNamespace(empty=False, iloc=[{"market_open":datetime(2026,12,4,14,30,tzinfo=timezone.utc)}])
        prev_cal = SimpleNamespace(index=[datetime(2026,12,3)])
        with tempfile.TemporaryDirectory() as d, patch.dict("os.environ",{"DATA_DIR":d,"STOCK_BULL_FLAG_TICKERDB_ONLY":"1"}), \
             patch("stock_bull_flag_paper.session_schedule",side_effect=[today_cal,prev_cal]), \
             patch("stock_bull_flag_paper.scan_rows",return_value=[{"ticker":"AAPL"}]), \
             patch("stock_bull_flag_paper.binance_symbols") as binance, patch("stock_bull_flag_paper.sheet"):
            step(day)
            binance.assert_not_called()
            db=database()
            self.assertEqual(db.execute("SELECT COUNT(*) FROM paper").fetchone()[0],0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM scans").fetchone()[0],0)
            db.close()
    def test_normal_mode_matches_and_records_four_entries(self):
        from datetime import datetime, timezone
        from types import SimpleNamespace
        from stock_bull_flag_paper import step, NY
        now = datetime(2026,12,4,7,tzinfo=NY)
        today = SimpleNamespace(empty=False, iloc=[{"market_open":datetime(2026,12,4,14,30,tzinfo=timezone.utc)}])
        prev = SimpleNamespace(index=[datetime(2026,12,3)])
        rows = [dict(ticker="AAPL",asset_class="stock",pattern_bull_flag_state="mature",
                     pattern_bull_flag_breakout=False,support_level_price=100,resistance_level_price=120)]
        with tempfile.TemporaryDirectory() as d, patch.dict("os.environ",{"DATA_DIR":d,"STOCK_BULL_FLAG_TICKERDB_ONLY":"0"}), \
             patch("stock_bull_flag_paper.session_schedule",side_effect=[today,prev]), \
             patch("stock_bull_flag_paper.scan_rows",return_value=rows), \
             patch("stock_bull_flag_paper.binance_symbols",return_value={"AAPL"}) as binance, patch("stock_bull_flag_paper.sheet"):
            step(now)
            binance.assert_called_once()
            db=database()
            self.assertEqual(db.execute("SELECT COUNT(*) FROM paper").fetchone()[0],4)
            self.assertEqual(db.execute("SELECT matched FROM scans").fetchone()[0],1)
            db.close()
    def test_test_only_defaults(self):
        with patch.dict("os.environ",{},clear=True): self.assertFalse(tickerdb_only())
        with patch.dict("os.environ",{"STOCK_BULL_FLAG_TICKERDB_ONLY":"1"}): self.assertTrue(tickerdb_only())
    def test_invalid(self):
        with self.assertRaises(ValueError): levels(100,99)

if __name__ == "__main__": unittest.main()

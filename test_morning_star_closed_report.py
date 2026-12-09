import unittest
from unittest.mock import patch
from decimal import Decimal
import sys
import types

import bull_pattern_entry_policy as policy
from closed_trades_report import build_rows, merge_history, HEADERS, record_untracked_profit_close


class MorningStarTests(unittest.TestCase):
    def setUp(self):
        self.now = 1800000000
        self.record = policy.morning_candidate("a"*24, "BTCUSDT", "1h",
                                               "Morning Star", self.now, self.now-3600)
        self.stub = types.ModuleType("crash_policy")
        self.stub.supported_symbol = lambda s: s == "BTCUSDT"

    def test_confirmed_1h_and_fresh_only(self):
        with patch.dict(sys.modules, {"crash_policy": self.stub}):
            self.assertEqual(policy.fraction(self.record, self.now), Decimal("1"))
            for changes in ({"tf": "15m"}, {"pattern": "Hammer"}, {"initial_status": "forming"},
                            {"anchor_at": self.now-4501}, {"created_at": self.now-121}):
                self.assertIsNone(policy.fraction(dict(self.record, **changes), self.now))

    def test_disabled_never_calls_submitter(self):
        calls = []
        with patch.object(policy, "MORNING_STAR_REAL_TRADING_ENABLED", 0):
            with patch.object(policy, "_SUBMITTER", lambda rec: calls.append(rec)):
                self.assertFalse(policy.offer(self.record, self.now))
        self.assertEqual(calls, [])

    def test_bull_switch_independent(self):
        bull = policy.new_candidate("a"*32, "BTCUSDT", "bull-flag", "15m", "near", .8, self.now)
        with patch.object(policy, "BULL_REAL_TRADING_ENABLED", 1), patch.object(policy, "MORNING_STAR_REAL_TRADING_ENABLED", 0):
            self.assertTrue(policy.strategy_enabled(bull))
            self.assertFalse(policy.strategy_enabled(self.record))
            with patch.dict(sys.modules, {"crash_policy": self.stub}):
                self.assertEqual(policy.fraction(bull, self.now), Decimal("1"))


class ClosedReportTests(unittest.TestCase):
    def test_tp_fixed_external_and_unfilled(self):
        base = dict(symbol="BTCUSDT", filled_qty="1", entry_filled_at=1800000000,
                    risk_tp_pct="0.01", tp="101", entry_avg_price="100",
                    strategy=policy.MORNING_STAR_STRATEGY, initial_status="confirmed")
        orders = {
            "tp": dict(base, phase="DONE", tp_filled_at=1800007200, tp_avg_price="101"),
            "fixed": dict(base, phase="CLOSED_EXTERNALLY", flat_confirmed_at=1800003600,
                          close_verification="PROFIT_ONE_SHOT_LIVE_FLAT"),
            "external": dict(base, phase="CLOSED_EXTERNALLY", close_verification="LIVE_POSITION_ZERO_NO_OPEN_ORDERS"),
            "open": dict(base, phase="PROTECTED"),
            "unknown_tp": dict(base, phase="TP_UNKNOWN"),
            "pending": dict(base, phase="ENTRY_UNKNOWN", filled_qty="0"),
            "none": dict(base, phase="NO_FILL"),
            "unfilled": dict(base, phase="CLOSED_EXTERNALLY", filled_qty="0"),
        }
        rows = build_rows(orders)
        self.assertEqual(rows[0], HEADERS)
        by_id = {r[0]: dict(zip(HEADERS, r)) for r in rows[1:]}
        self.assertEqual(set(by_id), {"tp", "fixed", "external", "open", "unknown_tp"})
        self.assertEqual(by_id["tp"]["TP süresi (saat)"], 2)
        self.assertEqual(by_id["tp"]["TP hedef %"], 1)
        self.assertEqual(by_id["tp"]["Strateji"], "Morning Star")
        self.assertEqual(by_id["fixed"]["Kapanış süresi (saat)"], 1)
        self.assertEqual(by_id["fixed"]["TP süresi (saat)"], "")
        self.assertIn("Sabit kâr", by_id["fixed"]["Kapanış nedeni"])
        self.assertEqual(by_id["external"]["Kapanış süresi (saat)"], "")
        self.assertEqual(by_id["open"]["İşlem durumu"], "AÇIK - TP aktif")
        self.assertEqual(by_id["unknown_tp"]["İşlem durumu"], "AÇIK - TP doğrulanmadı")
        self.assertEqual(by_id["open"]["Kapanış (Paris)"], "")
        self.assertEqual(by_id["tp"]["İşlem durumu"], "KAPANDI - TP")

    def test_existing_rows_migrate_and_update_without_duplicates(self):
        base = dict(symbol="BTCUSDT", filled_qty="1", entry_filled_at=1800000000)
        old = build_rows({"old": dict(base, phase="DONE"), "same": dict(base, phase="PROTECTED")})
        legacy = [HEADERS[:-1], old[2][:-1] if old[2][0] == "old" else old[1][:-1]]
        current = build_rows({"same": dict(base, phase="DONE", tp_filled_at=1800003600)})
        merged = merge_history(current, legacy)
        self.assertEqual({row[0]: row[-1] for row in merged[1:]}, {"old": "KAPANDI - TP", "same": "KAPANDI - TP"})
        merged = merge_history(build_rows({"same": dict(base, phase="DONE")}), old)
        self.assertEqual(sum(row[0] == "same" for row in merged[1:]), 1)
        missing = merge_history(build_rows({}), old)
        self.assertEqual({row[0]: row[-1] for row in missing[1:]}["same"], "BİLİNMİYOR - kayıt yok")


    def test_reconciled_fill_without_qty_is_reported(self):
        base = dict(symbol="BTCUSDT", phase="CLOSED_EXTERNALLY", flat_confirmed_at=1800003600)
        rows = build_rows({
            "filled": dict(base, entry_reconcile_proof="LIVE_FLAT_AFTER_FILL"),
            "absent": dict(base, entry_reconcile_proof="ORDER_NOT_FOUND_FLAT"),
            "zero": dict(base, filled_qty="0", entry_reconcile_proof="LIVE_FLAT_AFTER_FILL"),
        })
        self.assertEqual([row[0] for row in rows[1:]], ["filled"])
        self.assertEqual(rows[1][15], "LIVE_FLAT_AFTER_FILL")

    def test_untracked_profit_flat_is_durable_and_not_duplicated(self):
        cycle = {"cycle_id": "1800000000000"}
        snap = {"symbol": "BTCUSDT", "position_side": "LONG"}
        state = {"orders": {}}
        record_untracked_profit_close(state, cycle, snap, 1800003600)
        record_untracked_profit_close(state, cycle, snap, 1800003700)
        rows = build_rows(state["orders"], state["profit_report_closures"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][2], "Strateji doğrulanmadı")
        self.assertEqual(rows[1][10], "")
        self.assertEqual(rows[1][17], "KAPANDI")
        tracked = {"orders": {"buy": dict(symbol="BTCUSDT", position_side="LONG",
                   phase="CLOSED_EXTERNALLY", filled_qty="1", flat_confirmed_at=1800003600)}}
        record_untracked_profit_close(tracked, cycle, snap, 1800003600)
        self.assertNotIn("profit_report_closures", tracked)

    def test_blank_and_padded_sheet_header(self):
        for blank in ([], [[]], [[""]], [["", ""], ["", ""]]):
            self.assertEqual(merge_history(build_rows({}), blank), [HEADERS])
        self.assertEqual(merge_history(build_rows({}), [HEADERS[:-1] + ["", ""]]), [HEADERS])
        with self.assertRaisesRegex(ValueError, "CLOSED_REPORT_HEADER_MISMATCH"):
            merge_history(build_rows({}), [[""], ["unexpected existing record"]])

if __name__ == "__main__":
    unittest.main()

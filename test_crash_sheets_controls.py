"""Regression tests: spreadsheet is never an implicit live-trading instruction."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from decimal import Decimal

import crash_sheets_controls as ctrl


class FakeExecutor:
    def __init__(self):
        self.enabled = Mock()
        self.enabled.is_set.return_value = False
        self.state = {"paused": True}
        self.max_daily = 20
        self.position_usdt = Decimal("500")
        self.max_symbols = 20
        self.max_open_positions = 10
        self.max_pending_entries = 15
        self.manual_tp_enabled = False
        self.auto_size_enabled = False
        self.calls = []

    def _auto_sizing_on(self):
        return self.auto_size_enabled

    def request_control(self, action):
        self.calls.append(action)
        if action == "auto_size_on":
            self.auto_size_enabled = True
        elif action == "auto_size_off":
            self.auto_size_enabled = False
        elif action == "on":
            self.enabled.is_set.return_value = True
            self.state["paused"] = False
        elif action == "off":
            self.enabled.is_set.return_value = False
            self.state["paused"] = True
        elif action.startswith("profit_target:"):
            self.profit_lock.cycle_status.return_value["target"] = action.split(":", 1)[1]
        elif action.startswith("profit_pct:"):
            self.profit_lock.cycle_status.return_value["pct"] = action.split(":", 1)[1]
        else:
            key, value = action.split(":")
            attribute = {"limit":"max_daily", "amount":"position_usdt",
                         "symbols":"max_symbols", "open_limit":"max_open_positions",
                         "pending_limit":"max_pending_entries"}[key]
            setattr(self, attribute, Decimal(value) if key == "amount" else int(Decimal(value)))
        return "✅ Done"


class PanelTests(unittest.TestCase):
    def test_live_target_panel_never_reads_obsolete_paper_1193(self):
        executor = FakeExecutor()
        executor.profit_lock = Mock()
        executor.profit_lock.cycle_status.return_value = {
            "enabled": True, "target": "1196.85", "pct": "1",
            "phase": "WAIT_TARGET", "completed_cycles": 1,
            "last_completed_target": "1185"}
        values = {row[0]: row[1] for row in ctrl.paper_target_rows(executor)}
        self.assertEqual(values["Takip edilen hedef"], "1196.85 USDT")
        self.assertEqual(values["Tamamlanan dongu"], 1)
        self.assertEqual(values["Bir sonraki hedef artis orani"], "%1")

    def test_live_target_change_requires_explicit_risk_approval(self):
        executor = FakeExecutor()
        executor.profit_lock = Mock()
        executor.profit_lock.cycle_status.return_value = {
            "enabled": True, "target": "1200", "pct": "1",
            "phase": "WAIT_TARGET", "completed_cycles": 0}
        with self.assertRaisesRegex(ValueError, "RISK ONAY"):
            ctrl._apply("PROFIT_TARGET", "1200", "UYGULA", executor)
        self.assertTrue(ctrl._apply("PROFIT_TARGET", "1200", "RISK ONAY", executor)[0])
        self.assertEqual(executor.calls[-1], "profit_target:1200")

    def test_live_percent_change_has_approval_and_persisted_readback(self):
        executor = FakeExecutor()
        executor.profit_lock = Mock()
        executor.profit_lock.cycle_status.return_value = {
            "enabled": True, "target": "1185", "pct": "1.5",
            "phase": "WAIT_TARGET", "completed_cycles": 0}
        self.assertTrue(ctrl._apply("PROFIT_PCT", "1,5", "UYGULA", executor)[0])
        self.assertEqual(executor.calls[-1], "profit_pct:1.5")

    def test_first_paris_day_has_no_fabricated_fixed_target(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "DATA_DIR": directory, "DAILY_PROFIT_PAPER_TARGET_PCT": "5"}):
            root = Path(directory)
            (root / "daily_profit_lock_paper_settings.json").write_text(
                json.dumps({"enabled": True, "target_pct": "7"}), encoding="utf8")
            (root / "daily_profit_lock_paper.json").write_text(json.dumps({
                "mode": "PAPER_ONLY", "all_time_peak": "1040",
                "last_equity": "990", "target": None,
                "sampled_at": "2026-11-12T20:00:00+00:00",
            }), encoding="utf8")
            values = {row[0]: row[1] for row in ctrl.paper_target_rows()}
            self.assertEqual(values["Bugunun sabit hedefi"], "ILK 00:00 BEKLENIYOR")
            self.assertEqual(values["Hedefe kalan"], "—")
            self.assertEqual(values["Yarinin tahmini hedefi"], "1,112.80 USDT")

    def test_separate_readonly_target_rows_never_touch_user_confirmation(self):
        tab = SimpleNamespace(id=7, title="Bot Status", col_count=9,
                              get=Mock(return_value=[list(ctrl.HEADER)] +
                                  [[label, "old", "", description, "", ""] for
                                   _,label,description,_ in ctrl.ROWS]))
        sheet = SimpleNamespace(batch_update=Mock(), values_batch_update=Mock())
        with patch.object(ctrl, "_values", return_value={}), patch.object(
                ctrl, "paper_target_rows", return_value=[["Title", "Amount", "Explanation"]]):
            ctrl.sync_panel(sheet, tab, FakeExecutor())
        ranges = {record["range"] for record in sheet.values_batch_update.call_args.args[0]["data"]}
        self.assertIn("'Bot Status'!D17:E17", ranges)
        self.assertIn("'Bot Status'!G17:G17", ranges)
        self.assertFalse(any("F17" in r or "I17" in r for r in ranges))

    def test_first_sync_discards_stale_approvals_without_executing(self):
        tab = SimpleNamespace(id=7, title="Bot Status", col_count=2,
                              get=Mock(return_value=[]))
        sheet = SimpleNamespace(batch_update=Mock(), values_batch_update=Mock())
        with patch.object(ctrl, "_values", return_value={}), patch.object(ctrl, "_apply") as apply:
            result = ctrl.sync_panel(sheet, tab, FakeExecutor())
        self.assertEqual(result, 0)
        apply.assert_not_called()
        ranges = [d["range"] for d in sheet.values_batch_update.call_args.args[0]["data"]]
        self.assertIn(f"'Bot Status'!F2:F{ctrl.COUNT}", ranges)
        self.assertIn(f"'Bot Status'!I2:I{ctrl.COUNT}", ranges)
        self.assertIn("'Bot Status'!F1", ranges)
        self.assertIn("'Bot Status'!I1", ranges)
        self.assertFalse(any("A1" in r or "B1" in r for r in ranges))

    def test_existing_panel_only_processes_approved_change(self):
        cells = [list(ctrl.HEADER)] + [[label, "old", "", description, "", ""]
                     for _, label, description, _ in ctrl.ROWS]
        # One desired value without confirmation must not run.
        cells[3][2] = "7"
        cells[4][2] = "15"
        cells[4][5] = "UYGULA"
        tab = SimpleNamespace(id=7, title="Bot Status", col_count=9,
                              get=Mock(return_value=cells))
        sheet = SimpleNamespace(batch_update=Mock(), values_batch_update=Mock())
        executor = FakeExecutor()
        with patch.object(ctrl, "_values", return_value={}):
            applied = ctrl.sync_panel(sheet, tab, executor)
        self.assertEqual(applied, 1)
        self.assertEqual(executor.calls, ["limit:15"])
        data = sheet.values_batch_update.call_args.args[0]["data"]
        cleared = {d["range"] for d in data}
        self.assertIn("'Bot Status'!I5", cleared)
        self.assertIn("'Bot Status'!F5", cleared)
        self.assertNotIn("'Bot Status'!F4", cleared)
        self.assertNotIn("'Bot Status'!I4", cleared)

    def test_sheets_amount_is_read_only_even_with_approval(self):
        executor = FakeExecutor()
        self.assertFalse(next(editable for key, _, _, editable in ctrl.ROWS
                              if key == 'AMOUNT'))
        for approval in ('UYGULA', 'RISK ONAY'):
            with self.assertRaisesRegex(ValueError, 'sadece okunur'):
                ctrl._apply('AMOUNT', '900', approval, executor)
        self.assertEqual(executor.calls, [])

    def test_lowering_risk_only_needs_normal_confirmation(self):
        executor = FakeExecutor()
        self.assertTrue(ctrl._apply("OPEN", "5", "UYGULA", executor)[0])
        self.assertEqual(executor.max_open_positions, 5)

    def test_live_on_requires_two_guards_and_existing_queue(self):
        executor = FakeExecutor()
        with patch.dict(os.environ, {"CRASH_SHEETS_ALLOW_LIVE_ON": "0"}):
            with self.assertRaisesRegex(ValueError, "CANLI ONAY"):
                ctrl._apply("LIVE", "AÇIK", "UYGULA", executor)
            with self.assertRaisesRegex(ValueError, "Render"):
                ctrl._apply("LIVE", "AÇIK", "CANLI ONAY", executor)
        self.assertEqual(executor.calls, [])
        with patch.dict(os.environ, {"CRASH_SHEETS_ALLOW_LIVE_ON": "1"}):
            self.assertTrue(ctrl._apply("LIVE", "AÇIK", "CANLI ONAY", executor)[0])
        self.assertEqual(executor.calls, ["on"])
        self.assertTrue(ctrl._apply("LIVE", "KAPALI", "UYGULA", executor)[0])
        self.assertEqual(executor.calls, ["on", "off"])

    def test_sheets_auto_size_cannot_be_changed(self):
        executor = FakeExecutor()
        self.assertFalse(next(editable for key, _, _, editable in ctrl.ROWS
                              if key == 'AUTO_SIZE'))
        for value in ('AÇIK', 'KAPALI'):
            with self.assertRaisesRegex(ValueError, 'sadece okunur'):
                ctrl._apply('AUTO_SIZE', value, 'UYGULA', executor)
        self.assertEqual(executor.calls, [])

    def test_bad_numbers_and_uneditable_counter(self):
        executor = FakeExecutor()
        for invalid in ("NaN", "Infinity", "51", "-1", "1.5", "=1+5"):
            with self.assertRaises(ValueError):
                ctrl._apply("DAILY", invalid, "RISK ONAY", executor)
        with self.assertRaisesRegex(ValueError, "sadece okunur"):
            ctrl._apply("COUNTER", "0", "UYGULA", executor)
        self.assertEqual(executor.calls, [])

    def test_no_executor_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "bulunamadi"):
            ctrl._apply("LIVE", "KAPALI", "UYGULA", None)

    def test_paper_target_updates_persisted_settings_only(self):
        settings = {"enabled": True, "target_pct": "5"}
        def control(action):
            if action.startswith("paper_target:"):
                settings["target_pct"] = action.split(":")[1]
        import sys
        fake = SimpleNamespace(control=control, load_settings=lambda: settings)
        with patch.dict(sys.modules, {"daily_profit_lock_paper": fake}):
            self.assertTrue(ctrl._apply("TARGET", "7,5%", "UYGULA", None)[0])
        self.assertEqual(settings["target_pct"], "7.5")


if __name__ == "__main__":
    unittest.main()

import json
import os
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from closed_trades_report import HEADERS, build_rows
from trade_report_events import TradeReportPublisher, plan_changes, publish_changes


def order(phase="PROTECTED", **kw):
    return dict(symbol="BTCUSDT", filled_qty="1", entry_filled_at=1800000000,
                phase=phase, **kw)


class TradeReportEventTests(unittest.TestCase):
    def test_existing_row_stable_new_append_close_update(self):
        old = build_rows({"first": order(), "second": order("DONE")})
        current = build_rows({"first": order("DONE", tp_filled_at=1800003600),
                              "second": order("DONE"), "new": order()})
        first_row = next(i for i, row in enumerate(old, 1) if row[0] == "first")
        changes = plan_changes(current, old)
        self.assertEqual([(i, row[0]) for i, row in changes],
                         [(first_row, "first"), (len(old)+1, "new")])
        self.assertEqual(changes[0][1][-1], "KAPANDI - TP")
        self.assertEqual(plan_changes(old, old), [])

    def test_initial_and_history(self):
        current = build_rows({"new": order()})
        self.assertEqual(len(plan_changes(current, [[]])), 2)
        old = build_rows({"old": order("DONE")})
        changes = plan_changes(current, old)
        self.assertEqual([(i, row[0]) for i, row in changes], [(3, "new")])

    def test_no_google_when_unrelated_save_or_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "state.json")
            def save(orders, extra=0):
                with open(path+".tmp", "w") as f:
                    json.dump({"orders": orders, "extra": extra}, f)
                os.replace(path+".tmp", path)
            save({"a": order()})
            p = TradeReportPublisher(types.SimpleNamespace(path=path), None, lambda msg: None)
            with patch("trade_report_events.publish_changes", return_value=1) as publish:
                p.check()
                p.check()
                save({"a": order()}, 1)
                p.check()
                self.assertEqual(publish.call_count, 1)
                save({"a": order("DONE", tp_filled_at=1800003600)})
                p.check()
                self.assertEqual(publish.call_count, 2)

    def test_sheets_writes_only_targeted_rows(self):
        old = build_rows({"first": order(), "second": order("DONE")})
        current = build_rows({"first": order("DONE", tp_filled_at=1800003600),
                              "second": order("DONE"), "new": order()})
        tab = Mock(title="Kapanan İşlemler", row_count=100, col_count=18)
        tab.get_all_values.return_value = old
        sheet = Mock()
        sheet.worksheets.return_value = [tab]
        client = Mock()
        client.open_by_key.return_value = sheet
        creds = lambda: (client, "test")
        self.assertEqual(publish_changes(creds, old), 0)
        sheet.values_batch_update.assert_not_called()
        self.assertEqual(publish_changes(creds, current), 2)
        payload = sheet.values_batch_update.call_args.args[0]
        first_row = next(i for i, row in enumerate(old, 1) if row[0] == "first")
        self.assertEqual([x["range"] for x in payload["data"]],
                         [f"'Kapanan İşlemler'!A{first_row}:R{first_row}",
                          "'Kapanan İşlemler'!A4:R4"])

    def test_failed_write_retries(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "state.json")
            with open(path, "w") as f:
                json.dump({"orders": {"a": order()}}, f)
            p = TradeReportPublisher(types.SimpleNamespace(path=path), None, lambda msg: None)
            with patch("trade_report_events.publish_changes", side_effect=[RuntimeError(), 1]) as publish:
                p.check()
                p.check()
                self.assertEqual(publish.call_count, 1)
                p.retry_after = 0
                p.check()
                self.assertEqual(publish.call_count, 2)

if __name__ == "__main__":
    unittest.main()

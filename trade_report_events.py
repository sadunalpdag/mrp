"""Independent reporting-only ledger watcher; no Binance or executor mutations."""
import os
import threading
import time

from closed_trades_report import HEADERS, TITLE, merge_history, report

POLL_SECONDS = 2
RETRY_SECONDS = 30


def row_width(row):
    return list(row[:len(HEADERS)]) + [""] * max(0, len(HEADERS) - len(row))


def plan_changes(current, old):
    """Preserve existing row numbers; only write changed rows and append new IDs."""
    desired = merge_history([list(row) for row in current], old)
    by_id = {row[0]: row for row in desired[1:]}
    updates = []
    if not old or row_width(old[0]) != HEADERS:
        updates.append((1, HEADERS))
    used = set()
    for pos, existing in enumerate(old[1:], 2):
        if not existing or not existing[0]:
            continue
        sid = existing[0]
        if sid in used:
            raise ValueError("TRADE_REPORT_DUPLICATE_ID")
        used.add(sid)
        row = by_id[sid]
        if row_width(existing) != row:
            updates.append((pos, row))
    next_row = max(2, len(old) + 1)
    for row in desired[1:]:
        if row[0] not in used:
            updates.append((next_row, row))
            next_row += 1
    return updates


def publish_changes(credentials, current):
    client, sheet_id = credentials()
    if not client:
        raise RuntimeError("TRADE_REPORT_CREDENTIALS_UNAVAILABLE")
    sheet = client.open_by_key(sheet_id)
    tab = next((tab for tab in sheet.worksheets() if tab.title == TITLE), None)
    if tab is None:
        tab = sheet.add_worksheet(title=TITLE, rows=max(100, len(current)),
                                  cols=len(HEADERS))
    # Unformatted numeric values avoid locale-dependent comparison (e.g. 0,5).
    old = tab.get_all_values(value_render_option="UNFORMATTED_VALUE")
    if old and not any(str(v).strip() for row in old for v in row):
        old = []
    updates = plan_changes(current, old)
    if not updates:
        return 0
    required_rows = max(pos for pos, _ in updates)
    if tab.row_count < required_rows or tab.col_count < len(HEADERS):
        tab.resize(rows=max(tab.row_count, required_rows, 100),
                   cols=max(tab.col_count, len(HEADERS)))
    sheet.values_batch_update({"valueInputOption": "RAW", "data": [
        {"range": "'" + TITLE + "'!A" + str(pos) + ":R" + str(pos), "values": [row]}
        for pos, row in updates
    ]})
    return len(updates)


class TradeReportPublisher:
    def __init__(self, executor, credentials, logger):
        self.executor = executor
        self.credentials = credentials
        self.logger = logger
        self.last_signature = None
        self.last_rows = None
        self.retry_after = 0.0

    def check(self):
        if time.monotonic() < self.retry_after:
            return
        try:
            st = os.stat(self.executor.path)
            signature = (st.st_ino, st.st_mtime_ns, st.st_size)
            if signature == self.last_signature:
                return
            rows = report(self.executor)
            if rows is None:
                return
            # Ledger saves for unrelated trading bookkeeping never call Sheets.
            if rows != self.last_rows:
                first_sync = self.last_rows is None
                changed = publish_changes(self.credentials, rows)
                self.last_rows = rows
                if changed or first_sync:
                    self.logger(f"[TRADE REPORT SHEETS] changed_rows={changed}; initial={int(first_sync)}")
            self.last_signature = signature
        except FileNotFoundError:
            # No ledger yet; wait for its first atomic save.
            self.retry_after = time.monotonic() + POLL_SECONDS
        except Exception as exc:
            self.retry_after = time.monotonic() + RETRY_SECONDS
            code = str(exc)
            self.logger("[TRADE REPORT SHEETS] retry: " + (
                code if code in ("CLOSED_REPORT_HEADER_MISMATCH", "CLOSED_REPORT_INVALID_ORDERS",
                                 "TRADE_REPORT_DUPLICATE_ID") else type(exc).__name__))

    def start(self):
        def worker():
            while True:
                self.check()
                time.sleep(POLL_SECONDS)
        threading.Thread(target=worker, daemon=True, name="trade-report-events").start()

"""Owner-managed Google Sheets Bot Status controls for the Crash Bounce worker.

Only the existing EMA Filter "Bot Status" worksheet is used. A:B remains the
read-only dashboard; D:I is an explicit-approval settings panel. No trading
orders are placed here. All real configuration changes are delegated to the
existing serialized NightExecutor control queue.
"""
import os
from decimal import Decimal, InvalidOperation

HEADER = ["AYAR", "MEVCUT", "YENI DEGER", "ACIKLAMA", "SONUC", "ONAY"]
ROWS = [
    ("LIVE", "Gercek otomatik alis", "AÇIK/KAPALI. Acmak icin CANLI ONAY; kapatmak icin UYGULA.", True),
    ("PAPER", "Sanal gunluk kar takibi", "AÇIK/KAPALI. Emir olusturmaz; yalniz gozlem.", True),
    ("TARGET", "Gunluk kar hedefi (%)", "0,5-20. Yeni oran ertesi Paris gunu uygulanir. SANAL.", True),
    ("DAILY", "Gunluk yeni giris limiti", "1-50. Artirmak icin RISK ONAY; azaltmak icin UYGULA.", True),
    ("AMOUNT", "Pozisyon USDT", "GUNLUK: dunun kapanis sermayesi / 3, yukari yuvarlama. Telegram gun ici degistirebilir; Sheets salt okunur.", False),
    ("SYMBOLS", "Eszamanli sembol limiti", "1-50. Acik + bekleyen kapasitesi. Artis: RISK ONAY.", True),
    ("OPEN", "Acik pozisyon limiti", "1-50. Yeni alislari sinirlar; mevcut isleme dokunmaz.", True),
    ("PENDING", "Bekleyen alis limiti", "1-50. Artis: RISK ONAY; dusus: UYGULA.", True),
    ("COUNTER", "Bugunku kullanilan giris", "Sadece bilgi; sayac sifirlama guvenlik icin kilitli.", False),
    ("MANUAL_TP", "Elle acilan pozisyona TP", "Yalniz Render baslangic ayari; bu panelden degismez.", False),
    ("LEVERAGE", "Kaldirac", "10x, kodda sabit. Bu panelden degismez.", False),
    ("REAL_PROFIT", "Gercek sabit kar LIMIT kapanisi", "Aktif canli dongu; tetiklenince yalniz LIMIT. Yeni alis diger coinlerde devam.", False),
    ("AUTO_SIZE", "Sermayeye gore gunluk pozisyon tutari",
     "Render uzerinden yonetilir; Paris gece yarisi dunun kapanis sermayesi / 3. Yalniz yeni alis.", False),
    ("PROFIT_TARGET", "CANLI sabit kar hedefi (USDT)",
     "100-10000000 USDT. Yalniz WAIT_TARGET iken; onay: RISK ONAY.", True),
    ("PROFIT_PCT", "CANLI sonraki hedef artis (%)",
     "0,5-20. Yalniz tamamlanan LIMIT kapanistan sonra bir sonraki hedefte; onay: UYGULA.", True),
    ("PROFIT_PHASE", "CANLI kar dongusu durumu",
     "Sadece bilgi: bekleme / kapanis / onaylanan dongu sayisi.", False),
]
COUNT = len(ROWS) + 1
KINDS = {"DAILY": ("limit", "max_daily", 50),
         "AMOUNT": ("amount", "position_usdt", 1000),
         "SYMBOLS": ("symbols", "max_symbols", 50),
         "OPEN": ("open_limit", "max_open_positions", 50),
         "PENDING": ("pending_limit", "max_pending_entries", 50)}


def paper_target_rows(executor=None):
    """Read-only LIVE cycle metrics; do not show obsolete paper target 1193.

    No Binance calls. The target and status are sourced exclusively from
    persisted real profit-lock state and never update orders.
    """
    header = [["CANLI SABIT KAR DONGUSU", "DEGER", "ACIKLAMA"]]
    if executor is None or not hasattr(executor, "profit_lock"):
        return header + [["Durum", "MODUL YOK", "Gercek islem izleyicisi bekleniyor"]]
    s = executor.profit_lock.cycle_status()
    return header + [
        ["Mod", "TEKRARLI" if s["enabled"] else "KAPALI", "Canli tekrarli hedef izleyici"],
        ["Takip edilen hedef", str(s["target"]) + " USDT", "Binance Futures duzeltilmis ozsermaye"],
        ["Son tamamlanan hedef", (
            str(s["last_completed_target"]) + " USDT"
            if s["last_completed_target"] else "—"), "Yalniz Binance kapanis dogrulaninca"],
        ["Tamamlanan dongu", s["completed_cycles"], "Bot yeniden baslatilinca korunur"],
        ["Dongu asamasi", s["phase"], "WAIT_TARGET / CLOSING / WATCH_EXITS"],
        ["Bir sonraki hedef artis orani", "%" + s["pct"], "Tamamlanan her donguden sonra"],
    ]


def _mode(raw):
    value = str(raw).strip().upper()
    if value in ("AÇIK", "ACIK", "ON", "1"):
        return True
    if value in ("KAPALI", "OFF", "0"):
        return False
    raise ValueError("AÇIK veya KAPALI yazin")


def _decimal(raw, minimum, maximum, integer=False):
    value = str(raw).strip().replace(",", ".").removesuffix("%").strip()
    try:
        number = Decimal(value)
        if (not number.is_finite() or not Decimal(str(minimum)) <= number <= Decimal(str(maximum))
                or (integer and number != number.to_integral_value())):
            raise ValueError
    except (ValueError, InvalidOperation):
        raise ValueError(f"Aralik {minimum}-{maximum}" + (" (tam sayi)" if integer else "")) from None
    return number


def _values(executor):
    from daily_profit_lock_paper import load_settings
    settings = load_settings()
    result = {
        "PAPER": "AÇIK" if settings["enabled"] and os.getenv("DAILY_PROFIT_PAPER_ENABLED", "0") == "1" else "KAPALI",
        "TARGET": str(settings["target_pct"]),
        "LEVERAGE": "10x", "REAL_PROFIT": "CANLI LIMIT KAPANIS",
    }
    if executor is None:
        result.update({key: "MODUL YOK" for key in
                       ("LIVE", "DAILY", "AMOUNT", "SYMBOLS", "OPEN", "PENDING", "COUNTER", "MANUAL_TP", "AUTO_SIZE", "PROFIT_TARGET", "PROFIT_PCT", "PROFIT_PHASE")})
    else:
        if hasattr(executor, "profit_lock"):
            cycle = executor.profit_lock.cycle_status()
            result.update({
                "PROFIT_TARGET": str(cycle["target"]),
                "PROFIT_PCT": str(cycle["pct"]),
                "PROFIT_PHASE": str(cycle["phase"]) + " | bitti=" +
                                str(cycle["completed_cycles"]),
            })
        result.update({
            "AUTO_SIZE": "AÇIK" if executor._auto_sizing_on() else "KAPALI",
            "LIVE": "AÇIK" if executor.enabled.is_set() else "KAPALI",
            "DAILY": str(executor.max_daily),
            "AMOUNT": str(executor.position_usdt),
            "SYMBOLS": str(executor.max_symbols),
            "OPEN": str(executor.max_open_positions),
            "PENDING": str(executor.max_pending_entries),
            "COUNTER": str(executor.daily_count()),
            "MANUAL_TP": "AÇIK" if executor.manual_tp_enabled else "KAPALI",
        })
    return result


def _apply(key, raw, approval, executor):
    """Return (success, result). Requires explicit confirmation per request."""
    text = str(approval).strip().upper()
    if key in ("AMOUNT", "AUTO_SIZE"):
        raise ValueError("Bu ayar sadece okunur; Render sermaye / 3 kuralini yonetir")
    if key in ("PROFIT_TARGET", "PROFIT_PCT"):
        if executor is None or not hasattr(executor, "profit_lock"):
            raise ValueError("Canli sabit kar modulu bulunamadi")
        if text != ("RISK ONAY" if key == "PROFIT_TARGET" else "UYGULA"):
            raise ValueError("I sutununa " + (
                "RISK ONAY" if key == "PROFIT_TARGET" else "UYGULA") + " yazin")
        value = _decimal(raw, 100, 10000000) if key == "PROFIT_TARGET" else _decimal(raw, "0.5", 20)
        action = ("profit_target:" if key == "PROFIT_TARGET" else "profit_pct:") + str(value)
        response = executor.request_control(action)
        if not str(response).startswith("✅"):
            return False, "⚠️ " + str(response)[:90]
        snapshot = executor.profit_lock.cycle_status()
        field = "target" if key == "PROFIT_TARGET" else "pct"
        if Decimal(str(snapshot[field])) != value:
            return False, "⚠️ Degisiklik henuz dogrulanamadi"
        return True, "✅ " + str(value) + (
            " USDT hedef kaydedildi" if key == "PROFIT_TARGET" else "% sonraki hedefe uygulanacak")
    if key in ("LIVE", "PAPER"):
        on = _mode(raw)
        expected = ("CANLI ONAY" if on else "UYGULA") if key == "LIVE" else "UYGULA"
        if text != expected:
            raise ValueError("I sutununa " + expected + " yazin")
        if key == "PAPER":
            if on and os.getenv("DAILY_PROFIT_PAPER_ENABLED", "0") != "1":
                raise ValueError("Sanal izleyici Render'da kapali")
            from daily_profit_lock_paper import control, load_settings
            control("paper_on" if on else "paper_off")
            if load_settings()["enabled"] != on:
                raise ValueError("Sanal takip dogrulanamadi")
            return True, "✅ SANAL takip " + ("acildi" if on else "kapatildi")
        if executor is None:
            raise ValueError("Gercek islem modulu bulunamadi")
        if on and os.getenv("CRASH_SHEETS_ALLOW_LIVE_ON", "0") != "1":
            raise ValueError("Canli acilis Render yetkisi kapali")
        if bool(executor.enabled.is_set()) == on and (on or bool(executor.state.get("paused"))):
            return True, "✅ Zaten " + ("acik" if on else "kapali")
        response = executor.request_control("on" if on else "off")
        if bool(executor.enabled.is_set()) == on and (on or bool(executor.state.get("paused"))):
            return True, "✅ Gercek yeni alislar " + ("ACIK" if on else "KAPALI")
        return False, "⚠️ Islem onaylanmadi: " + str(response)[:95]
    if key == "AUTO_SIZE":
        if text != "UYGULA":
            raise ValueError("I sutununa UYGULA yazin")
        if executor is None:
            raise ValueError("Gercek islem modulu bulunamadi")
        on = _mode(raw)
        if on and os.getenv("CRASH_AUTO_POSITION_SIZING_ENABLED", "0") != "1":
            raise ValueError("Render sermaye oranli tutar izni kapali")
        response = executor.request_control("auto_size_on" if on else "auto_size_off")
        if bool(executor._auto_sizing_on()) != on:
            return False, "⚠️ Degisim dogrulanamadi: " + str(response)[:95]
        return True, ("✅ Sermaye oranli tutar " + ("AÇIK" if on else "KAPALI")
                      + " | mevcut tutar " + str(executor.position_usdt) + " USDT")
    if key == "TARGET":
        if text != "UYGULA":
            raise ValueError("I sutununa UYGULA yazin")
        pct = _decimal(raw, "0.5", 20)
        from daily_profit_lock_paper import control, load_settings
        control("paper_target:" + str(pct))
        if Decimal(load_settings()["target_pct"]) != pct:
            raise ValueError("Hedef ayari kaydedilemedi")
        return True, "✅ %" + str(pct) + " sonraki Paris gunu"
    if key in KINDS:
        if executor is None:
            raise ValueError("Gercek islem modulu bulunamadi")
        action, attr, limit = KINDS[key]
        value = _decimal(raw, 1, limit, integer=(key != "AMOUNT"))
        old = Decimal(str(getattr(executor, attr)))
        confirm = "RISK ONAY" if value > old else "UYGULA"
        if text != confirm:
            raise ValueError("I sutununa " + confirm + " yazin")
        if old == value:
            return True, "✅ Zaten " + str(value)
        response = executor.request_control(action + ":" + str(value))
        if Decimal(str(getattr(executor, attr))) != value:
            return False, "⚠️ Degisiklik dogrulanamadi: " + str(response)[:90]
        return True, "✅ " + str(value) + " kaydedildi (yeni girisler)"
    raise ValueError("Bu satir sadece okunur")


def _rect(rows, size):
    return [(list(row) + [""] * 6)[:6] for row in list(rows[:size]) + [[]] * max(0, size - len(rows))]


def sync_panel(sheet, tab, executor, logger=None):
    """Read edits BEFORE writing anything; never touch dashboard A:B or signal tab.

    First run builds clean D:I panel and deliberately discards any old/stale
    confirmations. Every later cycle consumes only explicitly approved edits.
    """
    if getattr(tab, "col_count", 0) < 9:
        sheet.batch_update({"requests": [{"updateSheetProperties": {
            "properties": {"sheetId": tab.id, "gridProperties": {"columnCount": 9}},
            "fields": "gridProperties.columnCount"}}]})
    observed = _rect(tab.get(f"D1:I{COUNT}"), COUNT)
    ready = (observed[0] == HEADER and
             all(observed[i + 1][0] == label for i, (_, label, _, _) in enumerate(ROWS)))
    current = _values(executor)
    left, right, clears, applied = [HEADER[:2]], [[HEADER[3], HEADER[4]]], [], 0
    for i, (key, label, description, editable) in enumerate(ROWS, start=2):
        old = observed[i - 1]
        result = old[4] if ready else "Hazir"
        wanted, approval = str(old[2]).strip(), str(old[5]).strip()
        if ready and approval:
            try:
                if not editable:
                    raise ValueError("Bu ayar sadece okunur")
                if not wanted:
                    raise ValueError("Once F sutununa yeni deger yazin")
                success, result = _apply(key, wanted, approval, executor)
                if success:
                    applied += 1
                    current = _values(executor)
            except Exception as error:
                # Do not expose credentials or raw HTTP responses in the sheet.
                result = "⚠️ " + (str(error) if isinstance(error, ValueError) else type(error).__name__)[:100]
                success = False
            # Always disarm the consumed approval; prevents automatic retries,
            # especially if an executor command response was uncertain.
            clears.append((i, success))
        elif ready and wanted:
            result = "⏳ Onay bekleniyor (I sutunu)"
        left.append([label, current.get(key, "—")])
        right.append([description, result])
    prefix = "'" + tab.title.replace("'", "''") + "'!"
    data = [
        {"range": prefix + f"D1:E{COUNT}", "values": left},
        {"range": prefix + f"G1:H{COUNT}", "values": right},
    ]
    if not ready:
        data.extend([
            {"range": prefix + "F1", "values": [[HEADER[2]]]},
            {"range": prefix + "I1", "values": [[HEADER[5]]]},
            {"range": prefix + f"F2:F{COUNT}", "values": [[""] for _ in ROWS]},
            {"range": prefix + f"I2:I{COUNT}", "values": [[""] for _ in ROWS]},
        ])
    else:
        for row, success in clears:
            data.append({"range": prefix + f"I{row}", "values": [[""]]})
            if success:
                data.append({"range": prefix + f"F{row}", "values": [[""]]})
    # Separate read-only target amounts beneath controls; never overwrite F/I.
    target_rows = paper_target_rows(executor)
    # Read-only live-cycle values begin just below editable D:I settings.
    start = COUNT + 1
    data.extend([
        {"range": prefix + f"D{start}:E{start + len(target_rows) - 1}",
         "values": [[row[0], row[1]] for row in target_rows]},
        {"range": prefix + f"G{start}:G{start + len(target_rows) - 1}",
         "values": [[row[2]] for row in target_rows]},
    ])
    sheet.values_batch_update({"valueInputOption": "RAW", "data": data})
    if not ready:
        # Formatting does not change other tabs or any existing A:B status data.
        try:
            sheet.batch_update({"requests": [
                {"repeatCell": {"range": {"sheetId": tab.id, "startRowIndex": 0,
                                          "endRowIndex": 1, "startColumnIndex": 3,
                                          "endColumnIndex": 9},
                 "cell": {"userEnteredFormat": {
                     "backgroundColor": {"red": 0.13, "green": 0.26, "blue": 0.42},
                     "textFormat": {"bold": True, "foregroundColor": {
                         "red": 1, "green": 1, "blue": 1}}}},
                 "fields": "userEnteredFormat.backgroundColor,userEnteredFormat.textFormat"}},
                {"repeatCell": {"range": {"sheetId": tab.id, "startRowIndex": 1,
                                          "endRowIndex": COUNT, "startColumnIndex": 5,
                                          "endColumnIndex": 6},
                 "cell": {"userEnteredFormat": {"backgroundColor": {
                     "red": 0.96, "green": 0.96, "blue": 0.76}}},
                 "fields": "userEnteredFormat.backgroundColor"}},
                {"repeatCell": {"range": {"sheetId": tab.id, "startRowIndex": 1,
                                          "endRowIndex": COUNT, "startColumnIndex": 8,
                                          "endColumnIndex": 9},
                 "cell": {"userEnteredFormat": {"backgroundColor": {
                     "red": 0.96, "green": 0.96, "blue": 0.76}}},
                 "fields": "userEnteredFormat.backgroundColor"}},
            ]})
        except Exception as exc:
            if logger:
                logger("[CRASH SHEETS CONTROL] format skipped: " + type(exc).__name__)
        if logger:
            logger("[CRASH SHEETS CONTROL] settings panel initialized D:I; no commands executed")
    elif logger and (applied or clears):
        logger(f"[CRASH SHEETS CONTROL] applied={applied}; consumed={len(clears)}")
    return applied

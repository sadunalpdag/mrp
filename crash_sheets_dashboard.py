"""Read-only Crash Bounce V2 -> EMA Filter 'Bot Status' / 'Sinyal' / 'BOT_STATUS'.

Never deletes worksheets, never creates new tabs, never calls Binance. All failures
remain in this daemon exporter and cannot gate real orders or WS scanning.
"""
import copy
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from crash_policy import TRACKING_SECONDS, is_active_candidate
from crash_capacity_shadow import summarize as summarize_capacity

INTERVAL = 300
MAX_ROWS = 60
STATUS_ROWS = 39  # Row 40 begins the user-requested append-only daily history.
LEGACY_STATUS_ROWS = 32
# User-confirmed EMA Filter workbook link; independent of legacy GOOGLE_SHEETS_ID.
# Only this dashboard uses this key. Optional override is deliberate and explicit.
DEFAULT_EMA_FILTER_ID = "1qJ1rcmmAdhhELmdzUovYq1n1UIF5lxdCb1lT3CDPF58"
# The earlier pre-signal-only scanner wrote BOT_STATUS in a separate workbook.
# Existing GOOGLE_SHEETS_ID may override that original target. Only write to
# an existing exact BOT_STATUS tab, never create worksheets or rerun that scanner.
DEFAULT_LEGACY_STATUS_ID = "1mu_LA7xJpWlBG2PFYscfFeUToUYPtSPsByUZHNkDzhI"
HEADERS = [
    "Coin", "24s değişim %", "Düşüş sırası", "Son fiyat", "V2 durumu",
    "RSI14", "4s toparlanma %", "Güç /100", "Önceki güç", "Puan farkı",
    "Giriş", "TP", "Giriş uzaklık %", "Risk /4", "Zayıf hacim",
    "RSI/EMA düşüyor", "Tekrar düşük sinyal", "ATR riski (15dk < %1,3)", "Pozisyon kuralı",
    "Uygunluk", "Sinyal takibi", "Güncelleme", "Sinyal zamanı",
    "Trend kırılımı (5g / 15m)", "Üst çizgi uzaklık %", "Kırılım onay zamanı",
    "Kırılım yönü", "5g veri (15m)", "Destek 1 (5g)", "Direnç 1 (5g)",
    "Fibo 0 dip", "Fibo 23,6", "Fibo 38,2", "Fibo 50",
    "Fibo 61,8", "Fibo 78,6", "Fibo 100 tepe", "Fibo bandı",
    "Sinyal anı V2 mum", "V2 eksik veri açıklaması",
    "Sonradan V2 kontrolü (emirsiz)",
]
FLAGS = ("weak_volume", "falling_rsi_ema", "repeat_lower_entry", "low_atr_15m")
PARIS = ZoneInfo("Europe/Paris")
COLORS = {
    "green": {"red": 0.79, "green": 0.91, "blue": 0.82},
    "yellow": {"red": 1.0, "green": 0.94, "blue": 0.72},
    "red": {"red": 0.98, "green": 0.82, "blue": 0.82},
    "grey": {"red": 0.91, "green": 0.93, "blue": 0.95},
    "header": {"red": 0.13, "green": 0.26, "blue": 0.42},
}

def _num(value):
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError, OverflowError):
        return None

def _time(ts):
    val = _num(ts)
    return (datetime.fromtimestamp(val, PARIS).strftime("%d.%m.%Y %H:%M")
            if val is not None and val > 0 else "—")

def _name(title):
    return re.sub(r"[^a-z0-9]", "", str(title).lower())

def _risk(rec):
    """Four signal-time risk flags for display; never grants BUY permission.

    Before the ATR tier existed, stored failure_shadow held only three flags.
    Display the fourth from original-time V2 strength metrics when available;
    never rewrite historical failure_shadow or the live executor's decisions.
    """
    from crash_failure_shadow import ATR_MIN_PCT, LEGACY_VERSION, VERSION
    item = rec.get("failure_shadow") or {}
    flags = item.get("flags") if isinstance(item, dict) else None
    if not isinstance(flags, dict):
        return None, ["VERİ EKSİK"] * 4, "EKSİK: otomatik alış yok"
    legacy = item.get("version") == LEGACY_VERSION
    # Historical records without a version also predate the new ATR marker.
    # Dashboard may show these, but never treats them as eligible for real BUY.
    legacy = legacy or item.get("version") not in (VERSION, LEGACY_VERSION)
    observed = [flags.get(k) for k in FLAGS]
    if legacy and type(observed[3]) is not bool:
        strength = (rec.get("v2_features") or {}).get("strength_score") or {}
        metrics = strength.get("metrics") or {}
        atr = _num(metrics.get("atr14_pct"))
        if atr is not None and atr >= 0:
            observed[3] = atr < ATR_MIN_PCT
    marks = [("🔴 VAR" if val else "🟢 YOK")
             if type(val) is bool else "VERİ EKSİK" for val in observed]
    if any(type(val) is not bool for val in observed):
        return None, marks, ("ESKİ SİNYAL: risk kaydı eksik; gerçek alış yok"
                             if legacy else "EKSİK: otomatik alış yok")
    count = sum(observed)
    rule = ("⛔ İŞLEM YOK" if count == 4 else
            "⚠️ %30 / TP %0,5" if count == 3 else
            "⚖️ %50 / TP %0,5" if count == 2 else "✅ %100 / TP %1")
    if legacy:
        rule = f"📚 ESKİ SİNYAL: {count}/4 risk; gerçek alış yok"
    return count, marks, rule


def _score(rec):
    feat = rec.get("v2_features") or {}
    retrospective = rec.get("retrospective_v2") or {}
    scored = (feat.get("strength_score") or rec.get("strength_score") or
              retrospective.get("strength_score") or {})
    val = _num(scored.get("score")) if isinstance(scored, dict) else None
    return round(val, 1) if val is not None and 0 <= val <= 100 else None

def _status(rec, risk):
    if not rec:
        return "⚪ AKTİF ADAY KAYDI YOK", "grey"
    v2 = rec.get("v2_status")
    if v2 == "STRONG_V2":
        from crash_failure_shadow import VERSION
        shadow = rec.get("failure_shadow") or {}
        if not isinstance(shadow, dict) or not isinstance(shadow.get("flags"), dict):
            return "🔴 RİSK VERİSİ EKSİK — ALIŞ YOK", "red"
        if shadow.get("version") != VERSION:
            return "⚪ ESKİ SİNYAL / EMİR YOK", "grey"
    if risk == 4 or risk is None and v2 == "STRONG_V2":
        return "🔴 ALIŞ YOK (RİSK)", "red"
    if v2 == "STRONG_V2" and risk is not None:
        return ("🟢 V2 ONAYLI" if risk <= 1 else "🟡 V2 / YARIM" if risk == 2 else "🟠 V2 / %30"), ("green" if risk <= 1 else "yellow")
    if v2 == "PENDING_5D_HISTORY":
        return "🟡 VERİ BEKLENİYOR", "yellow"
    if v2 == "MISSING_5D_HISTORY":
        return "🟡 VERİ EKSİK – DEĞERLENDİRİLEMEDİ", "yellow"
    return "🔴 V2 UYGUN DEĞİL", "red"



def _no_candidate_status(change, live):
    """Dashboard-only description: a missing candidate is not a negative V2 verdict.

    The scanner does not currently persist per-symbol skip reasons. Never
    translate missing history, an entry-level gate or pruned state to
    "SİNYAL YOK" or a passing/failing V2 assessment.
    """
    if change is None:
        return "ADAY KAYDI YOK — 24s VERİSİ BELİRSİZ"
    if change > -12:
        return "EŞİK DIŞI — 24s düşüş %12 altında"
    if isinstance(live, dict) and live.get("status") == "MISSING_5D_HISTORY":
        return "ADAY KAYDI YOK — GÖSTERGE VERİSİ EKSİK"
    return "ADAY KAYDI YOK — NEDEN KAYDEDİLMEMİŞ"


_MISSING_REASONS = {
    "TOO_FEW_5D_CANDLES": "5 günlük mum sayısı 478 altında",
    "LAST_CLOSED_CANDLE_MISSING": "Sinyal anındaki son kapanmış 15dk mumu yok",
    "RECENT_4H_GAPS": "Son 4 saatte 14 mumdan az veri",
}


def _missing_explanation(rec, feat):
    if rec.get("v2_status") not in ("MISSING_5D_HISTORY", "PENDING_5D_HISTORY"):
        return "—"
    cause = _MISSING_REASONS.get(feat.get("missing_reason"), "Veri tamamlanmadı / neden kaydedilmemiş")
    if rec.get("v2_reason") == "HISTORY_NOT_READY_IN_TIME":
        return "Aday süresi içinde karar verilemedi; " + cause
    return cause


def _retrospective_v2(rec, rescore):
    """Re-check original event time using cached real candles; NEVER create orders."""
    if rec.get("v2_status") != "MISSING_5D_HISTORY":
        return "—"
    stored = rec.get("retrospective_v2") or {}
    if isinstance(stored, dict) and stored.get("status") in ("STRONG_V2", "FILTERED_V2"):
        candles = stored.get("candles", "—")
        if stored["status"] == "STRONG_V2":
            return f"SONRADAN V2 ONAYLI ({candles}/480); canlı emir yok"
        return f"SONRADAN FİLTREYİ GEÇMEDİ ({candles}/480); canlı emir yok"
    if not callable(rescore) or not _num(rec.get("created_at")):
        return "—"
    try:
        result = rescore(rec, rec["created_at"])
        if not isinstance(result, dict):
            return "—"
        candles = result.get("candles", "—")
        if result.get("status") == "STRONG_V2":
            return f"SONRADAN V2 ONAYLI ({candles}/480); canlı emir yok"
        if result.get("status") == "FILTERED_V2":
            return f"SONRADAN FİLTREYİ GEÇMEDİ ({candles}/480); canlı emir yok"
        reason = _MISSING_REASONS.get(result.get("missing_reason"), "veri hâlâ yetersiz")
        return f"SONRADAN DA EKSİK ({candles}/480): {reason}"
    except Exception:
        return "Tekrar değerlendirme yapılamadı"

def build_rows(state, tickers, trading, ws, now, score_cache=None, rescore=None, candle_get=None, directory=None):
    """Pure data preparation; unknown measurements remain blank, never invented."""
    score_cache = score_cache or {}
    symbols = state.get("symbols") or {}
    if not isinstance(symbols, dict):
        symbols = {}
    ranking = []
    latest = {}
    for item in tickers or []:
        if not isinstance(item, dict):
            continue
        symbol = item.get("symbol", "")
        change, price = _num(item.get("priceChangePercent")), _num(item.get("lastPrice"))
        if not re.fullmatch(r"[A-Z0-9]{2,24}USDT", symbol) or change is None or price is None or price <= 0:
            continue
        latest[symbol] = (change, price)
        ranking.append((change, symbol))
    ranking.sort()
    top = [sym for _, sym in ranking[:20]]
    rank = {sym: i + 1 for i, sym in enumerate(top)}
    # Add the most recent V2 signals still being observed, even if no longer top 20.
    extra = sorted(
        ((sym, rec) for sym, rec in symbols.items()
         if isinstance(rec, dict) and is_active_candidate(rec, now)),
        key=lambda pair: _num(pair[1].get("created_at")) or 0, reverse=True)
    names = (top + [sym for sym, _ in extra if sym not in rank])[:MAX_ROWS]
    previous = {}
    rows, colors = [], []
    risk_summary = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, "unknown": 0}
    eligible = 0
    for sym in names:
        stored_rec = symbols.get(sym)
        active = is_active_candidate(stored_rec, now)
        expired_signal = (not active and isinstance(stored_rec, dict)
                          and bool(stored_rec.get("signal_id")))
        rec = stored_rec if active else {}
        v2 = rec.get("v2_features") or {}
        has_signal = bool(rec.get("signal_id"))
        risk, flags, rule = _risk(rec) if has_signal else (None, ["—"] * 4, "—")
        current = _score(rec)
        live = None  # Optional cache-only view of the current CLOSED-candle window.
        # Display-only CURRENT 5-day strength on each ranked coin when cached
        # CLOSED candles allow it; it does not create a V2 signal or BUY.
        # Historical MISSING_5D_HISTORY uses original-time backfill instead.
        if callable(rescore) and (not has_signal or rec.get("v2_status") == "STRONG_V2"):
            try:
                sample = rec if has_signal else {
                    "symbol": sym,
                    "btc_change_24h": next(
                        (t.get("priceChangePercent") for t in tickers or []
                         if isinstance(t, dict) and t.get("symbol") == "BTCUSDT"), None),
                }
                live = rescore(sample, now)
                fresh = (live.get("strength_score") or {}).get("score") if isinstance(live, dict) else None
                fresh = _num(fresh)
                if fresh is not None and 0 <= fresh <= 100:
                    current = round(fresh, 1)
            except Exception:
                pass
        old = score_cache.get(sym) or {}
        old_score = _num(old.get("score")) if old.get("signal_id") == rec.get("signal_id") else None
        difference = round(current - old_score, 1) if current is not None and old_score is not None else "—"
        if current is not None:
            # Keep last dashboard score for non-signal coins, too, so the
            # previous score and delta columns can populate on the next tick.
            previous[sym] = {"signal_id": rec.get("signal_id"), "score": current}
        change, price = latest.get(sym, (None, None))
        entry = _num(rec.get("entry")) if has_signal else None
        tp = _num(rec.get("tp")) if has_signal else None
        dist = round((price / entry - 1) * 100, 2) if price and entry and entry > 0 else "—"
        status, color = _status(rec if has_signal else None, risk)
        # This original-signal snapshot is different from the CURRENT rolling
        # five-day coverage shown in the trend columns.
        original_coverage = (f'{v2.get("candles")}/480'
                             if has_signal and isinstance(v2.get("candles"), int)
                             else "—")
        missing_explanation = _missing_explanation(rec, v2) if has_signal else "—"
        retrospective = _retrospective_v2(rec, rescore) if has_signal else "—"
        trend = {"status": "VERİ YOK", "direction": "—", "coverage": "0/480",
                 "distance_pct": None, "confirmed_at": None,
                 "support": None, "resistance": None, "fib": {}, "fib_band": "—"}
        if callable(candle_get):
            try:
                from crash_levels_5d import analyze, load_cached
                # Cached five-day local research + existing closed WS bars ONLY.
                # No archive requests, no Binance calls, and no entry impact.
                trend = analyze(load_cached(directory or "", sym, candle_get(sym), now), now)
            except Exception:
                pass
        trend_status = trend["status"]
        trend_label = {
            "KIRDI": "🟢 KIRDI", "YAKLAŞIYOR": "🟡 YAKLAŞIYOR",
            "KIRMADI": "🔴 KIRMADI", "SAHTE KIRILIM": "🔴 SAHTE KIRILIM",
            "KIRILIM BEKLEME": "🟡 KIRILIM BEKLEME",
            "KANAL YOK": "⚪ KANAL YOK", "VERİ YOK": "⚪ VERİ YOK",
        }.get(trend_status, "⚪ VERİ YOK")
        if color == "green":
            eligible += 1
        if has_signal:
            risk_summary[risk if risk is not None else "unknown"] += 1
        # For a coin with no V2 candidate, use current real CLOSED candles to
        # display RSI/recovery. Never mistake this dashboard-only calculation
        # for a V2 signal, Telegram event, or automatic entry approval.
        visible_v2 = v2 if has_signal else (live if isinstance(live, dict) else {})
        rows.append([
            sym, round(change, 2) if change is not None else "—", rank.get(sym, "—"),
            price if price is not None else "—", (rec.get("v2_status") or "V2 DURUMU KAYITLI DEĞİL") if has_signal
            else ("ÖNCEKİ ADAY SÜRESİ DOLDU" if expired_signal
                  else _no_candidate_status(change, live)),
            visible_v2.get("rsi14", "—"), visible_v2.get("recovery_4h_pct", "—"),
            (current if current is not None else
             "VERİ EKSİK" if has_signal and rec.get("v2_status") in (
                 "PENDING_5D_HISTORY", "MISSING_5D_HISTORY") else
             "HESAPLANAMADI"),
            old_score if old_score is not None else "—", difference,
            entry if entry is not None else "—", tp if tp is not None else "—", dist,
            risk if risk is not None else "—", *flags, rule, status,
            rec.get("tracking_status", "—") if has_signal else "—",
            _time(now), _time(rec.get("created_at")) if has_signal else "—",
            trend_label, trend["distance_pct"] if trend["distance_pct"] is not None else "—",
            _time(trend["confirmed_at"]),
            trend["direction"], trend["coverage"],
            trend["support"] if trend["support"] is not None else "—",
            trend["resistance"] if trend["resistance"] is not None else "—",
            *[(trend["fib"].get(k) if trend["fib"].get(k) is not None else "—")
              for k in ("0", "23.6", "38.2", "50", "61.8", "78.6", "100")],
            trend["fib_band"], original_coverage, missing_explanation, retrospective,
        ])
        colors.append((color, 'grey' if risk is None else 'green' if risk <= 1 else 'yellow' if risk in (2, 3) else 'red'))
    history = state.get("history") or []
    since = now - 86400
    recent = [r for r in history if isinstance(r, dict) and (_num(r.get("created_at")) or 0) > since]
    scores = [_score(r) for r in recent]
    scores = [x for x in scores if x is not None]
    capacity_all = summarize_capacity([
        r for r in history if isinstance(r, dict)
        and (_num(r.get("created_at")) or 0) > now - 10 * 86400])
    capacity_24h = summarize_capacity([
        r for r in history if isinstance(r, dict)
        and (_num(r.get("created_at")) or 0) > now - 86400])
    status_rows = [
        ["Gösterge", "Değer"],
        ["Son güncelleme (Paris)", _time(now)],
        ["Bot", "ÇALIŞIYOR (dashboard güncellemesi)"],
        ["Binance WS", "BAĞLI" if ws.get("connected") else "BAĞLI DEĞİL / VERİ BEKLENİYOR"],
        ["Otomatik alış", trading.get("auto", "BİLİNMİYOR")],
        ["Güvenlik kilidi", trading.get("halt") or "YOK"],
        ["Açık / bekleyen gerçek işlemler (yerel kayıt)", trading.get("open", "BİLİNMİYOR")],
        ["Günlük giriş", trading.get("daily", "BİLİNMİYOR")],
        ["Günlük giriş limiti", trading.get("max_daily", "BİLİNMİYOR")],
        ["Eşzamanlı sembol sınırı", trading.get("max_symbols", "BİLİNMİYOR")],
        ["Varsayılan pozisyon USDT", trading.get("amount", "BİLİNMİYOR")],
        ["İzlenen futures fiyatı (WS)", len(latest)],
        ["İlk 20 düşen coin", len(top)],
        ["-12% ve üzeri düşüş (ilk 20)", sum(1 for sym in top if latest[sym][0] <= -12)],
        ["Sinyal listesi satırı", len(rows)],
        ["V2 onaylı / düşük risk", eligible],
        ["Son 24 saat V2 adayı", len(recent)],
        ["Son 24 saat ort. güç puanı", round(sum(scores)/len(scores), 1) if scores else "—"],
        ["Limitten sanal (son 24s)", capacity_24h["total"]],
        ["Limitten sanal (10g toplam)", capacity_all["total"]],
        ["Açık pozisyon limiti sanal (10g)", capacity_all["open_limit"]],
        ["Bekleyen emir limiti sanal (10g)", capacity_all["pending_limit"]],
        ["Sanal giriş bekleyen (10g)", capacity_all["wait_entry"]],
        ["Sanal açık (10g)", capacity_all["open"]],
        ["Sanal TP (10g)", capacity_all["tp"]],
        ["Sanal zaman aşımı (10g)", capacity_all["timeout"]],
        ["Sanal TP başarı (sonuçlanan, 10g)", (
            str(capacity_all["tp_rate_resolved_pct"]) + "%"
            if capacity_all["tp_rate_resolved_pct"] is not None else "VERİ YOK")],
        ["Sanal ort. TP süresi (dakika, 10g)", (
            capacity_all["avg_tp_minutes"] if capacity_all["avg_tp_minutes"] is not None
            else "VERİ YOK")],
        ["Sanal en kötü MAE % (10g)", (
            capacity_all["worst_mae_pct"] if capacity_all["worst_mae_pct"] is not None
            else "VERİ YOK")],
        ["0 risk sinyali", risk_summary[0]],
        ["1 risk sinyali", risk_summary[1]],
        ["2 risk sinyali", risk_summary[2]],
        ["3 risk sinyali", risk_summary[3]],
        ["4 risk sinyali", risk_summary[4]],
        ["Eksik risk verisi", risk_summary["unknown"]],
        ["Not", "Risk /4: 0-1 tam, 2 yarım, 3 %30, 4 veya eksik veri alış yok; yalnız yeni emirler."],
    ]
    return status_rows, [HEADERS] + rows, colors, previous

def _credentials():
    raw = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    sheet_id = (os.environ.get("CRASH_SHEETS_TARGET_ID") or DEFAULT_EMA_FILTER_ID).strip()
    if not raw or not sheet_id:
        return None, None
    from google.oauth2.service_account import Credentials
    import gspread
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = None
    creds = (Credentials.from_service_account_info(obj, scopes=scopes) if isinstance(obj, dict)
             else Credentials.from_service_account_file(raw, scopes=scopes))
    return gspread.authorize(creds), sheet_id

def _tabs(sheet):
    # Fail closed if Render points to the wrong file. Never add/delete worksheets.
    if "emafilter" not in _name(sheet.title):
        raise ValueError("SHEETS_TITLE_NOT_EMA_FILTER")
    tabs = sheet.worksheets()
    by_title = {w.title: w for w in tabs}
    # '_name' removes punctuation. It makes 'BOT_STATUS' and 'Bot Status'
    # indistinguishable in a dict, so whichever was enumerated last used
    # to get updated while the other silently stopped.
    legacy = by_title.get("BOT_STATUS")
    status = by_title.get("Bot Status")
    if status is None:
        status = next((w for w in tabs
                       if _name(w.title) == "botstatus" and w is not legacy),
                      None) or legacy
    signal = next((w for w in tabs
                   if _name(w.title) in ("sinyal", "signal", "signals")), None)
    if status is None or signal is None:
        raise ValueError("BOT_STATUS_OR_SINYAL_TAB_MISSING")
    return status, signal, (legacy if legacy is not status else None)


def _legacy_bot_status_rows(status_rows, now):
    """Bridge live Crash V2 health into the old BOT_STATUS layout.

    Don't restart the discontinued pre-signal scanner or label its stale
    statistics live. Preserve the familiar 'Last alive' first row, and use
    only facts from this same read-only Crash V2 dashboard snapshot.
    """
    rows = [
        ["Last alive", datetime.fromtimestamp(now, timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC")],
        ["Service", "RUNNING — CRASH BOUNCE V2 (dashboard heartbeat)"],
        ["Legacy pre-signal engine", "KAPALI — eski EMA/PRE_SIGNAL_TEST taraması aktif değil"],
        ["Dashboard sync (Paris)", _time(now)],
        ["Kaynak", "Crash Bounce V2 / yalnızca mevcut canlı durum"],
    ]
    rows.extend([list(row) for row in status_rows[2:]])
    rows = rows[:LEGACY_STATUS_ROWS]
    return rows + [["", ""] for _ in range(max(0, LEGACY_STATUS_ROWS - len(rows)))]

def _sync_external_legacy_status(client, dashboard_id, status_rows, now, logger=None):
    """Bridge current V2 health to a separate historical BOT_STATUS workbook.

    This requires access to an existing tab with the exact original title.
    Errors must never block the successful modern dashboard or trading.
    """
    legacy_id = (os.environ.get("GOOGLE_SHEETS_ID") or DEFAULT_LEGACY_STATUS_ID).strip()
    if not legacy_id or legacy_id == dashboard_id:
        return False
    try:
        old_book = client.open_by_key(legacy_id)
        old_tab = next((ws for ws in old_book.worksheets()
                        if ws.title == "BOT_STATUS"), None)
        if old_tab is None:
            return False
        old_book.values_batch_update({"valueInputOption": "RAW", "data": [{
            "range": "'BOT_STATUS'!A1:B32",
            "values": _legacy_bot_status_rows(status_rows, now),
        }]})
        if logger:
            try:
                actual = old_tab.get("B2")
                received = actual[0][0] if actual and actual[0] else ""
                expected = datetime.fromtimestamp(now, timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S UTC")
                logger(f'[CRASH SHEETS LEGACY READBACK] target_suffix={legacy_id[-8:]}; '
                       f'tab=BOT_STATUS; b2_matches={int(received == expected)}; '
                       f'b2={received!r}; expected={expected!r}')
            except Exception as exc:
                logger(f'[CRASH SHEETS LEGACY READBACK] skipped: {type(exc).__name__}')
            logger("[CRASH SHEETS LEGACY] BOT_STATUS refreshed in original workbook")
        return True
    except Exception as exc:
        # Never log HTTP errors, Google credentials or spreadsheet content.
        if logger:
            logger("[CRASH SHEETS LEGACY] update skipped: " + type(exc).__name__)
        return False


def _format(sheet, status, signal, colors, signal_rows):
    requests = []
    for tab, end_col in ((status, 2), (signal, len(HEADERS))):
        requests.append({"repeatCell": {"range": {"sheetId": tab.id, "startRowIndex": 0,
            "endRowIndex": 1, "startColumnIndex": 0, "endColumnIndex": end_col},
            "cell": {"userEnteredFormat": {"backgroundColor": COLORS["header"],
                "textFormat": {"bold": True, "foregroundColor": {"red": 1, "green": 1, "blue": 1}}}},
            "fields": "userEnteredFormat.backgroundColor,userEnteredFormat.textFormat"}})
        requests.append({"updateSheetProperties": {
            "properties": {"sheetId": tab.id, "gridProperties": {"frozenRowCount": 1}},
            "fields": "gridProperties.frozenRowCount"}})
    # Values are refreshed over the complete dashboard rectangle, but older
    # background fills used to survive when a coin moved to a different row.
    # Clear ONLY panel-owned indicator/risk backgrounds before recoloring the
    # currently measured cells (no other workbook content or tabs touched).
    for first_col, last_col in ((5, 8), (13, 18)):
        requests.append({"repeatCell": {
            "range": {"sheetId": signal.id, "startRowIndex": 1,
                      "endRowIndex": MAX_ROWS + 1,
                      "startColumnIndex": first_col,
                      "endColumnIndex": last_col},
            "cell": {"userEnteredFormat": {}},
            "fields": "userEnteredFormat.backgroundColor"}})
    for i, (kind, risk_kind) in enumerate(colors, start=1):
        data = signal_rows[i]
        extra = []
        rsi, recovery, score, distance = (_num(data[j]) for j in (5, 6, 7, 12))
        if rsi is not None:
            extra.append((5, "green" if rsi >= 20 else "yellow" if rsi >= 18 else "red"))
        if recovery is not None:
            extra.append((6, "green" if recovery >= 1 else "yellow" if recovery >= 0.7 else "red"))
        if score is not None:
            # Display-only quality score, NOT an entry filter.
            extra.append((7, "green" if score >= 70 else "yellow" if score >= 45 else "red"))
        if distance is not None:
            extra.append((12, "green" if abs(distance) <= 0.3 else
                          "yellow" if abs(distance) <= 1 else "red"))
        for j in (14, 15, 16, 17):
            if data[j] in ("🟢 YOK", "🔴 VAR"):
                extra.append((j, "green" if data[j] == "🟢 YOK" else "red"))
        trend_status = str(data[23])
        trend_tone = ("green" if trend_status.startswith("🟢") else
                      "yellow" if trend_status.startswith("🟡") else
                      "red" if trend_status.startswith("🔴") else "grey")
        extra.append((23, trend_tone))
        direction_tone = ("green" if data[26] == "YUKARI" else
                          "red" if data[26] == "AŞAĞI" else "grey")
        extra.append((26, direction_tone))
        distance_to_upper = _num(data[24])
        if distance_to_upper is not None:
            extra.append((24, "green" if trend_tone == "green" else
                          "yellow" if abs(distance_to_upper) <= 0.5 else "grey"))
        for column, tone in [(19, kind), (13, risk_kind)] + extra:
            requests.append({"repeatCell": {"range": {"sheetId": signal.id,
                "startRowIndex": i, "endRowIndex": i + 1,
                "startColumnIndex": column, "endColumnIndex": column + 1},
                "cell": {"userEnteredFormat": {"backgroundColor": COLORS[tone]}},
                "fields": "userEnteredFormat.backgroundColor"}})
    if requests:
        sheet.batch_update({"requests": requests})

def _read_previous(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def _write_previous(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, allow_nan=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)

def _ensure_four_risk_columns(sheet, signal, logger=None):
    """One-time Sheets schema migration: add ATR column R beside O/P/Q.

    Detect the prior layout by the original position-rule header. Sheets shifts
    the existing dropdown validation, formatting, formulas and cell content as
    a real column insert; remove the now-obsolete last ATR-only column if present.
    This touches only the existing Sinyal worksheet, never other tabs or broker.
    """
    if not callable(getattr(signal, "get", None)):
        return False
    try:
        current = signal.get("R1:AO1")
    except Exception as error:
        if logger:
            logger("[CRASH SHEETS ATR COLUMN] header read skipped: " + type(error).__name__)
        return False
    if not (isinstance(current, list) and current and isinstance(current[0], list)
            and current[0] and current[0][0] == "Pozisyon kuralı"):
        return False
    # Old ATR was in AO (41st column); R becomes new fourth-risk column.
    existing_atr = (len(current[0]) >= 24
                    and current[0][23] == "ATR riski (15dk < %1,3)")
    requests = [{"insertDimension": {
        "range": {"sheetId": signal.id, "dimension": "COLUMNS",
                  "startIndex": 17, "endIndex": 18},
        "inheritFromBefore": False}}]
    if existing_atr:
        requests.append({"deleteDimension": {"range": {
            "sheetId": signal.id, "dimension": "COLUMNS",
            "startIndex": 41, "endIndex": 42}}})
    sheet.batch_update({"requests": requests})
    if logger:
        logger("[CRASH SHEETS ATR COLUMN] fourth flag inserted at R; "
               f"old_ATR_last_column_removed={int(existing_atr)}")
    return True


def publish(state, tickers, trading, ws, now, directory, rescore=None, candle_get=None,
            logger=None, executor=None):
    client, sheet_id = _credentials()
    if not client:
        return False
    sheet = client.open_by_key(sheet_id)
    status, signal, legacy_status = _tabs(sheet)
    _ensure_four_risk_columns(sheet, signal, logger)
    # Expand only existing panel tabs; do not create or delete worksheets.
    if getattr(status, "row_count", STATUS_ROWS) < STATUS_ROWS:
        sheet.batch_update({"requests": [{"updateSheetProperties": {
            "properties": {"sheetId": status.id,
                           "gridProperties": {"rowCount": STATUS_ROWS}},
            "fields": "gridProperties.rowCount"}}]})
    if getattr(signal, "col_count", len(HEADERS)) < len(HEADERS):
        sheet.batch_update({"requests": [{"updateSheetProperties": {
            "properties": {"sheetId": signal.id,
                           "gridProperties": {"columnCount": len(HEADERS)}},
            "fields": "gridProperties.columnCount"}}]})
    os.makedirs(directory, exist_ok=True)
    prev_path = os.path.join(directory, "crash_sheets_score_previous.json")
    status_rows, signal_rows, colors, previous = build_rows(
        state, tickers, trading, ws, now, _read_previous(prev_path), rescore, candle_get, directory)
    # Update only panel-owned rectangular ranges. Old worksheets and other data untouched.
    status_rows = status_rows[:STATUS_ROWS] + [["", ""]] * max(0, STATUS_ROWS - len(status_rows))
    signal_rows = signal_rows + [[""] * len(HEADERS)] * max(0, MAX_ROWS + 1 - len(signal_rows))
    def column_letter(n):
        letters = ""
        while n:
            n, rem = divmod(n - 1, 26)
            letters = chr(65 + rem) + letters
        return letters
    data = [
        {"range": "'" + status.title.replace("'", "''") + "'!A1:B" + str(STATUS_ROWS), "values": status_rows},
        {"range": "'" + signal.title.replace("'", "''") + "'!A1:" + column_letter(len(HEADERS)) + str(MAX_ROWS + 1), "values": signal_rows},
    ]
    if legacy_status is not None:
        data.append({
            "range": "'" + legacy_status.title.replace("'", "''") + "'!A1:B" + str(LEGACY_STATUS_ROWS),
            "values": _legacy_bot_status_rows(status_rows, now),
        })
    # A single existing Sheets values batch updates all matching dashboard
    # tabs; no extra API round trip or legacy scanner.
    # A separate, explicitly requested daily report. It uses only existing
    # read-only account observations + WS BTC and confirmed executor statuses.
    # Errors cannot interrupt the Bot Status / Sinyal update or trading.
    try:
        from crash_daily_performance import update as daily_performance_update
        from crash_daily_performance import HEADERS as DAILY_HEADERS
        daily_rows = daily_performance_update(directory, tickers, executor, now)
        if daily_rows is not None:
            daily_tab = next((tab for tab in sheet.worksheets()
                              if tab.title == "Günlük Performans"), None)
            if daily_tab is None:
                daily_tab = sheet.add_worksheet(
                    title="Günlük Performans", rows=100,
                    cols=len(DAILY_HEADERS))
            if getattr(daily_tab, "row_count", 100) < 100:
                sheet.batch_update({"requests": [{"updateSheetProperties": {
                    "properties": {"sheetId": daily_tab.id,
                                   "gridProperties": {"rowCount": 100}},
                    "fields": "gridProperties.rowCount"}}]})
            if getattr(daily_tab, "col_count", len(DAILY_HEADERS)) < len(DAILY_HEADERS):
                sheet.batch_update({"requests": [{"updateSheetProperties": {
                    "properties": {"sheetId": daily_tab.id,
                                   "gridProperties": {"columnCount": len(DAILY_HEADERS)}},
                    "fields": "gridProperties.columnCount"}}]})
            data.append({
                "range": "'Günlük Performans'!A1:" +
                         column_letter(len(DAILY_HEADERS)) + "100",
                "values": daily_rows + [
                    [""] * len(DAILY_HEADERS) for _ in range(100 - len(daily_rows))],
            })
    except Exception as exc:
        if logger:
            logger("[CRASH DAILY SHEETS] skipped: " + type(exc).__name__)
    # Separate read-only report. Never touches other tabs or order execution.
    try:
        from closed_trades_report import report as closed_report, TITLE, HEADERS as CLOSED_HEADERS
        closed_rows = closed_report(executor)
        if closed_rows is not None:
            closed_tab = next((tab for tab in sheet.worksheets() if tab.title == TITLE), None)
            if closed_tab is None:
                closed_tab = sheet.add_worksheet(title=TITLE, rows=max(100, len(closed_rows)),
                                                 cols=len(CLOSED_HEADERS))
            # Preserve historical rows even if the local ledger is later reset.
            old_rows = closed_tab.get_all_values()
            if old_rows and old_rows[0] != CLOSED_HEADERS:
                raise ValueError("CLOSED_REPORT_HEADER_MISMATCH")
            known = {row[0] for row in closed_rows[1:]}
            for row in old_rows[1:]:
                if row and row[0] and row[0] not in known:
                    closed_rows.append(row[:len(CLOSED_HEADERS)])
                    known.add(row[0])
            closed_rows[1:] = sorted(closed_rows[1:], key=lambda row: row[8] if len(row) > 8 else "", reverse=True)
            required_rows = max(100, len(closed_rows), len(old_rows))
            if closed_tab.row_count < required_rows or closed_tab.col_count < len(CLOSED_HEADERS):
                closed_tab.resize(rows=max(closed_tab.row_count, required_rows),
                                  cols=max(closed_tab.col_count, len(CLOSED_HEADERS)))
            closed_rows += [[""] * len(CLOSED_HEADERS)] * (len(old_rows) - len(closed_rows))
            data.append({"range": "'" + TITLE + "'!A1:" +
                         column_letter(len(CLOSED_HEADERS)) + str(len(closed_rows)),
                         "values": closed_rows})
    except Exception as exc:
        if logger:
            logger("[CLOSED TRADES SHEETS] skipped: " + type(exc).__name__)
    # User-requested daily history is INSIDE the existing Bot Status tab:
    # A40 is the header, A41 onward one dated row per Paris day. The 5-minute
    # publisher captures yesterday on the first cycle at/after 01:05 Paris.
    # These rows never overlap the live A1:B39 panel or D:I controls.
    try:
        from crash_status_daily_history import report as daily_status_report
        from crash_status_daily_history import HEADERS as HISTORY_HEADERS, START_ROW
        if status.title in ("Bot Status", "BOT_STATUS"):
            historical_rows = daily_status_report(directory, now, executor)
            last_row = START_ROW + len(historical_rows) - 1
            requests = []
            if getattr(status, "row_count", 0) < last_row:
                requests.append({"updateSheetProperties": {
                    "properties": {"sheetId": status.id,
                                   "gridProperties": {"rowCount": last_row}},
                    "fields": "gridProperties.rowCount"}})
            if getattr(status, "col_count", len(HISTORY_HEADERS)) < len(HISTORY_HEADERS):
                requests.append({"updateSheetProperties": {
                    "properties": {"sheetId": status.id,
                                   "gridProperties": {"columnCount": len(HISTORY_HEADERS)}},
                    "fields": "gridProperties.columnCount"}})
            if requests:
                sheet.batch_update({"requests": requests})
            data.append({
                "range": "'" + status.title.replace("'", "''") + "'!A" + str(START_ROW) + ":" +
                         column_letter(len(HISTORY_HEADERS)) + str(last_row),
                "values": historical_rows,
            })
    except Exception as exc:
        if logger:
            logger("[CRASH DAILY BOT STATUS] skipped: " + type(exc).__name__)
    sheet.values_batch_update({"valueInputOption": "RAW", "data": data})
    _format(sheet, status, signal, colors, signal_rows)
    # D:I is a separate user-controlled parameter area. A:B and Sinyal remain
    # read-only. Sheet control faults must not interrupt reports or live trading.
    try:
        from crash_sheets_controls import sync_panel
        sync_panel(sheet, status, executor, logger=logger)
    except Exception as exc:
        if logger:
            logger('[CRASH SHEETS CONTROL] skipped: ' + type(exc).__name__)
    # Independent Gemini controls occupy J:O in this existing Bot Status tab.
    # They never overlap Crash's D:I approvals, report A:B or history A40+.
    try:
        from coinbeacon_ai_dashboard import sync_panel as ai_panel
        ai_panel(sheet, status, logger=logger)
    except Exception as exc:
        if logger:
            logger("[CB AI DASHBOARD] skipped: " + type(exc).__name__)
    _write_previous(prev_path, previous)
    if logger:
        try:
            # A successful Sheets API write only proves something was written
            # to the configured workbook, not the workbook on the user's screen.
            actual = status.get("B2")
            received = actual[0][0] if actual and actual[0] else ""
            expected = status_rows[1][1]
            logger(f'[CRASH SHEETS READBACK] target_suffix={sheet_id[-8:]}; '
                   f'tab={status.title!r}; b2_matches={int(received == expected)}; '
                   f'b2={received!r}; expected={expected!r}')
        except Exception as exc:
            logger(f'[CRASH SHEETS READBACK] skipped: {type(exc).__name__}')
        if legacy_status is not None or status.title == "BOT_STATUS":
            logger("[CRASH SHEETS LEGACY] BOT_STATUS refreshed in EMA Filter")
    # The original pre-signal workbook is independent of the modern EMA Filter.
    # Even if EMA Filter also has its own BOT_STATUS tab, the separately opened
    # old workbook still needs the heartbeat. Never skip it based solely on a
    # matching worksheet title in another workbook.
    _sync_external_legacy_status(client, sheet_id, status_rows, now, logger)
    return True

class DashboardPublisher:
    def __init__(self, directory, logger, rescore=None, candle_get=None):
        self.directory, self.logger, self.rescore = directory, logger, rescore
        self.candle_get = candle_get
        self.lock = threading.Lock()
        self.next_due = 0.0

    def tick(self, state, tickers, executor, ws):
        if not os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON"):
            return
        now = time.time()
        if now < self.next_due or not self.lock.acquire(blocking=False):
            return
        self.next_due = now + INTERVAL
        try:
            # Small immutable snapshot; never send state files or API keys to Sheets.
            symbols = copy.deepcopy(state.get("symbols", {}))
            recent = copy.deepcopy([r for r in state.get("history", [])
                if isinstance(r, dict)
                and ((_num(r.get("created_at")) or 0) > now - 86400
                     or (isinstance(r.get("capacity_virtual"), dict)
                         and (_num(r.get("created_at")) or 0) > now - 10 * 86400))])
            trading = {}
            if executor is not None:
                trading = {
                    "auto": "AÇIK" if executor.enabled.is_set() else "KAPALI",
                    "halt": executor.state.get("halt"),
                    "open": sum(o.get("phase") not in ("DONE", "NO_FILL", "CLOSED_EXTERNALLY", "ENTRY_NOT_FOUND_FLAT")
                        for o in list(executor.state.get("orders", {}).values())),
                    "daily": executor.daily_count(), "max_daily": executor.max_daily,
                    "max_symbols": executor.max_symbols, "amount": str(executor.position_usdt),
                }
            copied_ws = dict(ws or {})
            copied_tickers = [dict(t) for t in tickers or []]
        except Exception:
            self.lock.release()
            return
        def writer():
            try:
                if publish({"symbols": symbols, "history": recent}, copied_tickers,
                           trading, copied_ws, now, self.directory, self.rescore,
                           self.candle_get, logger=self.logger, executor=executor):
                    self.logger("[CRASH SHEETS] Bot Status / Sinyal updated")
            except Exception as exc:
                # Never log service-account JSON or raw Google error response.
                self.logger("[CRASH SHEETS] update skipped: " + type(exc).__name__)
            finally:
                self.lock.release()
        threading.Thread(target=writer, daemon=True, name="crash-sheets-dashboard").start()

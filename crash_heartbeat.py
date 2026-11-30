"""Independent, persisted Telegram health reports; not a trading signal."""
import json
import os
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ZONE = ZoneInfo('Europe/Paris')
INTERVAL = 2 * 3600


def stamp(value):
    return datetime.fromtimestamp(value, ZONE).strftime('%d/%m %H:%M:%S') if value else 'henüz yok'


class Heartbeat:
    def __init__(self, directory, deliver, health, log, clock=time.time, load_health=None):
        self.directory, self.deliver, self.health, self.log, self.clock = directory, deliver, health, log, clock
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, 'crash_heartbeat.json')
        self.lock = threading.RLock()
        self.metrics = {}
        self.thread = None
        self.load_health = load_health
        self.load_scans = []
        self.load_cpu_sample = (time.monotonic(), time.process_time())
        self.state = {'next_due': clock()+180}
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding='utf-8') as handle:
                    saved = json.load(handle)
                if not isinstance(saved, dict) or not isinstance(saved.get('next_due'), (int, float)):
                    raise ValueError('INVALID_HEARTBEAT_STATE')
                self.state = saved
                self.metrics = self.state.get('metrics', {})
                if not isinstance(self.metrics, dict):
                    self.metrics = {}
            except (ValueError, OSError):
                self.log('[CRASH HEARTBEAT] Invalid saved schedule; restarting in 180 seconds')
        # Send a fresh startup report after every process start/deploy.
        # Preserve the normal two-hour cadence after successful delivery.
        self.state['next_due'] = clock() + 45
        # A previous process's successful scan is not proof this process is healthy.
        self.started = clock()
        # Hourly load reports have their own persisted schedule (Paris whole hour).
        if self.load_health and not isinstance(self.state.get("load_next_due"), (int, float)):
            self.state["load_next_due"] = (int(self.started // 3600)+1)*3600

    def update(self, **values):
        with self.lock:
            self.metrics.update(values)
            if self.load_health and "scan_completed_at" in values:
                now = values["scan_completed_at"]
                self.load_scans = [r for r in self.load_scans if r["scan_completed_at"] > now-3600]
                self.load_scans.append(dict(values))

    def save(self):
        with self.lock:
            self.state['metrics'] = dict(self.metrics)
            with open(self.path+'.tmp', 'w', encoding='utf-8') as handle:
                json.dump(self.state, handle, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(self.path+'.tmp', self.path)

    def message(self, now):
        health = self.health()
        with self.lock:
            m = dict(self.metrics)
        age = health.get('ticker_age_seconds')
        scan = m.get('scan_completed_at', 0)
        fresh = (health.get('connected') is True and isinstance(age, (float, int))
                 and 0 <= age <= 120 and health.get('ticker_count', 0) > 0)
        scan_ok = self.started <= scan <= now and now-scan <= 600
        candles_ok = m.get('candles_ok', 0)
        candle_problem = candles_ok == 0 and m.get('candles_wait', 0) > 0
        delivery_problem = m.get('delivery_error') not in (None, '', 'yok')
        healthy = fresh and scan_ok and not candle_problem and not m.get('scan_errors', 0) and not delivery_problem
        signal_at = m.get('last_signal_at')
        if not fresh:
            reason = 'Güncel fiyat akışı doğrulanamıyor.'
        elif not scan_ok:
            reason = 'Son 10 dakikada tamamlanan tarama doğrulanamıyor.'
        elif m.get('scan_errors', 0):
            reason = 'Son taramada hata var; Render loglarını kontrol edin.'
        elif delivery_problem:
            reason = 'Son sinyalin Telegram teslimi doğrulanamadı.'
        elif candle_problem:
            reason = 'Son taramada giriş hesabına uygun mum verisi bulunamadı.'
        else:
            reason = 'Fiyat akışı ve tarama güncel. Sinyal olmaması tek başına arıza değildir.'
        age_text = f'{age:.0f} sn' if isinstance(age, (float, int)) else 'bilinmiyor'
        # The executor supplies its persisted real target, not the paper target.
        def money(value):
            try:
                from decimal import Decimal
                number = Decimal(str(value))
                return f'{number:,.2f} USDT' if number.is_finite() and number > 0 else 'doğrulanamadı'
            except (ValueError, TypeError, ArithmeticError):
                return 'doğrulanamadı'
        profit_line = (f"Sabit kâr hedefi (%1): {money(health.get('profit_target_usdt'))} | "
                       f"Başlangıç: {money(health.get('profit_reference_usdt'))} | "
                       f"Durum: {health.get('profit_phase', 'NOT_INITIALIZED')}")
        blocked = health.get('profit_lock_blocked')
        lock_text = 'KİLİTLİ — yeni alış yok' if blocked is True else (
            'AÇIK — yeni alış serbest' if blocked is False else 'DOĞRULANAMADI')
        profit_line += f"\\nKâr hedefi alış kilidi: {lock_text}"
        if health.get('profit_one_off') == '2026-11-21:925':
            profit_line += " | Tek seferlik hedef: 925 USDT"
        if health.get('profit_error'):
            profit_line += " | Hesap kontrolü: HATA"
        return (f"{'✅' if healthy else '⚠️'} CRASH BOUNCE — 2 SAATLİK DURUM\n"
                f"{reason}\n"
                f"WS: {'bağlı' if health.get('connected') else 'bağlı değil'} | Son fiyat: {age_text}\n"
                f"Önbellekte sembol: {health.get('ticker_count', 0)}\n"
                f"Son tamamlanan tarama: {stamp(scan)}\n"
                f"Son tarama: uygun mum {candles_ok}, eksik/eski mum {m.get('candles_wait', 0)}, "
                f"yeni aday {m.get('candidates', 0)}\n"
                f"Son başarılı sinyal gönderimi: {stamp(signal_at)} {m.get('last_signal_symbol', '')}\n"
                f"Son sinyal gönderim hatası: {m.get('delivery_error', 'yok')}\n"
                f"Otomatik işlem: {health.get('trading', 'KAPALI')}\n"
                f"{profit_line}\n"
                f"Saat dilimi: Europe/Paris. Bu mesaj işlem sinyali değildir.")

    def step(self):
        now = self.clock()
        if now < self.state.get('next_due', 0):
            return
        # Persist retry delay before transport to avoid restart notification floods.
        self.state['next_due'] = now+300
        self.save()
        receipt = self.deliver(self.message(now))
        if receipt.get('ok'):
            self.state.update(next_due=now+INTERVAL, last_sent_at=now,
                              message_id=receipt.get('message_id'), delivery_error=None)
        elif receipt.get('ambiguous'):
            self.state.update(next_due=now+INTERVAL, delivery_error='DELIVERY_UNKNOWN')
        else:
            self.state['delivery_error'] = str(receipt.get('error', 'DELIVERY_FAILED'))[:100]
        self.save()
        self.log(f"[CRASH HEARTBEAT] accepted={bool(receipt.get('ok'))} error={self.state.get('delivery_error')}")

    def load_message(self, now):
        h = self.load_health()
        b = h["budget"]
        with self.lock:
            scans = [r for r in self.load_scans if now-3600 < r["scan_completed_at"] <= now]
        last = scans[-1] if scans else {}
        def total(key):
            return sum(r.get(key, 0) for r in scans)
        peak = b.get("server_peak")
        # Local process measurements, not a Render API request or total host usage.
        wall, cpu = time.monotonic(), time.process_time()
        old_wall, old_cpu = self.load_cpu_sample
        self.load_cpu_sample = wall, cpu
        cpu_pct = 100*max(0, cpu-old_cpu)/max(.001, wall-old_wall)
        rss = None
        try:
            with open("/proc/self/status", encoding="utf-8") as handle:
                rss = next(int(line.split()[1])/1024 for line in handle if line.startswith("VmRSS:"))
        except (OSError, ValueError, StopIteration, IndexError):
            pass
        rss_text = f"{rss:.0f} MiB" if rss is not None else "veri yok"
        coverage = min(60, max(0, int((now-self.started)/60)))
        return (f"📊 CRASH BOUNCE | SAATLİK YOĞUNLUK\n"
                f"Saat: {stamp(now)} (Paris) | Kapsam: son {coverage} dk\n"
                f"Top {h['top_losers']} | Son sıralama: {last.get('ranked_top', 'yok')} | "
                f"%12 düşüş şartı: {last.get('threshold_pass', 'yok')}\n"
                f"Tamamlanan tarama: {len(scans)} | Yeni aday: {total('candidates')} | "
                f"Tarama hatası: {total('scan_errors')}\n"
                f"Son tarama mum: uygun {last.get('candles_ok', 'yok')}, "
                f"eksik {last.get('candles_wait', 'yok')}, kısmi {last.get('candles_partial', 'yok')}\n"
                f"WS: {'bağlı' if h.get('connected') else 'bağlı değil'} | "
                f"Mum aboneliği (araştırma dahil): {h.get('kline_subscriptions', 0)} | "
                f"aggTrade: {h.get('trade_subscriptions', 0)} | Yeniden bağlantı: {h.get('reconnects', 0)}\n"
                f"Bot süreç CPU ort.: %{cpu_pct:.1f} (1 çekirdek=100) | RAM: {rss_text}\n"
                f"REST (yerel izin): {b['admitted']} çağrı | tahmini weight: {b['estimated']} | "
                f"bütçe engeli: {b['deferred']}\n"
                f"Binance gözlenen tepe weight/dk: {peak if peak is not None else 'veri yok'} | "
                f"429: {b['http_429']} | 418: {b['http_418']} | bekleme: {b['blocked_seconds']} sn\n"
                f"Yerel eşikler (weight/dk): araştırma {b['research_ceiling']} / "
                f"hesap {b['account_ceiling']} / koruma {b['protect_ceiling']}\n"
                "Ölçüm mevcut veriden; ek Binance isteği yok.")

    def load_step(self):
        if not self.load_health:
            return
        now = self.clock()
        if now < self.state.get("load_next_due", 0):
            return
        next_hour = (int(now // 3600)+1)*3600
        message = self.load_message(now)
        # Persist before send: uncertain delivery or restart never repeats the hour.
        self.state["load_next_due"] = next_hour
        self.save()
        receipt = self.deliver(message)
        if not receipt.get("ok") and not receipt.get("ambiguous"):
            self.state["load_next_due"] = min(now+300, next_hour)
        self.state["load_last_error"] = None if receipt.get("ok") else str(receipt.get("error", "DELIVERY_UNKNOWN"))[:100]
        self.save()
        self.log(f"[CRASH HOURLY LOAD] accepted={bool(receipt.get('ok'))}; "
                 f"next={stamp(self.state['load_next_due'])}")

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        if self.load_health:
            self.log(f"[CRASH HOURLY LOAD] enabled; next={stamp(self.state['load_next_due'])}; no additional Binance requests")
        def run():
            while True:
                try:
                    self.step()
                except Exception as error:
                    self.log(f'[CRASH HEARTBEAT ERR] {type(error).__name__}')
                try:
                    self.load_step()
                except Exception as error:
                    self.log(f'[CRASH HOURLY LOAD ERR] {type(error).__name__}')
                time.sleep(15)
        self.thread = threading.Thread(target=run, name='crash-heartbeat', daemon=True)
        self.thread.start()

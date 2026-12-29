"""Opt-in night executor. Importing this module never sends an order.

The caller supplies an exchange adapter and explicitly enables live operation.
Only fresh, strategy-qualified candidates can be submitted.
"""
import fcntl
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
import bull_pattern_entry_policy as bull_entry
from datetime import datetime
from decimal import Decimal, ROUND_DOWN, ROUND_UP, ROUND_HALF_UP
from zoneinfo import ZoneInfo
from weekend_entry_pause import entry_paused, request_paused, WEEKEND_BLOCK_REASON
from crash_equity_sizing import verified_budget_limit

ZONE = ZoneInfo('Europe/Paris')
D = Decimal
MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS = 50  # Telegram /limit and /sembol; defaults remain 20.
ENTRY_TTL_SECONDS = 8 * 3600
SYMBOL_ERROR_QUARANTINE_SECONDS = 8 * 3600
ORDER_POLL_SECONDS = 5 * 60
TP_POLL_SECONDS = 5 * 60
MANUAL_TP_POLL_SECONDS = 5 * 60
LOCK_AUDIT_SECONDS = 30 * 60
ENTRY_EXPIRY_SCAN_SECONDS = 15 * 60
# Missing BUY lookups can lag a live order; two signed snapshots must agree
# before retiring an old record. This never resubmits or cancels a BUY.
MISSING_ENTRY_CONFIRM_SECONDS = 60
TERMINAL_PHASES = ('DONE', 'NO_FILL', 'CLOSED_EXTERNALLY',
                   'ENTRY_NOT_FOUND_FLAT')


def crash_entry_gate(record, now):
    """Crash V2 only, opt-in and fail closed on the latest closed BTC 15m bar."""
    if record.get("strategy") is not None:
        return "CRASH_STRATEGY_UNKNOWN"
    if os.getenv("CRASH_BOUNCE_REAL_ST15_ENABLED", "0") != "1":
        return "CRASH_PAPER_ONLY"
    try:
        import btc_flag_context
        snap = btc_flag_context._snapshot
        boundary = int(now // 900) * 900000
        if not snap or snap[0] != boundary:
            return "CRASH_BTC_ST15_DATA_MISSING"
        if snap[1:3] != ("BUY", "BUY"):
            return "CRASH_BTC_ST15_NOT_DOUBLE_BUY"
    except Exception:
        return "CRASH_BTC_ST15_DATA_MISSING"
    return None


def night(now):
    hour = datetime.fromtimestamp(now, ZONE).hour
    return hour >= 20 or hour < 8


def day(now):
    return datetime.fromtimestamp(now, ZONE).date().isoformat()


def rounded(value, step, up=False):
    return (D(str(value))/D(str(step))).to_integral_value(
        rounding=ROUND_UP if up else ROUND_DOWN)*D(str(step))


def plan(record, info, position_usdt='50', tp_pct='0.01', max_budget=1000):
    if info.get('status') != 'TRADING' or info.get('contractType') != 'PERPETUAL':
        raise ValueError('SYMBOL_NOT_TRADING_PERPETUAL')
    filters = {f['filterType']: f for f in info['filters']}
    pf, lot = filters['PRICE_FILTER'], filters['LOT_SIZE']
    entry = rounded(record['entry'], pf['tickSize'])
    rate = D(str(tp_pct))
    if rate not in (D('0.005'), D('0.01')):
        raise ValueError('INVALID_TP_RATE')
    # Full-sized entries retain the original 1% signal target. Half-sized,
    # 2–3 risk entries use a 0.5% target from the rounded entry price;
    # never inherit the 1% TP from the original V2 signal.
    target = (max(D(str(record['tp'])), entry * (D('1') + rate))
              if rate == D('0.01') else entry * (D('1') + rate))
    tp = rounded(target, pf['tickSize'], True)
    if entry <= 0 or tp <= entry:
        raise ValueError('INVALID_PRICE')
    for price in (entry, tp):
        if price < D(pf['minPrice']) or price > D(pf['maxPrice']):
            raise ValueError('PRICE_FILTER')
    budget = D(str(position_usdt))
    if not budget.is_finite() or not 0 < budget <= D(str(max_budget)):
        raise ValueError('INVALID_POSITION_USDT')
    qty = rounded(budget/entry, lot['stepSize'])
    if qty < D(lot['minQty']) or qty > D(lot['maxQty']) or qty <= 0:
        raise ValueError('LOT_SIZE')
    minimum = D(filters.get('MIN_NOTIONAL', {}).get('notional', '0'))
    if qty*entry < minimum:
        raise ValueError('MIN_NOTIONAL')
    return {'price': str(entry), 'tp': str(tp), 'quantity': str(qty)}


def market_plan(record, info, position_usdt, tp_pct='0.01', max_budget=1000):
    """Size a market BUY from a reference quote, not a limit-price promise."""
    p = plan(record, info, position_usdt, tp_pct, max_budget=max_budget)
    filters = {f['filterType']: f for f in info['filters']}
    market, limit = filters['MARKET_LOT_SIZE'], filters['LOT_SIZE']
    steps = [D(str(f['stepSize'])) for f in (market, limit)]
    if any(not x.is_finite() or x <= 0 for x in steps):
        raise ValueError('INVALID_MARKET_LOT_SIZE')
    scale = D(10) ** max(0, *(-x.as_tuple().exponent for x in steps))
    step = D(math.lcm(*(int(x * scale) for x in steps))) / scale
    qty = rounded(D(str(position_usdt)) / D(p['price']), step)
    if qty <= 0 or any(qty < D(f['minQty']) or qty > D(f['maxQty'])
                       for f in (market, limit)):
        raise ValueError('MARKET_LOT_SIZE')
    if qty * D(p['price']) < D(filters.get('MIN_NOTIONAL', {}).get('notional', '0')):
        raise ValueError('MIN_NOTIONAL')
    p['quantity'] = str(qty)
    p['entry_kind'] = 'MARKET'
    return p


BULL_LIMIT_OFFSET = D('0.005')

def bull_limit_strategy(record):
    strategy = record.get('strategy')
    return (strategy in (bull_entry.STRATEGY, bull_entry.BULL_1H_STRATEGY,
                         bull_entry.BULL_BOUNCE_STRATEGY, bull_entry.MORNING_STAR_STRATEGY,
                         bull_entry.MORNING_STAR_15M_STRATEGY)
            or (strategy == bull_entry.v2.VERSION and bull_entry.v2.group(record.get('pattern')) == 'Bull'))


def bull_limit_plan(record, info, position_usdt, tick_size, best_ask, max_budget=1000):
    # A missing reference must never silently turn a limit signal into a market BUY.
    raw = record.get('opening') if record.get('strategy') == bull_entry.BULL_BOUNCE_STRATEGY else record.get('signal_price')
    # Dormant legacy Bull routes do not supply a historical reference; use their
    # first executable quote if they are explicitly enabled again later.
    if raw is None and record.get('strategy') in (bull_entry.STRATEGY, bull_entry.BULL_1H_STRATEGY):
        raw = best_ask
    try:
        reference = D(str(raw))
        if not reference.is_finite() or reference <= 0:
            raise ValueError('BULL_SIGNAL_PRICE_MISSING')
    except (ArithmeticError, TypeError, ValueError):
        raise ValueError('BULL_SIGNAL_PRICE_MISSING')
    price = rounded(reference * (D('1') - BULL_LIMIT_OFFSET), tick_size)
    if record.get('strategy') == bull_entry.BULL_BOUNCE_STRATEGY and price <= D(str(record['pullback_low'])):
        raise ValueError('BULL_BOUNCE_LIMIT_BELOW_SUPPORT')
    p = plan(dict(record, entry=str(price), tp=str(price * D('1.01'))), info, position_usdt, max_budget=max_budget)
    p['entry_kind'] = 'GTC'
    p['bull_tp_tick_size'] = str(tick_size)
    return p, reference


def verified_fill_price(entry):
    """Use only the exchange's reported average or cumulative quote / fill."""
    for key in ('avgPrice', 'cumQuote'):
        try:
            value = D(str(entry.get(key)))
            if key == 'cumQuote':
                value /= D(str(entry['executedQty']))
            if value.is_finite() and value > 0:
                return value
        except (ValueError, ArithmeticError, TypeError, KeyError):
            pass
    return None


ERROR_REASONS = {
    '-1021': 'Sunucu saati ile istek zamanı uyuşmuyor.',
    '-1022': 'API imzası geçersiz; anahtar eşleşmesini kontrol edin.',
    '-2014': 'API anahtar biçimi geçersiz.',
    '-2015': 'API anahtarı, IP izni veya Futures yetkisi uygun değil.',
    '-2013': 'Emir sorgusunda kayıt bulunamadı.',
    '-2019': 'Kullanılabilir marjin yetersiz.',
    '-2022': 'Reduce-only emir reddedildi; pozisyon miktarı ve mevcut kapatma emirlerini kontrol edin.',
    '-1111': 'Fiyat veya miktar hassasiyeti desteklenmiyor.',
    '-1013': 'Emir borsa filtresine uymuyor.',
    '-1015': 'Emir hız sınırı aşıldı.',
    '-1003': 'API istek sınırı aşıldı.',
    '-4014': 'Fiyat tickSize adımına uymuyor.',
    '-4023': 'Miktar stepSize adımına uymuyor.',
    '-4061': 'Emir yönü ile hesap pozisyon modu uyuşmuyor.',
    '-4164': 'Emir minimum tutar koşuluna uymuyor.',
    '-5022': 'Maker TP hemen gerçekleşeceği için reddedildi; hedefe ulaşılmış olabilir.',
}


class BrokerError(Exception):
    """Only a numeric API code, never raw API messages or signed URLs."""
    def __init__(self, code, uncertain=False, deferred_reason=None, deferred_seconds=None, not_sent=False):
        raw = str(code).removeprefix('BINANCE_')
        self.code = raw if raw.lstrip('-').isdigit() else 'UNKNOWN'
        self.uncertain = uncertain or self.code == 'UNKNOWN'
        # Set ONLY when the local scheduler refused a request before HTTP.
        # Such a deferral must not be reported as an exchange -1003 response.
        self.deferred_reason = deferred_reason
        self.deferred_seconds = deferred_seconds
        self.not_sent = bool(not_sent)  # Raised before HTTP, unlike an uncertain exchange response.
        super().__init__('BINANCE_'+self.code)


def error_details(error):
    if isinstance(error, BrokerError):
        if error.deferred_reason:
            return ('Kod: LOCAL_IP_BUDGET | Neden: Binance isteği gönderilmedi; '
                    f'yerel koruma {error.deferred_reason}, '
                    f'yaklaşık {max(1, int(float(error.deferred_seconds or 0) + 0.999))} sn bekleme.')
        reason = ERROR_REASONS.get(error.code, 'Binance yanıtı doğrulanamadı.' if error.uncertain else 'Binance isteği reddetti; hata kodunu kontrol edin.')
        return f'Kod: {error.code} | Neden: {reason}'
    local = {'TP_NOT_ACTIVE': 'TP emri iptal edilmiş, süresi dolmuş veya reddedilmiş.',
             'TP_PROPERTIES_NOT_CONFIRMED': 'TP yönü, fiyatı, miktarı veya reduce-only özelliği uyuşmuyor.',
             'ENTRY_RESULT_NOT_FINAL': 'Giriş emrinin nihai sonucu henüz doğrulanamadı.'}
    if isinstance(error, ValueError) and str(error) in local:
        return 'Kod: '+str(error)+' | Neden: '+local[str(error)]
    return 'Kod: LOCAL_CHECK | Neden: Yerel kontrol başarısız ('+type(error).__name__+').' 


def check_six(positions, orders, reserved, closing):
    active = [p['symbol'] for p in positions if D(p['positionAmt']) != 0]
    entries = [o['symbol'] for o in orders if not closing(o)]
    unseen = set(reserved).difference(active, entries)
    if len(active) + len(entries) + len(unseen) >= 6:
        raise ValueError('MAX_TOTAL_SIX')

class BinanceBroker:
    def __init__(self, key, secret):
        if not key or not secret:
            raise ValueError('MISSING_BINANCE_CREDENTIALS')
        self.key, self.secret = key, secret
        self.cooldown_until = 0
        self.rate_failures = 0

    def request(self, method, path, params=None, signed=True, budget_priority=None):
        import requests
        import hmac
        from urllib.parse import urlencode
        if time.time() < self.cooldown_until:
            raise BrokerError('-1003', not_sent=True)
        from crash_rest_budget import BUDGET, RateDeferred, estimated_weight, priority_for
        params = dict(params or {})
        if request_paused(method, path, params):
            raise BrokerError(WEEKEND_BLOCK_REASON, deferred_reason=WEEKEND_BLOCK_REASON, not_sent=True)
        # Reserve before signing or sending. Local deferrals NEVER issue a
        # Binance request and NEVER masquerade as a successful BUY/TP.
        if budget_priority not in (None, 'protect'):
            raise ValueError('INVALID_BUDGET_PRIORITY')
        # Protection overrides are restricted to verified position/order queries.
        # New BUY and preflight requests cannot consume TP-reserved capacity.
        if budget_priority == 'protect' and not (method == 'GET' and path in (
                '/fapi/v3/positionRisk', '/fapi/v1/openOrders',
                '/fapi/v1/openAlgoOrders', '/fapi/v1/exchangeInfo',
                '/fapi/v1/ticker/bookTicker')):
            raise ValueError('UNSAFE_PROTECTION_PRIORITY')
        try:
            BUDGET.reserve(budget_priority or priority_for(method, path, params),
                           estimated_weight(path, params, method=method), endpoint=method + ':' + path)
        except RateDeferred as deferred:
            raise BrokerError('-1003', deferred_reason=deferred.reason,
                              deferred_seconds=deferred.seconds, not_sent=True) from None
        if signed:
            params.update(timestamp=int(time.time()*1000), recvWindow=5000)
        query = urlencode(params)
        if signed:
            query += '&signature='+hmac.new(self.secret.encode(), query.encode(), hashlib.sha256).hexdigest()
        try:
            response = requests.request(method, 'https://fapi.binance.com'+path+'?'+query,
                headers={'X-MBX-APIKEY': self.key}, timeout=(5, 10))
            try:
                body = response.json()
            except ValueError:
                body = {}
        except Exception as exc:
            # Never log exception text: requests may embed signed URLs or keys.
            print(f'[CRASH BINANCE HTTP DIAG] method={method}; endpoint={path}; '
                  f'kind=transport; exception={type(exc).__name__}; http_status=none', flush=True)
            raise BrokerError('UNKNOWN', uncertain=True) from None
        BUDGET.observe(response.headers, response.status_code,
                       response.headers.get("Retry-After", 0))
        api_code = str(body.get('code', '')) if isinstance(body, dict) else ''
        if response.status_code in (429, 418) or api_code == '-1003':
            self.rate_failures += 1
            delay = min(3600, 120 * 2**min(self.rate_failures-1, 5))
            if response.status_code == 418:
                delay = max(delay, 900)
            try:
                delay = max(delay, float(response.headers.get('Retry-After', 0)))
            except (ValueError, TypeError):
                pass
            ban = re.search(r'ban(?:ned)? until (\d{13})', str(body.get('msg', '')), re.I) if isinstance(body, dict) else None
            if ban:
                delay = max(delay, int(ban.group(1))/1000-time.time()+5)
            self.cooldown_until = time.time()+delay
            raise BrokerError('-1003')
        if response.status_code >= 400:
            code = body.get('code', 'UNKNOWN') if isinstance(body, dict) else 'UNKNOWN'
            print(f'[CRASH BINANCE HTTP DIAG] method={method}; endpoint={path}; '
                  f'kind=http_error; http_status={response.status_code}; '
                  f'api_code={code if str(code).lstrip("-").isdigit() else "UNKNOWN"}', flush=True)
            raise BrokerError(code, uncertain=response.status_code >= 500 or str(code) in ('-1006', '-1007'))
        return body

    def positions(self):
        # Only used by TP-repair scans. Always read LIVE positions.
        result = self.request('GET', '/fapi/v3/positionRisk',
                              budget_priority='protect')
        if not isinstance(result, list):
            raise ValueError('INVALID_POSITION_RESPONSE')
        return result

    def closing_orders(self, symbol):
        normal = self.request('GET', '/fapi/v1/openOrders', {'symbol': symbol},
                              budget_priority='protect')
        algo = self.request('GET', '/fapi/v1/openAlgoOrders', {'symbol': symbol},
                            budget_priority='protect')
        if not isinstance(normal, list) or not isinstance(algo, list):
            raise ValueError('INVALID_ORDER_RESPONSE')
        return normal + algo

    def best_bid(self, symbol):
        result = self.request('GET', '/fapi/v1/ticker/bookTicker', {'symbol': symbol},
                              signed=False, budget_priority='protect')
        return D(result['bidPrice'])

    def repair_tp(self, symbol, qty, price, client_id, position_side="BOTH"):
        # Maker-only: never deliberately sell immediately after a missed target.
        return self.request('POST', '/fapi/v1/order', dict(symbol=symbol, side='SELL', type='LIMIT',
            timeInForce='GTX', quantity=qty, price=price, newClientOrderId=client_id,
            **self.close_params(position_side)))

    def amend_repair_tp(self, symbol, qty, price, client_id, position_side="BOTH"):
        # Only the manual guard's persisted, verified bot TP may be amended.
        if not re.fullmatch(r'cbm[0-9a-f]{26}', str(client_id)):
            raise ValueError('INVALID_OWNED_REPAIR_TP_ID')
        if position_side not in ('BOTH', 'LONG'):
            raise ValueError('INVALID_POSITION_SIDE')
        params = dict(symbol=symbol, side='SELL', quantity=qty, price=price,
                      origClientOrderId=client_id)
        if position_side == 'BOTH':
            params['reduceOnly'] = 'true'
        return self.request('PUT', '/fapi/v1/order', params)

    def protected_info(self, symbol):
        # Only use from an existing-position TP-repair flow.
        return self.info(symbol, budget_priority='protect')

    def info(self, symbol, budget_priority=None):
        # Exchange filters rarely change. Reuse the validated snapshot for
        # 30 minutes instead of downloading ALL symbols for every candidate.
        # Never cache balances, positions, open orders or TP verification.
        now = time.time()
        cached = getattr(self, '_exchange_info_cache', None)
        if cached is None or now >= cached[0]:
            data = self.request('GET', '/fapi/v1/exchangeInfo',
                                signed=False, budget_priority=budget_priority)
            symbols = data.get('symbols') if isinstance(data, dict) else None
            if not isinstance(symbols, list) or not symbols:
                raise ValueError('INVALID_EXCHANGE_INFO')
            lookup = {item['symbol']: item for item in symbols
                      if isinstance(item, dict) and isinstance(item.get('symbol'), str)}
            if not lookup:
                raise ValueError('INVALID_EXCHANGE_INFO')
            self._exchange_info_cache = (now + 1800, lookup)
            cached = self._exchange_info_cache
        return cached[1][symbol]

    @staticmethod
    def close_params(position_side):
        if position_side == 'LONG':
            return {'positionSide': 'LONG'}
        if position_side == 'BOTH':
            return {'positionSide': 'BOTH', 'reduceOnly': 'true'}
        raise ValueError('INVALID_POSITION_SIDE')

    @staticmethod
    def is_closing_order(order):
        # Hedge closes are identified by positionSide + direction, not reduceOnly.
        if order.get('reduceOnly') in (True, 'true') or order.get('closePosition') in (True, 'true'):
            return True
        return ((order.get('positionSide') == 'LONG' and order.get('side') == 'SELL')
                or (order.get('positionSide') == 'SHORT' and order.get('side') == 'BUY'))

    def check_slots(self, active, orders):
        closing = [o for o in orders if self.is_closing_order(o)]
        pending = {o['symbol'] for o in orders if not self.is_closing_order(o)}
        total = len(active | pending)
        limit = getattr(self, 'max_symbols', 5)
        if total >= limit:
            raise ValueError(f'MAX_{limit}_WITH_PENDING_ORDERS | açık={len(active)} giriş={len(pending-active)} toplam={total} kapatma_hariç={len(closing)}')

    def preflight(self, symbol):
        # Preserve ordering and fail-closed checks. Log only stage/endpoint/code,
        # never raw exchange bodies, signed URLs, API keys or order IDs.
        def checked(stage, method, endpoint, params=None):
            try:
                return self.request(method, endpoint, params)
            except Exception as exc:
                code = getattr(exc, 'code', 'LOCAL')
                print(f'[CRASH PREFLIGHT DIAG] symbol={symbol}; stage={stage}; '
                      f'method={method}; endpoint={endpoint}; '
                      f'exception={type(exc).__name__}; code={code}; '
                      f'uncertain={bool(getattr(exc, "uncertain", False))}; '
                      f'not_sent={bool(getattr(exc, "not_sent", False))}', flush=True)
                raise
        dual = checked('01_position_mode', 'GET', '/fapi/v1/positionSide/dual').get('dualSidePosition')
        if type(dual) is not bool:
            raise ValueError('INVALID_POSITION_MODE')
        position_side = 'LONG' if dual else 'BOTH'
        positions = checked('02_positions', 'GET', '/fapi/v3/positionRisk')
        active = {p['symbol'] for p in positions if D(p['positionAmt']) != 0}
        # Reject at the active-position cap before additional REST requests.
        open_cap = getattr(self, 'max_open_positions', 10)
        if len(active) >= min(6,open_cap):
            self.last_capacity_snapshot = dict(open_positions=len(active),
                                               pending_entries=None, at=time.time())
            raise ValueError('MAX_OPEN_POSITIONS_REACHED')
        if symbol in active or len(active) >= getattr(self, 'max_symbols', 5):
            raise ValueError(f"POSITION_EXISTS_OR_MAX_{getattr(self, 'max_symbols', 5)}")
        orders = checked('03_normal_orders', 'GET', '/fapi/v1/openOrders')
        if not isinstance(orders, list):
            raise ValueError('INVALID_OPEN_ORDER_RESPONSE')
        if any(o['symbol'] == symbol for o in orders):
            raise ValueError('EXISTING_SYMBOL_ORDER')
        # Check the independent order cap before legacy combined symbol slots.
        # No need to fetch algo orders if normal entries already fill the cap.
        normal_entry_count = sum(not self.is_closing_order(o) for o in orders)
        if normal_entry_count >= getattr(self, 'max_pending_entries', 15):
            self.last_capacity_snapshot = dict(open_positions=len(active),
                                               pending_entries=normal_entry_count, at=time.time())
            raise ValueError('MAX_PENDING_ENTRY_ORDERS_REACHED')
        self.check_slots(active, orders)
        algo_orders = checked('04_algo_orders', 'GET', '/fapi/v1/openAlgoOrders')
        if not isinstance(algo_orders, list):
            raise ValueError('INVALID_ALGO_ORDER_RESPONSE')
        if any(o['symbol'] == symbol for o in algo_orders):
            raise ValueError('EXISTING_SYMBOL_ALGO_ORDER')
        all_orders = orders + algo_orders
        # Count orders, not unique symbols; exclude reduce-only/closing orders.
        # All existing manual and unidentified opening orders count for safety.
        opening_orders = [o for o in all_orders if not self.is_closing_order(o)]
        self.last_capacity_snapshot = dict(open_positions=len(active),
                                           pending_entries=len(opening_orders),
                                           at=time.time())
        if len(opening_orders) >= getattr(self, 'max_pending_entries', 15):
            raise ValueError('MAX_PENDING_ENTRY_ORDERS_REACHED')
        check_six(positions, all_orders, getattr(self, 'reserved_symbols', ()), self.is_closing_order)
        self.check_slots(active, all_orders)
        # Operator visibility without another REST call or any cancellation.
        # Only explicitly tagged bot BUY orders count as the bot's own pending
        # entries; manual orders and closing/TP orders are never modified.
        bot_pending = [o for o in orders if
                       o.get('side') == 'BUY' and o.get('type') == 'LIMIT' and
                       re.fullmatch(r'cbn[0-9a-f]{24}e',
                                    str(o.get('clientOrderId', '')))]
        print(f'[CRASH ENTRY PREFLIGHT] {symbol}; active_symbols={len(active)}; '
              f'normal_open={len(orders)}; algo_open={len(algo_orders)}; '
              f'bot_pending_buy={len(bot_pending)}; '
              f'symbol_limit={getattr(self, "max_symbols", 5)}; '
              'no orders cancelled', flush=True)
        result = checked('05_leverage', 'POST', '/fapi/v1/leverage', {'symbol': symbol, 'leverage': 10})
        if result.get('leverage') != 10:
            raise ValueError('LEVERAGE_NOT_CONFIRMED')
        return position_side

    def order(self, symbol, client_id):
        return self.request('GET', '/fapi/v1/order', {'symbol': symbol, 'origClientOrderId': client_id})

    def open_entry_orders(self):
        result = self.request('GET', '/fapi/v1/openOrders')
        if not isinstance(result, list):
            raise ValueError('INVALID_ORDER_RESPONSE')
        return result

    def cancel_entry(self, symbol, client_id):
        return self.request('DELETE', '/fapi/v1/order', {'symbol': symbol, 'origClientOrderId': client_id})

    def cancel_owned_tp(self, symbol, client_id):
        # Never cancel an operator's order. The exact bot TP client ID is
        # checked again against persisted trade state before calling this.
        if not re.fullmatch(r'cbn[0-9a-f]{24}t', str(client_id)):
            raise ValueError('INVALID_OWNED_TP_ID')
        return self.request('DELETE', '/fapi/v1/order',
                            {'symbol': symbol, 'origClientOrderId': client_id})

    def buy(self, symbol, p, client_id):
        if p.get('entry_kind') == 'MARKET':
            return self.request('POST', '/fapi/v1/order', dict(
                symbol=symbol, side='BUY', type='MARKET', quantity=p['quantity'],
                newClientOrderId=client_id, newOrderRespType='RESULT',
                positionSide=p.get('position_side', 'BOTH')))
        return self.request('POST', '/fapi/v1/order', dict(symbol=symbol, side='BUY', type='LIMIT',
            timeInForce='IOC' if p.get('entry_kind') == 'IOC' else 'GTC', quantity=p['quantity'], price=p['price'], newClientOrderId=client_id,
            newOrderRespType='RESULT', positionSide=p.get('position_side', 'BOTH')))

    def tp(self, symbol, qty, price, client_id, position_side="BOTH"):
        return self.request('POST', '/fapi/v1/order', dict(symbol=symbol, side='SELL', type='LIMIT',
            timeInForce='GTC', quantity=qty, price=price, newClientOrderId=client_id,
            **self.close_params(position_side)))


# Known informational alerts from older deploys must not become safety locks.
_INFORMATIONAL_PREFIXES = (
    '✅ OTOMATİK TP DOLDU | ',
    '✅ OTOMATİK GİRİŞ + TP DOĞRULANDI | ',
    '⏳ ALIŞ LİMİTİ BEKLİYOR | ',
    'ℹ️ OTOMATİK İŞLEM | ',
    '⏳ OTOMATİK ALIŞ GÖNDERİLMEDİ | ',
    'ℹ️ 8 SAATLİK ALIŞ TAKİBİ | ',
    '✅ KARMA İŞLEM KİLİDİ TEMİZLENDİ | ',
    '✅ TP EMRİ DOĞRULANDI | ',
)


class NightExecutor:
    def __init__(self, directory, broker, deliver, log, clock=time.time, enabled=False, max_daily=20, manual_tp=False):
        self.broker, self.deliver, self.log, self.clock = broker, deliver, log, clock
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, 'crash_night_state.json')
        self.guard = open(self.path+'.lock', 'a')
        try:
            fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state = {'orders': {}, 'outbox': [], 'halt': None}
            marker = self.path+'.initialized'
            if os.path.exists(self.path):
                with open(self.path, encoding='utf-8') as handle:
                    self.state = json.load(handle)
                if not isinstance(self.state.get('orders'), dict) or not isinstance(self.state.get('outbox'), list):
                    raise ValueError('INVALID_EXECUTOR_STATE')
            elif os.path.exists(marker):
                raise ValueError('EXECUTOR_STATE_MISSING')
            for item in self.state['outbox']:
                if isinstance(item, dict) and str(item.get('text', '')).startswith(_INFORMATIONAL_PREFIXES):
                    item['blocks_entries'] = False
            self.state.pop('unverified_day', None)
            self.state.setdefault('symbol_quarantine', {})
            if not isinstance(self.state['symbol_quarantine'], dict):
                raise ValueError('INVALID_SYMBOL_QUARANTINE')
            # Apply new defaults exactly once; later Telegram changes must survive redeploys.
            if not self.state.get('trade_settings_defaults_20261101'):
                self.state['trade_settings'] = {'max_daily': max_daily, 'max_symbols': 20,
                                                'position_usdt': '500'}
                self.state['trade_settings_defaults_20261101'] = True
                self.state['paused'] = not enabled
            else:
                # The configured live auto-trading flag is authoritative on restart.
                # Do not carry a stale paused=True from a previous process into a new deploy.
                # Telegram /otomatik_kapat still pauses entries for the running process.
                self.state['paused'] = not enabled
            # One-time upgrade. Install both protection caps before expanding
            # daily orders; future Telegram modifications survive redeploys.
            if not self.state.get('entry_capacity_limits_20261112'):
                settings = dict(self.state.get('trade_settings') or {})
                settings['max_open_positions'] = 10
                settings['max_pending_entries'] = 15
                if int(max_daily) == 50:
                    settings['max_daily'] = 50
                self.state['trade_settings'] = settings
                self.state['entry_capacity_limits_20261112'] = True
            self.save()
            with open(marker, 'a') as handle:
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            self.guard.close()
            raise
        settings = self.state.get('trade_settings', {})
        self.max_daily = int(settings.get('max_daily', max_daily))
        self.max_symbols = int(settings.get('max_symbols', 20))
        self.broker.max_symbols = self.max_symbols
        self.max_open_positions = int(settings.get('max_open_positions', 10))
        self.max_pending_entries = int(settings.get('max_pending_entries', 15))
        self.broker.max_open_positions = self.max_open_positions
        self.broker.max_pending_entries = self.max_pending_entries
        self.position_usdt = D(str(settings.get('position_usdt', '500')))
        # Live new-order budget uses the fresh READ-ONLY paper account observer.
        # The latest calculated amount survives restart, but stale samples block new BUYs.
        # Feature switch remains off unless explicitly enabled in Render.
        sizing = self.state.get('auto_position_sizing')
        if not isinstance(sizing, dict):
            sizing = {'enabled': True, 'day': None, 'baseline_equity': None,
                      'last_amount': str(self.position_usdt), 'reason': 'WAIT_BASELINE'}
            self.state['auto_position_sizing'] = sizing
            self.save()
        self.next_auto_sizing_check = 0
        self.auto_sizing_pending = False
        try:
            budget_limit = verified_budget_limit(self.position_usdt, sizing)
        except (ValueError, ArithmeticError):
            self.guard.close()
            raise ValueError('INVALID_TRADE_SETTINGS') from None
        if (not 1 <= self.max_symbols <= MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS
                or not 1 <= self.max_daily <= MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS
                or not 1 <= self.max_open_positions <= MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS
                or not 1 <= self.max_pending_entries <= MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS
                or not self.position_usdt.is_finite() or not 1 <= self.position_usdt <= budget_limit):
            self.guard.close()
            raise ValueError('INVALID_TRADE_SETTINGS')
        self.manual_tp_enabled = manual_tp
        self.manual_guard = None
        self.started = clock()
        self.queue = queue.Queue(maxsize=100)
        # Short, in-memory retries ONLY for locally deferred, pre-HTTP
        # preflight. Never retry a BUY whose HTTP request may have reached
        # Binance. On restart an unsent candidate may be safely discarded.
        self.preflight_retries = {}
        self.thread = None
        self.next_poll = 0
        self.next_expiry_scan = 0
        self.next_manual_scan = 0
        self.next_halt_recheck = 0
        self.next_quarantine_scan = 0
        self.next_manual_close_scan = 0
        self.next_lock_audit = 0
        self.next_safety_housekeeping = 0
        self.skip_notice_after = {}
        self.entry_priority_until = 0  # Never longer than original 120s BUY window.
        self.protected_poll = {}
        self.enabled = threading.Event()
        self.armed_at = clock()
        if enabled and not self.state['paused']:
            self.enabled.set()
        self.controls = queue.Queue(maxsize=10)
        self.account_stream = None
        self.account_events = queue.Queue(maxsize=2000)
        self.account_resync = threading.Event()
        self.account_versions = {}
        self.account_resync_after = 0
        self.ws_manual_symbols = set()
        self.ws_manual_after = 0
        # Optional fixed target live coordinator; no orders on construction.
        from profit_lock_live import LiveProfitLock
        self.profit_lock = LiveProfitLock(self)

    def save(self):
        with open(self.path+'.tmp', 'w', encoding='utf-8') as handle:
            json.dump(self.state, handle, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(self.path+'.tmp', self.path)

    def _auto_sizing_on(self):
        return os.getenv('CRASH_AUTO_POSITION_SIZING_ENABLED', '0') == '1'

    def _daily_size_update(self):
        """Once per Paris day, size new orders from live Binance margin equity.

        Manual Telegram amount remains valid until the following midnight.
        Missing/invalid snapshots preserve the existing amount; no change to
        old orders, positions or TP. Rechecks only while rollover is pending.
        """
        self.auto_sizing_pending = False
        if not self._auto_sizing_on():
            return
        from crash_equity_sizing import one_third_amount
        now = self.clock()
        today = day(now)
        state = self.state['auto_position_sizing']
        if not state.get('day'):
            # First activation is not an intraday repricing event.
            state.update(day=today, last_amount=str(self.position_usdt),
                         reason='INITIAL_DAY_PRESERVED')
            self.save()
            self.log('[CRASH AUTO SIZE] activation: current budget preserved until next Paris midnight')
            return
        if state.get('day') == today:
            return
        # Never reprice intraday on a restart or missed midnight.
        if datetime.fromtimestamp(now, ZONE).hour != 0 or datetime.fromtimestamp(now, ZONE).minute >= 10:
            if state.get('missed_live_day') != today:
                state['missed_live_day'] = today
                self.save()
                self.log(f'[CRASH AUTO SIZE] {today} midnight window missed; budget preserved')
            return
        if now < max(self.next_auto_sizing_check, getattr(self.broker, 'cooldown_until', 0)):
            return
        self.next_auto_sizing_check = now + 60
        try:
            account = self.broker.request('GET', '/fapi/v3/account')
            sampled = self.clock()
            if day(sampled) != today or not 0 <= sampled - now <= 30:
                raise ValueError('STALE_ACCOUNT')
            equity = D(str(account['totalMarginBalance']))
            amount = one_third_amount(equity)
        except Exception as exc:
            self.log(f'[CRASH AUTO SIZE] live equity unavailable or invalid ({type(exc).__name__}); budget preserved')
            return
        previous = self.position_usdt
        settings = dict(self.state.get('trade_settings') or {})
        settings['position_usdt'] = str(amount)
        self.state['trade_settings'] = settings
        state.update(day=today, baseline_equity=str(equity),
                     last_amount=str(amount), baseline_at=sampled,
                     reason='LIVE_MARGIN_THIRD_CEILING')
        self.position_usdt = amount
        self.save()
        self.log(f'[CRASH AUTO SIZE] Paris day={today} live_margin_equity={equity} USDT; '
                 f'new BUY budget {previous} -> {amount} USDT; ceil(equity/3); '
                 'once daily; existing orders and TP unchanged')

    def daily_count(self):
        today = day(self.clock())
        raw = sum(o['day'] == today and not o.get('entry_never_sent', False)
                  for o in list(self.state['orders'].values()))
        adjustment = self.state.get('daily_counter_override', {})
        if adjustment.get('day') == today:
            return max(0, adjustment['count'] + raw - adjustment['raw_at_set'])
        return raw

    def summary(self):
        count = self.daily_count()
        stream = self.account_stream.summary() if self.account_stream else 'Hesap WS: baslatilmadi / REST yedek'
        pending_check = sum(o.get('phase') == 'ENTRY_UNKNOWN'
                            for o in self.state['orders'].values())
        quarantined = ','.join(sorted(self.state['symbol_quarantine'])) or 'yok'
        snapshot = getattr(self.broker, 'last_capacity_snapshot', None)
        live_hint = ''
        if isinstance(snapshot, dict):
            pending_str = (str(snapshot.get('pending_entries'))
                           if snapshot.get('pending_entries') is not None else '?')
            checked_at = datetime.fromtimestamp(snapshot['at'], ZONE).strftime('%H:%M')
            live_hint = (f' | son Binance ön kontrol {checked_at}: '
                         f'açık {snapshot["open_positions"]}/{self.max_open_positions}, '
                         f'bekleyen {pending_str}/{self.max_pending_entries}')
        sizing = self.state.get('auto_position_sizing') or {}
        auto_size_text = ('AÇIK: ' + str(sizing.get('day') or 'referans bekleniyor')
                          if self._auto_sizing_on() else 'KAPALI')
        return (f"{'DURDU: '+self.state['halt'] if self.state['halt'] else ('AÇIK' if self.enabled.is_set() else 'KAPALI')} | bugün {count}/{self.max_daily} | sembol sınırı {self.max_symbols} | açık pozisyon limiti {self.max_open_positions} | bekleyen alış limiti {self.max_pending_entries} | pozisyon {self.position_usdt} USDT | sermaye oranlı günlük tutar {auto_size_text} | 10x | 24 saat | giriş mutabakatı: {pending_check} (yerel kayıt) | karantina: {quarantined}{live_hint} | {stream}")

    def apply_control(self, action):
        if action.startswith(('profit_target:', 'profit_pct:')):
            kind, raw = action.split(':', 1)
            try:
                return self.profit_lock.cycle_control(
                    'target' if kind == 'profit_target' else 'pct', raw)
            except (ValueError, ArithmeticError) as exc:
                return '⚠️ ' + str(exc)[:110]
        if action in ('auto_size_on', 'auto_size_off'):
            on = action == 'auto_size_on'
            if not on and os.getenv('CRASH_AUTO_POSITION_SIZING_ENABLED', '0') == '1':
                return '⚠️ Sermayenin üçte biri kuralı Render üzerinden yönetilir.'
            if on and os.getenv('CRASH_AUTO_POSITION_SIZING_ENABLED', '0') != '1':
                return '⚠️ Otomatik sermaye oranı Render ayarında henüz yetkili değil.'
            state = self.state.setdefault('auto_position_sizing', {})
            if on and self.position_usdt > D('1000'):
                return '✅ Sermayenin üçte biri kuralı zaten açık; doğrulanmış günlük tutar korunuyor.'
            if on:
                state.update(enabled=True, day=None, baseline_equity=None,
                             last_amount=str(self.position_usdt),
                             reason='REARM_WAIT_BASELINE')
                self.next_auto_sizing_check = 0
            else:
                state['enabled'] = False
                state['reason'] = 'DISABLED_MANUALLY'
                self.auto_sizing_pending = False
            self.save()
            return ('✅ Günlük sermaye oranlı pozisyon tutarı '
                    + ('AÇIK: ilk gün mevcut tutardan referans alır; '
                       'Paris gece yarısından sonra bir kez günceller.'
                       if on else 'KAPALI: son tutar sabit kalır.')
                    + ' Eski emirler ve TP değişmez.')
        if action.startswith(('limit:', 'amount:', 'symbols:', 'open_limit:', 'pending_limit:')):
            kind, raw = action.split(':', 1)
            try:
                value = D(raw)
                ceiling = {'amount':1000, 'symbols':MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS,
                           'limit':MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS,
                           'open_limit':MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS,
                           'pending_limit':MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS}[kind]
                if not value.is_finite() or not 1 <= value <= ceiling or (kind != 'amount' and value != value.to_integral_value()):
                    raise ValueError('range')
            except (ValueError, ArithmeticError):
                return (f'⚠️ Kullanım: /sembol 1–{MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS}, '
                        f'/limit 1–{MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS} veya '
                        '/tutar 1–1000 (USDT toplam pozisyon, teminat değil), '
                        f'/acik 1–{MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS} veya '
                        f'/bekleyen 1–{MAX_CONFIGURABLE_ENTRIES_OR_SYMBOLS}.')
            settings = dict(self.state.get('trade_settings', {}))
            key = {'limit':'max_daily', 'amount':'position_usdt', 'symbols':'max_symbols',
                   'open_limit':'max_open_positions', 'pending_limit':'max_pending_entries'}[kind]
            settings[key] = str(value) if kind == 'amount' else int(value)
            self.state['trade_settings'] = settings
            if kind == 'amount' and self._auto_sizing_on():
                # Telegram override lasts for today; next midnight uses yesterday's
                # closing equity, never compounds from this manual amount.
                self.state['auto_position_sizing'].update(
                    day=day(self.clock()), last_amount=str(value),
                    reason='MANUAL_AMOUNT_UNTIL_NEXT_DAY')
            self.save()
            if kind == 'limit':
                self.max_daily = int(value)
            elif kind == 'symbols':
                self.max_symbols = int(value)
                self.broker.max_symbols = self.max_symbols
            elif kind == 'open_limit':
                self.max_open_positions = int(value)
                self.broker.max_open_positions = self.max_open_positions
            elif kind == 'pending_limit':
                self.max_pending_entries = int(value)
                self.broker.max_pending_entries = self.max_pending_entries
            else:
                self.position_usdt = value
            return (f'✅ Yeni giriş ayarı kaydedildi. Kullanılan sayaç, mevcut pozisyonlar ve bekleyen emirler değişmedi. Aynı anda sembol sınırı: {self.max_symbols}.\n'+self.summary())
        if action.startswith('counter:'):
            value = action.split(':', 1)[1]
            if not value.isascii() or not value.isdigit() or not 0 <= int(value) <= self.max_daily:
                return f'⚠️ Kullanım: /sayac 0–{self.max_daily}. Bu değer bugünkü kullanılan giriş sayısıdır.'
            today = day(self.clock())
            before = self.daily_count()
            self.state['daily_counter_override'] = dict(day=today, count=int(value),
                raw_at_set=sum(o['day'] == today and not o.get('entry_never_sent', False)
                               for o in self.state['orders'].values()))
            self.save()
            return (f'✅ Günlük kullanılan giriş sayısı: {before} → {int(value)} / {self.max_daily}\n'
                    f'Paris 00:00 itibarıyla yeni gün sayacı 0 olur. Açık/bekleyen emirler değişmedi; aynı anda sembol sınırı: {self.max_symbols}.')
        if action == 'on':
            if self.profit_lock.entries_blocked():
                return '⚠️ Sabit kâr kilidi etkin veya başlangıç verisi doğrulanmadı; yeni alış açılamaz.'
            if self.state['halt']:
                return '⚠️ Açılamadı: '+self.state['halt']+'. Binance pozisyonları ve TP emirleri kontrol edilmeli. Komut hata kilidini kaldırmaz.'
            self.enabled.clear()
            while True:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break
            self.state['paused'] = False
            self.save()
            self.armed_at = self.clock()
            self.enabled.set()
            return ('✅ Otomatik girişler AÇIK. Yalnız yeni giriş geçişleri işlenecek.\n'
                    f'24 saat | 10x | en fazla {self.position_usdt} USDT pozisyon / yaklaşık {self.position_usdt/10} USDT teminat\n'
                    f'Günde en fazla {self.max_daily} giriş denemesi; açık en fazla {self.max_open_positions}, bekleyen en fazla {self.max_pending_entries} emir; toplam sembol sınırı {self.max_symbols}. TP +%1; SL yok.\n'+self.summary())
        if action == 'off':
            self.enabled.clear()
            self.state['paused'] = True
            self.save()
            return '⏸️ Yeni girişler KAPALI. Mevcut pozisyonlar kapatılmadı; TP takibi sürüyor. Daha önce gönderilmiş giriş emri sonuçlanabilir.'
        return self.summary()

    def request_control(self, action):
        if action == 'status':
            return self.summary()
        if action == 'off':
            # Block further preflight/POST checks without waiting for REST reconciliation.
            self.enabled.clear()
        done = threading.Event()
        result = {}
        try:
            self.controls.put_nowait((action, done, result))
        except queue.Full:
            return '⚠️ Komut kuyruğu dolu. /otomatik_durum ile kontrol edin.'
        if not done.wait(20):
            return '⏳ Komut işlenmeyi bekliyor. /otomatik_durum ile sonucu kontrol edin.'
        return result['message']

    def alert(self, text, blocks_entries=True):
        if text.startswith(_INFORMATIONAL_PREFIXES):
            blocks_entries = False
        self.state['outbox'].append({'text': text, 'retry_at': 0, 'blocks_entries': bool(blocks_entries)})
        self.save()

    def halt(self, reason, symbol):
        self.state['halt'] = reason
        self.alert(f'⚠️ OTOMATİK İŞLEM | {symbol}\n{reason}\nYeni girişler durdu. Mevcut pozisyon otomatik kapatılmadı; Binance üzerinden kontrol edin.')

    def quarantine_symbol(self, symbol, reason, order=None):
        """Block new entries for at least 8h; keep normal order/TP checks."""
        now = self.clock()
        q = self.state['symbol_quarantine']
        entry = q.get(symbol)
        created = entry is None
        if created:
            entry = {'reason': reason, 'since': now,
                     'until': now + SYMBOL_ERROR_QUARANTINE_SECONDS}
            q[symbol] = entry
        else:
            if not isinstance(entry, dict):
                raise ValueError('INVALID_SYMBOL_QUARANTINE')
            entry.setdefault('until', float(entry.get('since', now))
                             + SYMBOL_ERROR_QUARANTINE_SECONDS)
            if reason in ('ENTRY_UNVERIFIED', 'TP_UNVERIFIED'):
                entry['reason'] = reason
            else:
                entry.setdefault('reason', reason)
        if order:
            for field in ('entry_id', 'tp_id'):
                if order.get(field):
                    entry[field] = order[field]
        self.save()
        if created:
            self.log(f'[CRASH SYMBOL QUARANTINE 8H] {symbol}; '
                     f'reason={reason}; until={int(entry["until"])}')
        return created

    def quarantine_unverified_tp(self, order, error):
        """Isolate one unsafe TP instead of globally freezing unrelated symbols.

        A failed read is NEVER proof that a position is flat or protected.
        Do not submit/cancel/replace a TP here: an uncertain response may
        conceal an existing closing order. The next poll verifies the exact ID.
        """
        symbol = order['symbol']
        # ENTRY_UNKNOWN is also the normal phase of a verified, unfilled GTC
        # LIMIT BUY. A TP fault on ANOTHER symbol must not turn that pending
        # BUY into a global halt every five minutes. The BUY's own reconcile()
        # handles genuinely uncertain entry responses and raises a halt when
        # signed exchange evidence is missing. Never clear an existing halt
        # here; simply isolate this TP failure to the affected symbol.
        self.quarantine_symbol(symbol, 'TP_UNVERIFIED', order)
        if not order.get('warned'):
            order['warned'] = True
            reason = order.get('tp_submit_error', error_details(error))
            self.alert(
                f'⚠️ TP DOĞRULANAMADI | {symbol}\n{reason}\n'
                'Yalnız bu sembolde yeni alış engellendi; diğer sembollerde '
                'otomatik giriş açık kalır. Mevcut pozisyon kapatılmadı ve '
                'TP yeniden gönderilmedi. Binance üzerinden pozisyonu/TP’yi kontrol edin.',
                blocks_entries=False)
        code = error.code if isinstance(error, BrokerError) else str(error)
        self.log(f'[CRASH TP SYMBOL ISOLATED] {symbol}; code={code}; '
                 f'global_halt={self.state.get("halt") or "none"}; no TP reissue')

    def release_verified_tp(self, order):
        """Release only our matching TP quarantine after authoritative ID proof."""
        symbol = order['symbol']
        peers = [o for o in self.state['orders'].values()
                 if o is not order and o.get('symbol') == symbol
                 and o.get('phase') in ('TP_UNKNOWN', 'PROTECTED')
                 and o.get('warned')]
        quarantine = self.state['symbol_quarantine'].get(symbol)
        if (isinstance(quarantine, dict)
                and quarantine.get('reason') in (
                    'TP_UNVERIFIED', 'ENTRY_UNVERIFIED')
                and quarantine.get('tp_id') == order.get('tp_id')
                and not peers):
            until = float(quarantine.get('until',
                          float(quarantine.get('since', self.clock()))
                          + SYMBOL_ERROR_QUARANTINE_SECONDS))
            if self.clock() >= until:
                del self.state['symbol_quarantine'][symbol]
                self.log(f'[CRASH TP SYMBOL RELEASED] {symbol}; '
                         '8h elapsed and exact TP verified')
                self.alert(f'✅ TP KORUMASI DOĞRULANDI | {symbol}\n'
                           '8 saatlik karantina kaldırıldı.',
                           blocks_entries=False)
            else:
                quarantine['tp_verified_at'] = self.clock()
                self.save()
        order.pop('warned', None)

    def recover_tp_halt_to_quarantine(self):
        """Migrate a persisted TP-only halt to per-symbol protection next cycle.

        An uncertain BUY, unknown affected record or different halt cause
        remains a global stop. Stale queued signals are discarded, never replayed.
        """
        reason = self.state.get('halt')
        if not isinstance(reason, str) or not reason.startswith('TP DOĞRULANAMADI'):
            return False
        records = list(self.state['orders'].values())
        if any(o.get('phase') == 'ENTRY_UNKNOWN' for o in records):
            return False
        unresolved = [o for o in records
                      if o.get('phase') in ('TP_UNKNOWN', 'PROTECTED')
                      and o.get('warned')]
        if (not unresolved or any(
                o.get('phase') == 'TP_UNKNOWN' and not o.get('warned')
                for o in records)
                or any(not o.get('symbol') or not o.get('tp_id')
                       for o in unresolved)):
            return False
        quarantine = self.state['symbol_quarantine']
        for order in unresolved:
            symbol = order['symbol']
            self.quarantine_symbol(symbol, 'TP_UNVERIFIED', order)
        # An old TP halt alert must not silently block unrelated symbols
        # when Telegram delivery is delayed after the safety stop is scoped.
        for item in self.state['outbox']:
            msg = item.get('text', '')
            if (msg.startswith('⚠️ OTOMATİK İŞLEM | ')
                    and 'TP DOĞRULANAMADI' in msg):
                item['blocks_entries'] = False
        self.state['halt'] = None
        self.armed_at = self.clock()
        self.preflight_retries.clear()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        names = ','.join(sorted({o['symbol'] for o in unresolved}))
        self.alert(f'✅ TP KAYNAKLI GENEL KİLİT KALDIRILDI\n'
                   f'İlgili semboller: {names}. Bu semboller TP doğrulanana '
                   'veya pozisyon kapanana kadar alışa kapalı; diğer coinlerde '
                   'otomatik giriş devam edebilir. Eski sinyaller kullanılmayacak.',
                   blocks_entries=False)
        self.log(f'[CRASH TP GLOBAL TO SYMBOL] {names}; no BUY replay; '
                 'entry_unknown=0; manual off preserved')
        return True

    def recover_mixed_halt(self):
        """Resolve simultaneous TP and BUY uncertainty only from live Binance proof.

        Two legacy recovery methods individually reject the other's unknown
        phase. Verify BOTH atomically to avoid a permanent manual-close lock.
        Never send or cancel orders, and never infer flatness from WS deltas.
        """
        reason = self.state.get('halt')
        if not isinstance(reason, str) or not reason.startswith(
                ('TP DOĞRULANAMADI', 'GİRİŞ SONUCU BELİRSİZ')):
            return False
        orders = list(self.state['orders'].values())
        unknown = [o for o in orders if o.get('phase') == 'ENTRY_UNKNOWN']
        tp_affected = [o for o in orders if o.get('warned') and
                       o.get('phase') in ('TP_UNKNOWN', 'PROTECTED', 'DONE')]
        if not unknown or not tp_affected:
            return False
        if (any(not o.get('warned') or not o.get('symbol') or
                not o.get('entry_id') or not o.get('quantity') for o in unknown)
                or any(o.get('phase') == 'TP_UNKNOWN' and not o.get('warned')
                       for o in orders)
                or any(not o.get('symbol') for o in tp_affected)):
            return False

        symbols = {o['symbol'] for o in unknown + tp_affected}
        resolved = []
        try:
            positions = self.broker.positions()
            if not isinstance(positions, list):
                raise ValueError('INVALID_POSITION_RESPONSE')
            for position in positions:
                if position.get('symbol') in symbols and D(str(position['positionAmt'])) != 0:
                    return False
            for symbol in sorted(symbols):
                # Includes regular AND conditional/algo orders.
                open_orders = self.broker.closing_orders(symbol)
                if not isinstance(open_orders, list):
                    raise ValueError('INVALID_ORDER_RESPONSE')
                if open_orders:
                    return False

            for order in unknown:
                try:
                    entry = self.broker.order(order['symbol'], order['entry_id'])
                except BrokerError as error:
                    if error.code == '-2013' and not error.uncertain:
                        resolved.append((order, 'NO_FILL', 'ORDER_NOT_FOUND_FLAT'))
                        continue
                    raise
                if (not isinstance(entry, dict)
                        or entry.get('symbol') != order['symbol']
                        or entry.get('clientOrderId') != order['entry_id']
                        or entry.get('side') != 'BUY'):
                    raise ValueError('ENTRY_IDENTITY_NOT_CONFIRMED')
                status = entry.get('status')
                filled = D(str(entry['executedQty']))
                if filled < 0 or filled > D(str(order['quantity'])):
                    raise ValueError('INVALID_FILLED_QUANTITY')
                if status in ('CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED') and filled == 0:
                    resolved.append((order, 'NO_FILL', 'ORDER_FINAL_ZERO_FILL'))
                elif status in ('FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH') and filled > 0:
                    resolved.append((order, 'CLOSED_EXTERNALLY', 'LIVE_FLAT_AFTER_FILL'))
                else:
                    return False
        except Exception as error:
            code = error.code if isinstance(error, BrokerError) else type(error).__name__
            self.log(f'[CRASH MIXED HALT REVIEW WAIT] code={code}; halt retained')
            return False

        now = self.clock()
        for order, phase, proof in resolved:
            order['phase'] = phase
            order['entry_reconcile_proof'] = proof
            order['flat_confirmed_at'] = now
        for order in tp_affected:
            if order['phase'] != 'DONE':
                order['phase'] = 'CLOSED_EXTERNALLY'
                order['flat_confirmed_at'] = now
                order['close_verification'] = 'LIVE_POSITION_ZERO_NO_OPEN_ORDERS'
        self.state['halt'] = None
        self.armed_at = now
        self.preflight_retries.clear()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.save()
        labels = ', '.join(sorted(symbols))
        self.log(f'[CRASH MIXED HALT CLEARED] {labels}; live flat, no normal/algo '
                 'orders and original BUY client IDs reconciled; old signals discarded')
        self.alert(f'✅ KARMA İŞLEM KİLİDİ TEMİZLENDİ | {labels}\n'
                   'Binance canlı kontrolünde açık pozisyon/emir bulunmadı; '
                   'belirsiz alışlar orijinal emir kimliğiyle doğrulandı. '
                   'TP dolumu varsayılmadı. Otomatik ayar korunuyor, '
                   'yalnız yeni sinyaller işlenebilir.')
        return True

    @staticmethod
    def _flat_from_snapshot(positions, symbols):
        """Fresh, signed exchange position state; any hedge exposure blocks close."""
        if not isinstance(positions, list):
            raise ValueError('INVALID_POSITION_RESPONSE')
        for position in positions:
            if not isinstance(position, dict):
                raise ValueError('INVALID_POSITION_RESPONSE')
            if position.get('symbol') in symbols:
                amount = D(str(position['positionAmt']))
                if not amount.is_finite():
                    raise ValueError('INVALID_POSITION_AMOUNT')
                if amount != 0:
                    return False
        return True

    def _finish_flat_symbol(self, symbol):
        """Finish an operator close without any persistent symbol quarantine.

        Cancel only an EXACT tracked bot TP, confirmed as a reduce-only LIMIT
        SELL and only after a live-flat position snapshot. Operator-created
        orders are never altered; ordinary entry preflight blocks a second
        BUY on their symbol. Any unresolved bot BUY or API ambiguity fails
        closed and is retried at the normal five-minute cadence.
        """
        try:
            if any(o.get('symbol') == symbol and o.get('phase') == 'ENTRY_UNKNOWN'
                   for o in self.state['orders'].values()):
                self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; ENTRY_UNKNOWN')
                return None
            if not self._flat_from_snapshot(self.broker.positions(), {symbol}):
                self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; POSITION_OPEN')
                return None
            opened = self.broker.closing_orders(symbol)
            if not isinstance(opened, list):
                raise ValueError('INVALID_ORDER_RESPONSE')
            tracked = {
                o.get('tp_id'): o for o in self.state['orders'].values()
                if o.get('symbol') == symbol and o.get('tp_id')
            }
            own_tps = []
            for live in opened:
                if (not isinstance(live, dict) or live.get('symbol') != symbol
                        or live.get('side') not in ('BUY', 'SELL')):
                    self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; INVALID_LIVE_ORDER')
                    return None
                cid = str(live.get('clientOrderId', ''))
                if live['side'] == 'BUY' and re.fullmatch(r'cbn[0-9a-f]{24}e', cid):
                    self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; BOT_BUY_STILL_OPEN')
                    return None
                tracked_tp = tracked.get(cid)
                if tracked_tp is not None:
                    position_side = tracked_tp.get('position_side', 'BOTH')
                    if (live.get('side') != 'SELL'
                            or live.get('type') != 'LIMIT'
                            or live.get('status') not in ('NEW', 'PARTIALLY_FILLED')
                            or live.get('positionSide', 'BOTH') != position_side
                            or (position_side == 'BOTH'
                                and live.get('reduceOnly') not in (True, 'true'))
                            or not re.fullmatch(r'cbn[0-9a-f]{24}t', cid)
                            or D(str(live.get('price', 'NaN'))) != D(str(tracked_tp.get('tp', 'NaN')))
                            or D(str(live.get('origQty', 'NaN'))) != D(str(tracked_tp.get('filled_qty', 'NaN')))):
                        self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; '
                                 'TRACKED_TP_PROPERTIES_MISMATCH')
                        return None
                    own_tps.append(cid)
            if own_tps:
                # Recheck before touching ONLY the exact orphaned bot TP.
                if not self._flat_from_snapshot(self.broker.positions(), {symbol}):
                    self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; POSITION_CHANGED')
                    return None
                for cid in own_tps:
                    try:
                        self.broker.cancel_owned_tp(symbol, cid)
                    except Exception as error:
                        # The DELETE result could be lost; never assume it
                        # succeeded. A fresh open-order query below decides.
                        code = error.code if isinstance(error, BrokerError) else type(error).__name__
                        self.log(f'[CRASH MANUAL TP CANCEL CHECK] {symbol}; code={code}')
                opened = self.broker.closing_orders(symbol)
                if not isinstance(opened, list):
                    raise ValueError('INVALID_ORDER_RESPONSE')
                if any(not isinstance(o, dict) or o.get('symbol') != symbol
                       or o.get('side') not in ('BUY', 'SELL') for o in opened):
                    raise ValueError('INVALID_ORDER_RESPONSE')
                if any(o.get('clientOrderId') in own_tps for o in opened):
                    self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; BOT_TP_STILL_OPEN')
                    return None
                # Do not permit a newly surfaced bot BUY to be overlooked.
                if any(o.get('side') == 'BUY' and re.fullmatch(
                        r'cbn[0-9a-f]{24}e', str(o.get('clientOrderId', '')))
                       for o in opened):
                    self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; BOT_BUY_STILL_OPEN')
                    return None
            if not self._flat_from_snapshot(self.broker.positions(), {symbol}):
                self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; POSITION_CHANGED')
                return None
            remaining = len(opened)
            if own_tps:
                self.log(f'[CRASH MANUAL TP CLEANUP] {symbol}; '
                         f'cancel_verified={len(own_tps)}; other_orders={remaining}')
            if remaining:
                self.log(f'[CRASH MANUAL ORDERS KEPT] {symbol}; count={remaining}; '
                         'operator orders untouched; ordinary preflight blocks duplicate BUY')
            return remaining
        except Exception as error:
            code = error.code if isinstance(error, BrokerError) else type(error).__name__
            self.log(f'[CRASH MANUAL CLOSE WAIT] {symbol}; VERIFY_FAILED={code}')
            return None

    def review_quarantined_symbols(self):
        """Release after 8h only if live position and bot order risk is gone.

        Never retire an unresolved BUY merely because the timer expired.
        Existing TP/entry reconciliation continues during quarantine.
        """
        for symbol, q in list(self.state['symbol_quarantine'].items()):
            if not isinstance(q, dict):
                raise ValueError('INVALID_SYMBOL_QUARANTINE')
            since = float(q.get('since', self.clock()))
            until = float(q.get('until',
                               since + SYMBOL_ERROR_QUARANTINE_SECONDS))
            if self.clock() < until:
                continue
            if any(o.get('symbol') == symbol and
                   o.get('phase') == 'ENTRY_UNKNOWN'
                   for o in self.state['orders'].values()):
                continue
            remaining = self._finish_flat_symbol(symbol)
            if remaining is None:
                continue
            for order in self.state['orders'].values():
                if order.get('symbol') != symbol:
                    continue
                if order.get('phase') in ('TP_UNKNOWN', 'PROTECTED'):
                    # Exchange proved flat, not that TP definitely filled.
                    order['phase'] = 'CLOSED_EXTERNALLY'
                    order['flat_confirmed_at'] = self.clock()
                    order['close_verification'] = (
                        'LIVE_POSITION_ZERO_MANUAL_ORDERS_KEPT'
                        if remaining else 'LIVE_POSITION_ZERO_NO_OPEN_ORDERS')
                elif (order.get('phase') == 'CLOSED_EXTERNALLY'
                      and order.get('close_verification') ==
                      'LIVE_POSITION_ZERO_QUARANTINED'):
                    order['close_verification'] = (
                        'LIVE_POSITION_ZERO_MANUAL_ORDERS_KEPT'
                        if remaining else 'LIVE_POSITION_ZERO_NO_OPEN_ORDERS')
            del self.state['symbol_quarantine'][symbol]
            self.save()
            self.log(f'[CRASH SYMBOL QUARANTINE RELEASED] {symbol}; '
                     f'8h elapsed; verified flat; manual_orders={remaining}')
            self.alert(f'✅ 8 SAATLİK KARANTİNA BİTTİ | {symbol}\n'
                       'Canlı Binance pozisyonu ve bot emirleri kontrol edildi. '
                       'Yeni sinyaller normal ön kontrolden geçer.',
                       blocks_entries=False)

    def recover_closed_tp_halt(self):
        """Resolve a stale TP-only global halt without creating quarantines.

        Only a Binance-confirmed flat affected symbol is settled. Any open,
        unverified, or partially closed position and any bot BUY uncertainty
        preserve the safety stop; manually placed orders are NOT cancelled.
        """
        reason = self.state.get('halt')
        if not isinstance(reason, str) or not reason.startswith('TP DOĞRULANAMADI'):
            return False
        orders = list(self.state['orders'].values())
        if any(o.get('phase') == 'ENTRY_UNKNOWN' for o in orders):
            self.log('[CRASH TP HALT BLOCK] ENTRY_UNKNOWN; original BUY not reconciled')
            return False
        affected = [o for o in orders if o.get('warned') and
                    (o.get('phase') in ('TP_UNKNOWN', 'PROTECTED', 'DONE')
                     or (o.get('phase') == 'CLOSED_EXTERNALLY' and
                         o.get('close_verification') in (
                             'LIVE_POSITION_ZERO_NO_OPEN_ORDERS',
                             'LIVE_POSITION_ZERO_QUARANTINED',
                             'LIVE_POSITION_ZERO_MANUAL_ORDERS_KEPT'))) and
                    isinstance(o.get('symbol'), str) and o['symbol']]
        if not affected:
            self.log('[CRASH TP HALT BLOCK] NO_VERIFIABLE_AFFECTED_ORDER')
            return False
        if any(o.get('phase') == 'TP_UNKNOWN' and not o.get('warned') for o in orders):
            self.log('[CRASH TP HALT BLOCK] UNWARNED_TP_UNKNOWN')
            return False
        remaining_by_symbol = {}
        symbols = sorted({o['symbol'] for o in affected})
        for symbol in symbols:
            remaining = self._finish_flat_symbol(symbol)
            if remaining is None:
                self.log(f'[CRASH TP HALT BLOCK] {symbol}; CLOSE_NOT_VERIFIED')
                return False
            remaining_by_symbol[symbol] = remaining

        now = self.clock()
        for order in affected:
            if order['phase'] != 'DONE':
                order['phase'] = 'CLOSED_EXTERNALLY'
                order['flat_confirmed_at'] = now
                order['close_verification'] = (
                    'LIVE_POSITION_ZERO_MANUAL_ORDERS_KEPT'
                    if remaining_by_symbol[order['symbol']]
                    else 'LIVE_POSITION_ZERO_NO_OPEN_ORDERS')
        for symbol in symbols:
            self.state['symbol_quarantine'].pop(symbol, None)
        self.state['halt'] = None
        self.armed_at = now
        self.preflight_retries.clear()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.save()
        self.log(f'[CRASH TP HALT CLEARED] manual-close verified: '
                 f'{",".join(symbols)}; no quarantine; '
                 f'manual_orders={sum(remaining_by_symbol.values())}; '
                 'old signals discarded; executor on/off setting unchanged')
        note = (f'✅ MANUEL KAPANIŞ TAMAMLANDI | {",".join(symbols)}\n'
                'Binance pozisyonları sıfır doğrulandı. Botun kalan TP emri varsa '
                'temizlendi; manuel emirler korunuyor. Karantina oluşturulmadı. '
                'Otomatik ayar ve yeni sinyal kuralları değişmedi.')
        threading.Thread(target=self._deliver_skip_notice, args=(note,),
                         name='crash-manual-close-verified', daemon=True).start()
        return True

    @staticmethod
    def _matching_open_unfilled_buy(order, opened):
        """Verify a LIVE, unfilled original bot BUY; never infer from -2013."""
        if (not isinstance(opened, list) or len(opened) != 1
                or not isinstance(opened[0], dict)):
            return False
        entry = opened[0]
        try:
            return (entry.get('symbol') == order['symbol']
                    and entry.get('clientOrderId') == order['entry_id']
                    and entry.get('side') == 'BUY'
                    and entry.get('type') == 'LIMIT'
                    and entry.get('status') == 'NEW'
                    and entry.get('positionSide', 'BOTH') ==
                        order.get('position_side', 'BOTH')
                    and D(str(entry['executedQty'])) == 0
                    and D(str(entry['origQty'])) == D(str(order['quantity']))
                    and D(str(entry['price'])) == D(str(order['price'])))
        except (KeyError, TypeError, ValueError, ArithmeticError):
            return False

    def _entry_live_proof(self, order):
        """Return PENDING/ABSENT/UNSAFE from signed LIVE account data.

        Only the exact original unfilled bot BUY is an acceptable pending
        order. No position, partial fill, other order, or unreliable response
        may be inferred to be safe. Includes both normal and algo orders.
        """
        if not self._flat_from_snapshot(self.broker.positions(),
                                        {order['symbol']}):
            return 'UNSAFE'
        opened = self.broker.closing_orders(order['symbol'])
        if not isinstance(opened, list):
            raise ValueError('INVALID_ORDER_RESPONSE')
        if not opened:
            return 'ABSENT'
        if self._matching_open_unfilled_buy(order, opened):
            return 'PENDING'
        return 'UNSAFE'

    def _pending_buy_confirmed_live(self, order):
        return self._entry_live_proof(order) == 'PENDING'

    def _observe_missing_entry(self, order):
        """Retire only after two *separate* flat+empty signed checks.

        Binance -2013 alone does not prove the BUY never filled. Keep a
        terminal category that makes no unsupported fill/P&L assertion.
        Position and open-order preflight continue to prevent duplicate BUYs.
        """
        now = self.clock()
        first = order.get('entry_missing_first_seen_at')
        if first is None or not 0 <= now - float(first) <= ENTRY_TTL_SECONDS:
            order['entry_missing_first_seen_at'] = now
            order['entry_lookup_retry_at'] = now + MISSING_ENTRY_CONFIRM_SECONDS
            self.save()
            self.log(f'[CRASH ENTRY ABSENT FIRST CHECK] {order["symbol"]}; '
                     'live flat + no normal/algo orders; recheck required')
            return
        if now - float(first) < MISSING_ENTRY_CONFIRM_SECONDS:
            order['entry_lookup_retry_at'] = (
                float(first) + MISSING_ENTRY_CONFIRM_SECONDS)
            self.save()
            return
        order['phase'] = 'ENTRY_NOT_FOUND_FLAT'
        order['entry_reconcile_proof'] = 'TWO_SIGNED_FLAT_NO_OPEN_ORDERS_ID_NOT_FOUND'
        order['flat_confirmed_at'] = now
        order.pop('entry_missing_first_seen_at', None)
        order.pop('entry_lookup_retry_at', None)
        order.pop('warned', None)
        self.save()
        self.log(f'[CRASH ENTRY HOUSEKEEPING CLEARED] {order["symbol"]}; '
                 'original BUY not found twice; flat + no orders confirmed; '
                 'fill/PnL NOT assumed; no order submitted or cancelled')
        threading.Thread(target=self._deliver_skip_notice,
                         args=(f'ℹ️ ESKİ ALIŞ KAYDI KONTROL EDİLDİ | '
                               f'{order["symbol"]}\n'
                               'Binance iki ayrı kontrolde pozisyon ve açık emir '
                               'göstermedi. Eski emir bulunamadı; gerçekleştiği '
                               'veya hiç dolmadığı varsayılmadı. Yeni emir '
                               'gönderilmedi veya iptal edilmedi.',),
                         name='crash-entry-housekeeping-notice',
                         daemon=True).start()

    def safety_housekeeping(self):
        """Periodic daytime/nighttime check, independent of fresh signals.

        Do not add high-weight REST calls: normal five-minute reconciles,
        TP repairs and halt recovery already perform signed verification.
        This audit runs even when entries are manually disabled or halted,
        without changing either the setting or an unresolved safety stop.
        """
        unknown = sum(o.get('phase') == 'ENTRY_UNKNOWN'
                      for o in self.state['orders'].values())
        unprotected = sum(o.get('phase') == 'TP_UNKNOWN'
                          for o in self.state['orders'].values())
        self.log(f'[CRASH SAFETY HOUSEKEEPING 5M] '
                 f'halt={self.state.get("halt") or "none"}; '
                 f'entry_unknown={unknown}; tp_unknown={unprotected}; '
                 f'auto_enabled={self.enabled.is_set()}; '
                 'live checks continue via existing reconciliation; '
                 'no blind unlock, no extra REST')

    def migrate_legacy_entry_halt_to_quarantine(self):
        """Replace old persisted BUY halt by per-symbol isolation, no BUY replay.

        Do not migrate unrelated EXECUTOR_ERROR or account state errors.
        Uncertain entries remain in their original phase until reconciliation.
        """
        reason = self.state.get('halt')
        if not isinstance(reason, str) or not reason.startswith(
                'GİRİŞ SONUCU BELİRSİZ'):
            return False
        pending = [o for o in self.state['orders'].values()
                   if o.get('phase') in ('ENTRY_UNKNOWN', 'TP_UNKNOWN')]
        if any(not o.get('symbol') for o in pending):
            return False
        if not pending and not self.state['symbol_quarantine']:
            return False
        for order in pending:
            self.quarantine_symbol(
                order['symbol'],
                'ENTRY_UNVERIFIED' if order['phase'] == 'ENTRY_UNKNOWN'
                else 'TP_UNVERIFIED', order)
            order['warned'] = True
        # Previously queued error notification must not remain a hidden lock.
        for item in self.state['outbox']:
            msg = item.get('text', '')
            if (msg.startswith('⚠️ OTOMATİK İŞLEM | ')
                    and 'GİRİŞ SONUCU BELİRSİZ' in msg):
                item['blocks_entries'] = False
        self.state['halt'] = None
        self.armed_at = self.clock()
        self.preflight_retries.clear()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.save()
        symbols = ','.join(sorted(set(o['symbol'] for o in pending)
                                  | set(self.state['symbol_quarantine'])))
        self.log(f'[CRASH LEGACY ENTRY HALT ISOLATED] {symbols}; '
                 'no BUY replay, 8h quarantine')
        self.alert(f'✅ GENEL GİRİŞ KİLİDİ SEMBOL KARANTİNASINA ÇEVRİLDİ\n'
                   f'Karantina: {symbols}. En az 8 saat; belirsiz alış ve '
                   'TP doğrulanmadan ilgili coinde yeni alış olmaz. '
                   'Diğer coinlerin yeni sinyalleri devam eder.',
                   blocks_entries=False)
        return True

    def recover_unknown_entry_halt(self):
        """Clear stale global BUY halt when every unknown symbol is safely verified.

        Already-pending, unfilled LIMIT BUYs are *normal*, not failed orders:
        retain their original IDs/phase and normal expiry/TP monitoring. A
        missing order may be settled only after signed flat + no open orders.
        Any exposure, partially filled BUY, unmatched order, or API ambiguity
        retains the global safety stop. No new or duplicate orders are sent.
        """
        reason = self.state.get('halt')
        if not isinstance(reason, str) or not reason.startswith('GİRİŞ SONUCU BELİRSİZ'):
            return False
        records = list(self.state['orders'].values())
        unknown = [o for o in records if o.get('phase') == 'ENTRY_UNKNOWN']
        if (not unknown or any(not o.get('symbol') or not o.get('entry_id')
                               or not o.get('quantity') or not o.get('price')
                               for o in unknown)
                or any(o.get('phase') == 'TP_UNKNOWN' for o in records)):
            return False
        symbols = {o['symbol'] for o in unknown}
        resolved = []
        try:
            if not self._flat_from_snapshot(self.broker.positions(), symbols):
                return False
            open_by_symbol = {}
            for symbol in sorted(symbols):
                opened = self.broker.closing_orders(symbol)
                if not isinstance(opened, list):
                    raise ValueError('INVALID_ORDER_RESPONSE')
                open_by_symbol[symbol] = opened
                # An unrelated entry, TP or operator order here makes the
                # original BUY ambiguous. Do not clear the entire hold.
                tracked = [o for o in unknown if o['symbol'] == symbol]
                if opened:
                    if (len(tracked) != 1
                            or not self._matching_open_unfilled_buy(
                                tracked[0], opened)):
                        return False
            for order in unknown:
                pending = bool(open_by_symbol[order['symbol']])
                try:
                    entry = self.broker.order(order['symbol'], order['entry_id'])
                except BrokerError as error:
                    if error.code == '-2013' and not error.uncertain:
                        if pending:
                            resolved.append((order, 'ENTRY_UNKNOWN',
                                             'ORIGINAL_BUY_OPEN_UNFILLED'))
                        else:
                            resolved.append((order, 'NO_FILL',
                                             'ORDER_NOT_FOUND_FLAT'))
                        continue
                    raise
                if (not isinstance(entry, dict)
                        or entry.get('symbol') != order['symbol']
                        or entry.get('clientOrderId') != order['entry_id']
                        or entry.get('side') != 'BUY'):
                    raise ValueError('ENTRY_IDENTITY_NOT_CONFIRMED')
                status = entry.get('status')
                filled = D(str(entry['executedQty']))
                if filled < 0 or filled > D(str(order['quantity'])):
                    raise ValueError('INVALID_FILLED_QUANTITY')
                if status == 'NEW' and filled == 0 and pending:
                    resolved.append((order, 'ENTRY_UNKNOWN',
                                     'ORIGINAL_BUY_OPEN_UNFILLED'))
                elif (status in ('CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH',
                                 'REJECTED') and filled == 0 and not pending):
                    resolved.append((order, 'NO_FILL', 'ORDER_FINAL_ZERO_FILL'))
                elif (status in ('FILLED', 'CANCELED', 'EXPIRED',
                                 'EXPIRED_IN_MATCH') and filled > 0
                      and not pending):
                    resolved.append((order, 'CLOSED_EXTERNALLY',
                                     'LIVE_FLAT_AFTER_FILL'))
                else:
                    return False
        except Exception as error:
            code = error.code if isinstance(error, BrokerError) else type(error).__name__
            self.log(f'[CRASH ENTRY HALT REVIEW WAIT] code={code}; safety hold retained')
            return False
        now = self.clock()
        for order, phase, proof in resolved:
            order['phase'] = phase
            order['entry_reconcile_proof'] = proof
            if phase == 'ENTRY_UNKNOWN':
                order['warned'] = False
                order['entry_pending_verified_at'] = now
            else:
                order['flat_confirmed_at'] = now
        self.state['halt'] = None
        self.armed_at = now
        self.preflight_retries.clear()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.save()
        labels = ', '.join(sorted(symbols))
        waiting = sum(phase == 'ENTRY_UNKNOWN' for _, phase, _ in resolved)
        self.log(f'[CRASH ENTRY HALT CLEARED] {labels}; '
                 f'pending_verified={waiting}; flat verified; '
                 'open original BUYs remain tracked; old signals discarded')
        self.alert(f'✅ BELİRSİZ ALIŞ KİLİDİ TEMİZLENDİ | {labels}\n'
                   f'Binance canlı doğrulaması tamamlandı. Bekleyen orijinal '
                   f'alış: {waiting}. Hiçbir emir yeniden gönderilmedi veya '
                   'iptal edilmedi. Yeni sinyal ve güvenlik kontrolleri korunuyor.')
        return True

    def deliver_pending(self):
        if not self.state['outbox']:
            return
        ready = [(idx, item) for idx, item in enumerate(self.state['outbox'])
                 if self.clock() >= item['retry_at']]
        if not ready:
            return
        index, item = min(ready, key=lambda pair: not pair[1].get('blocks_entries', True))
        item['retry_at'] = self.clock()+300
        self.save()
        try:
            receipt = self.deliver(item['text'])
        except Exception as error:
            self.log(f'[CRASH TELEGRAM DELIVERY] error={type(error).__name__}; queued=1')
            return
        if isinstance(receipt, dict) and receipt.get('ok'):
            self.state['outbox'].pop(index)
            self.save()
        else:
            error = str(receipt.get('error', 'UNKNOWN')) if isinstance(receipt, dict) else 'INVALID_RECEIPT'
            # Only status/type, never raw request URL or token.
            code = error.split(':', 1)[0].split(' ', 1)[0]
            self.log(f'[CRASH TELEGRAM DELIVERY] error={code if re.fullmatch(r"[A-Za-z0-9_]+", code) else "UNKNOWN"}; queued=1')
        # Only an unacknowledged safety alert blocks new entries.

    def _deliver_skip_notice(self, message):
        """Informational only: never persist as an entry-blocking safety alert."""
        try:
            receipt = self.deliver(message)
            if not receipt.get('ok'):
                self.log('[CRASH ENTRY SKIP NOTICE] Telegram unavailable; '
                         'safety outbox unchanged')
        except Exception as error:
            self.log(f'[CRASH ENTRY SKIP NOTICE ERR] {type(error).__name__}')

    def entry_skip(self, symbol, reason):
        """Always log rejection; send optional deduplicated, nonblocking notice."""
        self.log(f'[CRASH ENTRY SKIP] {symbol}; reason={reason}; '
                 f'daily={self.daily_count()}/{self.max_daily}; '
                 f'halt={bool(self.state.get("halt"))}; outbox={len(self.state["outbox"])}')
        notices = {
            'AUTO_OFF': 'Otomatik alım kapalı.',
            'SIGNAL_BEFORE_ARM': 'Sinyal otomatik alım açılmadan önce oluşturuldu.',
            'DAILY_LIMIT': 'Günlük giriş sınırı doldu.',
            'EXISTING_ORDER': 'Aynı coinde açık/sonuçlanmamış giriş veya pozisyon kaydı var. Çift alış engellendi.',
            'SIGNAL_EXPIRED': 'Sinyalin 120 saniyelik güvenli giriş süresi doldu.',
            'SIGNAL_CANDIDATE_EXPIRED': 'Adayın oluşturulmasının üzerinden 120 saniye geçti.',
            'SIGNAL_EXPIRED_AFTER_PREFLIGHT': 'Binance ön kontrolü sürerken 120 saniyelik süre doldu.',
            'QUEUE_FULL': 'Otomatik giriş kuyruğu dolu.',
            'SYMBOL_QUARANTINED': 'Bu coin 8 saatlik güvenlik karantinasında.',
            'ALERT_PENDING': 'İşlemi engelleyen güvenlik uyarısı henüz tamamlanmadı.',
            'TRACKING_INACTIVE': 'Sanal giriş takibi artık aktif değil.',
            'RISK_BLOCKED': '4 risk kriteri, eski veya eksik risk değerlendirmesi nedeniyle giriş yasak.',
            'NEW_LOWS_4H_BLOCKED': 'Son 4 saatte 4 veya daha fazla yeni dip; giriş yasak.',
            'NEW_LOWS_4H_MISSING': 'Son 4 saatlik yeni dip sayısı bilinmiyor; giriş yasak.',
            'OPEN_LIMIT_REACHED': 'Açık pozisyon limiti doldu. Yeni BUY gönderilmedi.',
            'PENDING_LIMIT_REACHED': 'Bekleyen giriş emri limiti doldu. Yeni BUY gönderilmedi.',
        }
        # A safety halt already has its own durable warning. Do NOT put
        # optional skip notices into the blocking outbox: a failed Telegram
        # delivery must not block tomorrow's otherwise valid new entries.
        # Limit notices are global (once per 30m), not per rejected coin.
        key = ('_CAPACITY_' if reason in ('OPEN_LIMIT_REACHED',
                                          'PENDING_LIMIT_REACHED') else symbol, reason)
        blocking_alert = any(item.get('blocks_entries', True)
                             for item in self.state['outbox'])
        if (reason in notices and not blocking_alert
                and self.clock() >= self.skip_notice_after.get(key, 0)):
            # Keep at most one reminder per symbol+reason/30m. One blocked
            # coin must never hide a different coin's missed BUY explanation.
            self.skip_notice_after[key] = self.clock() + LOCK_AUDIT_SECONDS
            if len(self.skip_notice_after) > 500:
                self.skip_notice_after = {
                    k: until for k, until in self.skip_notice_after.items()
                    if until > self.clock()}
            message = (f'⏸️ OTOMATİK ALIŞ YAPILMADI | {symbol}\n'
                       f'Kod: {reason}\nNeden: {notices[reason]}\n'
                       'Yeni/tekrar alış emri GÖNDERİLMEDİ. '
                       'Mevcut emirler ve TP koruması değiştirilmedi.')
            threading.Thread(target=self._deliver_skip_notice,
                             args=(message,), name='crash-entry-skip-notice',
                             daemon=True).start()

    def live_entry_priority_active(self):
        """Read-only signal to pause optional research, not protective checks."""
        now = self.clock()
        return (self.enabled.is_set() and not self.state.get('halt')
                and (now < self.entry_priority_until
                     or any(now < float(retry['observed_at']) + 120
                            for retry in self.preflight_retries.values())))

    def submit(self, record, observed_at):
        symbol = record.get('symbol', 'UNKNOWN')
        if entry_paused(self.clock()):
            self.entry_skip(symbol, WEEKEND_BLOCK_REASON)
            return False
        # Crash-only gate; Bull formation entries are unaffected.
        if record.get('strategy') not in (
                bull_entry.STRATEGY, bull_entry.MORNING_STAR_STRATEGY, bull_entry.MORNING_STAR_15M_STRATEGY, bull_entry.BULL_BOUNCE_STRATEGY,
                bull_entry.BULL_1H_STRATEGY, bull_entry.BYBIT25, bull_entry.v2.VERSION):
            reason = crash_entry_gate(record, self.clock())
            if reason:
                self.entry_skip(symbol, reason)
                return False
        if self.profit_lock.entries_blocked():
            self.entry_skip(symbol, 'PROFIT_TARGET_LOCK')
            return False
        if symbol in self.profit_lock.closing_symbols():
            self.entry_skip(symbol, 'PROFIT_CLOSING_SYMBOL')
            return False
        if not self.enabled.is_set():
            self.entry_skip(symbol, 'AUTO_OFF')
            return False
        if observed_at < self.armed_at:
            self.entry_skip(symbol, 'SIGNAL_BEFORE_ARM')
            return False
        try:
            self.queue.put_nowait((dict(record), observed_at))
            # Only the original age-limited candidate pauses optional data
            # downloads. No retries of stale or uncertain exchange orders.
            self.entry_priority_until = max(
                self.entry_priority_until,
                min(float(observed_at) + 120, self.clock() + 120))
            return True
        except queue.Full:
            self.entry_skip(symbol, 'QUEUE_FULL')
            return False

    def submit_bull(self, record):
        """New Bull candidates share the single existing account entry queue."""
        if not bull_entry.strategy_enabled(record) or bull_entry.fraction(record, self.clock()) is None:
            return False
        if not self.enabled.is_set():
            return False
        # No Telegram request on the scanner or entry path. The executor
        # publishes its confirmed BUY/TP or rejection outcome separately.
        return self.submit(record, record["created_at"])

    def enter(self, record, observed_at):
        from crash_policy import supported_symbol
        from crash_failure_shadow import entry_block_reason, position_fraction, SIZING_VERSION
        now = self.clock()
        sid, symbol = record.get('signal_id'), record.get('symbol')
        is_bull = record.get('strategy') in (bull_entry.STRATEGY, bull_entry.MORNING_STAR_STRATEGY, bull_entry.MORNING_STAR_15M_STRATEGY, bull_entry.BULL_BOUNCE_STRATEGY, bull_entry.BULL_1H_STRATEGY, bull_entry.BYBIT25, bull_entry.v2.VERSION)
        is_st25 = record.get('strategy') == bull_entry.BYBIT25
        is_bull_limit = bull_limit_strategy(record)
        signal_reference = None
        crash_gate = None if is_bull else crash_entry_gate(record, now)
        reason = (
            WEEKEND_BLOCK_REASON if entry_paused(now) else
            crash_gate if crash_gate else
            'PROFIT_TARGET_LOCK' if self.profit_lock.entries_blocked() else
            'PROFIT_CLOSING_SYMBOL' if symbol in self.profit_lock.closing_symbols() else
            'AUTO_OFF' if not self.enabled.is_set() else
            'SIGNAL_BEFORE_ARM' if observed_at < self.armed_at else
            'INVALID_SIGNAL' if not sid or not supported_symbol(symbol) else
            'HALTED' if self.state['halt'] else
            'SYMBOL_QUARANTINED' if symbol in self.state['symbol_quarantine'] else
            'ALERT_PENDING' if any(item.get('blocks_entries', True)
                                   for item in self.state['outbox']) else
            'SIGNAL_EXPIRED' if not 0 <= now-observed_at <= 120 or observed_at < self.started else
            'SIGNAL_CANDIDATE_EXPIRED' if isinstance(record.get('created_at'), (int, float))
                and not 0 <= now-record['created_at'] <= 120 else
            'BULL_DISABLED_OR_INVALID' if is_bull and (not bull_entry.strategy_enabled(record) or bull_entry.fraction(record, now) is None) else
            'V2_NOT_APPROVED' if not is_bull and (record.get('v2_status') != 'STRONG_V2'
                or (record.get('v2_sent') is not True and record.get('v2_live_dispatched') is not True)) else
            'TRACKING_INACTIVE' if not is_bull and record.get('tracking_status') not in ('WAIT_ENTRY', 'OPEN') else
            'DUPLICATE_SIGNAL' if sid in self.state['orders'] else None)
        if reason:
            self.entry_skip(symbol, reason)
            return
        # Four concurrent risk flags or incomplete/old assessment fail closed.
        # 0/1 full, 2 half, 3 thirty percent; existing orders stay unchanged.
        # This is an entry-only decision. Existing orders/TPs are untouched.
        risk_block = None if is_bull else entry_block_reason(record)
        fraction = bull_entry.fraction(record, now) if is_bull else position_fraction(record)
        if risk_block or fraction is None or fraction <= 0:
            self.log(f'[CRASH RISK ENTRY SKIP] {symbol}: {risk_block or "INVALID_RISK_FRACTION"}')
            self.entry_skip(symbol, risk_block if risk_block in ('NEW_LOWS_4H_BLOCKED', 'NEW_LOWS_4H_MISSING')
                            else 'RISK_BLOCKED')
            return
        configured_usdt = self.position_usdt
        try:
            max_budget = verified_budget_limit(configured_usdt, self.state.get('auto_position_sizing'))
        except (ValueError, ArithmeticError):
            self.entry_skip(symbol, 'UNVERIFIED_LARGE_AUTO_BUDGET')
            return
        target_usdt = configured_usdt * D(str(fraction))
        # Whole-USDT budgets use ceiling, including half-size/30% risk tiers.
        # Existing trades and static-sized strategy remain unchanged.
        if not is_st25 and self._auto_sizing_on():
            target_usdt = max(D('1'), target_usdt.quantize(
                D('1'), rounding=ROUND_UP))
        flags = {} if is_bull else record['failure_shadow']['flags']
        risk_count = None if is_bull else sum(flags.values())
        tp_pct = D('0.01') if is_bull else D('0.005') if risk_count in (2, 3) else D('0.01')
        if self.daily_count() >= self.max_daily:
            self.entry_skip(symbol, 'DAILY_LIMIT')
            return
        if any(o['phase'] not in TERMINAL_PHASES and o['symbol'] == symbol for o in self.state['orders'].values()):
            self.entry_skip(symbol, 'EXISTING_ORDER')
            return
        try:
            reserved = {o['symbol'] for o in self.state['orders'].values() if o['phase'] not in TERMINAL_PHASES}
            if len(reserved) >= 6:
                self.entry_skip(symbol,'MAX_TOTAL_SIX')
                return
            if isinstance(self.broker, BinanceBroker):
                self.broker.reserved_symbols = reserved
            info = self.broker.info(symbol)
            if is_st25 and (info.get('symbol')!=symbol or info.get('quoteAsset')!='USDT'
                    or info.get('contractType')!='PERPETUAL' or info.get('status')!='TRADING'
                    or info.get('baseAsset') != symbol[:-4]):
                self.entry_skip(symbol,'ST25_UNMATCHED_CONTRACT')
                return
            if is_bull:
                position_side = self.broker.preflight(symbol)
                quote = self.broker.request('GET', '/fapi/v1/ticker/bookTicker', {'symbol': symbol}, signed=False)
                if not isinstance(quote, dict) or quote.get('symbol') != symbol:
                    raise ValueError('BULL_QUOTE_INVALID')
                tick_size = next(f['tickSize'] for f in info['filters'] if f.get('filterType') == 'PRICE_FILTER')
                best_ask = D(str(quote.get('askPrice')))
                if not best_ask.is_finite() or best_ask <= 0:
                    raise ValueError('BULL_QUOTE_INVALID')
                if record.get('strategy') == bull_entry.BULL_BOUNCE_STRATEGY and best_ask <= D(str(record['pullback_low'])):
                    self.entry_skip(symbol,'BULL_BOUNCE_SUPPORT_INVALIDATED')
                    return
                if is_bull_limit:
                    try:
                        p, signal_reference = bull_limit_plan(record, info, target_usdt, tick_size, best_ask, max_budget=max_budget)
                    except ValueError as error:
                        if str(error) in ('BULL_SIGNAL_PRICE_MISSING', 'BULL_BOUNCE_LIMIT_BELOW_SUPPORT'):
                            self.entry_skip(symbol, str(error))
                            return
                        raise
                else:
                    limit_price = rounded(best_ask, tick_size, True)
                    p = market_plan(dict(record, entry=str(limit_price), tp=str(limit_price * D('1.01'))), info, target_usdt, tp_pct=tp_pct, max_budget=max_budget)
                    p['bull_tp_tick_size'] = str(tick_size)
            else:
                p = plan(record, info, target_usdt, tp_pct=tp_pct, max_budget=max_budget)
                position_side = self.broker.preflight(symbol)
            p['position_side'] = position_side if position_side in ('BOTH', 'LONG') else 'BOTH'
        except Exception as error:
            if isinstance(error,ValueError) and str(error)=='MAX_TOTAL_SIX':
                self.entry_skip(symbol,'MAX_TOTAL_SIX')
                return
            if is_st25 and isinstance(error,(KeyError,ValueError)):
                self.entry_skip(symbol,'ST25_PREFLIGHT_'+(str(error)[:60] if isinstance(error,ValueError) else 'UNAVAILABLE'))
                return
            # A full capacity gate is not a fault; do not quarantine a coin.
            # Existing TP protection and reconciliation continue normally.
            if isinstance(error, ValueError) and str(error) in (
                    'MAX_OPEN_POSITIONS_REACHED', 'MAX_PENDING_ENTRY_ORDERS_REACHED'):
                capacity_reason = ('OPEN_LIMIT_REACHED'
                                   if str(error) == 'MAX_OPEN_POSITIONS_REACHED'
                                   else 'PENDING_LIMIT_REACHED')
                # A failing/unavailable paper callback must never change the
                # existing limit rejection or protection of live orders.
                try:
                    callback = getattr(self, 'capacity_virtual_callback', None)
                    if callable(callback) and not is_bull:
                        callback(record, capacity_reason, p, target_usdt, tp_pct)
                except Exception as shadow_error:
                    self.log('[CRASH CAPACITY PAPER ERR] ' +
                             type(shadow_error).__name__)
                self.entry_skip(symbol, capacity_reason)
                return
            if (isinstance(error, BrokerError) and error.not_sent
                    and error.deferred_reason == 'IP_WEIGHT_SOFT_CEILING'):
                retry = self.preflight_retries.get(sid, {})
                attempts = int(retry.get('attempts', 0))
                retry_at = self.clock() + max(1.0, float(error.deferred_seconds or 1)) + 1
                # Keep the same original real trade-cross timestamp; do not
                # manufacture a new signal or exceed the existing 120s window.
                if (attempts < 2 and retry_at < observed_at + 120
                        and len(self.preflight_retries) < 25):
                    self.preflight_retries[sid] = dict(
                        record=dict(record), observed_at=observed_at,
                        retry_at=retry_at, attempts=attempts+1)
                    self.log(f'[CRASH NIGHT PREFLIGHT DEFERRED] {symbol}; '
                             f'local_IP_weight; attempt={attempts+1}/2; '
                             f'retry_after_s={int(retry_at-self.clock())}; '
                             'no BUY sent; TP checks remain prioritized')
                    return
            self.preflight_retries.pop(sid, None)
            reason = ('LOCAL_IP_BUDGET' if isinstance(error, BrokerError)
                      and error.not_sent and error.deferred_reason == 'IP_WEIGHT_SOFT_CEILING'
                      else (str(error)[:240] if isinstance(error, (ValueError, BrokerError))
                            else 'CHECK_FAILED'))
            # No BUY was sent. A symbol-specific failure quarantines only
            # that symbol; exchange-wide throttling remains a normal deferral.
            throttle = (isinstance(error, BrokerError)
                        and error.code in ('-1003', '-1015'))
            isolated = not throttle and reason != 'LOCAL_IP_BUDGET'
            if isolated:
                self.quarantine_symbol(symbol, 'ENTRY_PRECHECK_FAILED')
            self.alert(f'⚠️ OTOMATİK GİRİŞ YAPILMADI | {symbol}\n'
                       f'TP/giriş ön kontrolü başarısız: {type(error).__name__}: '
                       f'{reason}\n'
                       + ('8 saat coin karantinası; diğer alışlar açık.'
                          if isolated else
                          'API/REST koruması; diğer coinler kapatılmadı.'),
                       blocks_entries=False)
            return
        # Network preflight can take seconds. Recheck window and freshness.
        now = self.clock()
        crash_gate = None if is_bull else crash_entry_gate(record, now)
        if crash_gate:
            self.entry_skip(symbol, crash_gate)
            return
        if (not self.enabled.is_set() or not 0 <= now-observed_at <= 120
                or (isinstance(record.get('created_at'), (int, float))
                    and not 0 <= now-record['created_at'] <= 120)
                or (is_bull and (not bull_entry.strategy_enabled(record) or bull_entry.fraction(record, now) != fraction))
                or (not is_bull and (entry_block_reason(record) is not None
                    or position_fraction(record) != fraction))):
            self.entry_skip(symbol, 'SIGNAL_EXPIRED_AFTER_PREFLIGHT'
                            if not 0 <= now-observed_at <= 120 else
                            'PRECHECK_CHANGED')
            return
        cid = 'cbn'+hashlib.sha256(sid.encode()).hexdigest()[:24]
        order = dict(symbol=symbol, day=day(now), phase='ENTRY_UNKNOWN',
                     entry_kind=p.pop('entry_kind', 'GTC'), submitted_at=now, entry_id=cid+'e',
                     tp_id=cid+'t', risk_sizing_version=record['strategy'] if is_bull else SIZING_VERSION,
                     risk_flags={} if is_bull else {k: flags[k] for k in ("weak_volume", "falling_rsi_ema", "repeat_lower_entry", "low_atr_15m")},
                     risk_flag_count=risk_count, risk_position_fraction=float(fraction),
                     risk_configured_usdt=str(configured_usdt),
                     risk_target_usdt=str(target_usdt),
                     risk_tp_pct=str(tp_pct), risk_tp_policy_version=('bybit_st25_tp_1pct' if is_st25 else 'bull_bounce_tp_1pct' if record.get('strategy') == bull_entry.BULL_BOUNCE_STRATEGY else 'morning_star_tp_1pct' if record.get('strategy') in (bull_entry.MORNING_STAR_STRATEGY,bull_entry.MORNING_STAR_15M_STRATEGY) else 'bull_flag_1h_tp_1pct' if record.get('strategy') == bull_entry.BULL_1H_STRATEGY else 'bull_flag_tp_1pct') if is_bull else 'risk_tier_tp_v2_four_flags',
                     risk_effective_notional_usdt=str(D(p['quantity'])*D(p['price'])), **p)
        if not is_bull:
            order['initial_status'] = record.get('v2_status')
        if is_bull:
            order.update(strategy=record['strategy'], initial_status=record['initial_status'],
                         initial_position=record['initial_position'])
            if record['strategy'] == bull_entry.v2.VERSION:
                order.update(pattern=record['pattern'], tf=record['tf'], btc_context=record.get('btc_context'),
                             eth_context=record.get('eth_context'), signal_at=record['created_at'])
            if is_bull_limit:
                order.update(bull_signal_price=str(signal_reference), bull_entry_offset_pct='0.5')
                self.log(f'[BULL LIMIT V1] {symbol}; signal={signal_reference}; limit={p["price"]}; offset_pct=0.5; ttl_s={ENTRY_TTL_SECONDS}')
            p['entry_kind'] = order['entry_kind']
        self.state['orders'][sid] = order
        self.save()  # Persist before POST; unknown responses are never blindly retried.
        self.log(f'[{"BULL" if is_bull else "CRASH"} RISK SIZING] {symbol}; flags={"n/a" if is_bull else str(risk_count)+"/4"}; '
                 f'fraction={fraction}; base_usdt={configured_usdt}; '
                 f'target_usdt={target_usdt}; tp_pct={tp_pct}; tp_price={p["tp"]}; '
                 f'quantity={p["quantity"]}; '
                 f'estimated_notional_usdt={order["risk_effective_notional_usdt"]}')
        final_now = self.clock()
        crash_gate = None if is_bull else crash_entry_gate(record, final_now)
        if (entry_paused(final_now) or crash_gate or self.profit_lock.entries_blocked() or not self.enabled.is_set()
                or (is_st25 and (self.state['halt'] or self.position_usdt != configured_usdt or symbol in self.profit_lock.closing_symbols()))
                or (is_bull and (not bull_entry.strategy_enabled(record) or bull_entry.fraction(record, self.clock()) is None))
                or (not is_bull and (not 0 <= final_now-observed_at <= 120
                    or (isinstance(record.get('created_at'), (int, float))
                        and not 0 <= final_now-record['created_at'] <= 120)
                    or entry_block_reason(record) is not None or position_fraction(record) != fraction))):
            order['phase'] = 'NO_FILL'
            order['entry_never_sent'] = True
            self.save()
            if entry_paused(final_now):
                self.entry_skip(symbol, WEEKEND_BLOCK_REASON)
            elif not is_bull:
                self.entry_skip(symbol, crash_gate or 'PRECHECK_CHANGED')
            return
        try:
            self.broker.buy(symbol, p, order['entry_id'])
        except BrokerError as error:
            if error.not_sent:
                # No POST was sent: NEVER query a nonexistent client order,
                # invent a fill, or permanently halt automatic trading.
                order['phase'] = 'NO_FILL'
                order['entry_never_sent'] = True
                order['entry_submit_error'] = error_details(error)
                self.save()
                self.log(f'[CRASH NIGHT ENTRY NOT SENT] {symbol}; '
                         f'reason={error.deferred_reason or "EXCHANGE_COOLDOWN"}; '
                         'BUY HTTP not attempted; old signal not retried')
                self.alert(f'⏳ OTOMATİK ALIŞ GÖNDERİLMEDİ | {symbol}\n'
                           'Binance REST koruması alış isteğini göndermeden erteledi. '
                           'Bu sinyalde alım yapılmadı ve günlük giriş hakkı tüketilmedi. '
                           'Yeni uygun sinyaller izlenmeye devam ediyor.')
                return
            # A POST may have reached Binance; never issue a second BUY.
            self.log(f'[CRASH NIGHT BUY RESPONSE] {symbol}; '
                     f'code={error.code}; uncertain={error.uncertain}; '
                     'original client ID will be reconciled')
        except Exception as error:
            self.log(f'[CRASH NIGHT BUY RESPONSE] {symbol}; '
                     f'type={type(error).__name__}; original client ID will be reconciled')
        self.reconcile(order)

    def _confirm_external_close(self, order):
        """Recognize manual close as a terminal trade, never a new quarantine."""
        symbol = order.get('symbol')
        if (order.get('phase') not in ('TP_UNKNOWN', 'PROTECTED')
                or not symbol or
                any(o is not order and o.get('symbol') == symbol and
                    o.get('phase') == 'ENTRY_UNKNOWN'
                    for o in self.state['orders'].values())):
            return False
        remaining = self._finish_flat_symbol(symbol)
        if remaining is None:
            return False
        now = self.clock()
        order['phase'] = 'CLOSED_EXTERNALLY'
        order['flat_confirmed_at'] = now
        order['close_verification'] = (
            'LIVE_POSITION_ZERO_MANUAL_ORDERS_KEPT'
            if remaining else 'LIVE_POSITION_ZERO_NO_OPEN_ORDERS')
        order['external_close_reason'] = 'TP_NOT_ACTIVE_POSITION_FLAT'
        # Manual close never shortens the eight-hour cooldown.
        self.save()
        self.log(f'[CRASH EXTERNAL CLOSE CONFIRMED] {symbol}; '
                 f'flat, remaining_manual_orders={remaining}; '
                 'no quarantine; TP fill NOT assumed')
        message = (f'ℹ️ POZİSYON ELLE KAPATILDI | {symbol}\n'
                   f'Bot kaydı kapatıldı. Manuel emir: {remaining}; '
                   'elle verilmiş emirler silinmedi. Bu coin için bir sonraki '
                   'alış, Binance açık emir/pozisyon kontrolünden geçecek.')
        threading.Thread(target=self._deliver_skip_notice, args=(message,),
                         name='crash-external-close-notice', daemon=True).start()
        return True

    def review_protected_manual_closes(self):
        """Find manual exits even when the old bot TP still reports NEW.

        One account snapshot per five-minute sweep. Only symbols that are
        already flat proceed to signed TP-ID and order/position verification.
        An unconfirmed API result never closes a trade or cancels an order.
        """
        active = [o for o in self.state['orders'].values()
                  if o.get('symbol') not in self.profit_lock.closing_symbols()
                  and o.get('phase') in ('TP_UNKNOWN', 'PROTECTED')
                  and o.get('symbol') and o.get('tp_id')]
        if not active or not callable(getattr(self.broker, 'positions', None)):
            return
        try:
            positions = self.broker.positions()
            if not isinstance(positions, list):
                raise ValueError('INVALID_POSITION_RESPONSE')
        except Exception as error:
            code = error.code if isinstance(error, BrokerError) else type(error).__name__
            self.log(f'[CRASH MANUAL CLOSE SCAN WAIT] code={code}')
            return
        for order in active:
            symbol = order['symbol']
            try:
                if not self._flat_from_snapshot(positions, {symbol}):
                    continue
                tp = None
                try:
                    tp = self.broker.order(symbol, order['tp_id'])
                except BrokerError as error:
                    if error.code != '-2013' or error.uncertain:
                        raise
                if tp is not None:
                    if (not isinstance(tp, dict)
                            or tp.get('symbol') != symbol
                            or tp.get('clientOrderId') != order['tp_id']
                            or tp.get('side') != 'SELL'
                            or tp.get('status') not in (
                                'NEW', 'PARTIALLY_FILLED', 'FILLED', 'CANCELED',
                                'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED')):
                        self.log(f'[CRASH MANUAL CLOSE SCAN WAIT] {symbol}; '
                                 'TP_IDENTITY_OR_STATUS_INVALID')
                        continue
                    if tp['status'] == 'FILLED':
                        # Keep an actual TP execution classified as DONE, never
                        # claim a manual exit just because exposure is zero.
                        self.reconcile(order, check_expiry=False, ws_order=tp)
                        continue
                self._confirm_external_close(order)
            except Exception as error:
                code = error.code if isinstance(error, BrokerError) else type(error).__name__
                self.log(f'[CRASH MANUAL CLOSE SCAN WAIT] {symbol}; code={code}')

    def reconcile(self, order, check_expiry=True, ws_order=None):
        symbol = order['symbol']
        # Frozen one-shot close owns this symbol until Binance verifies it flat.
        # Do not resurrect an old TP or cancel a one-shot LIMIT exit.
        if symbol in self.profit_lock.closing_symbols():
            return
        try:
            if order['phase'] == 'ENTRY_UNKNOWN':
                entry = ws_order if ws_order and ws_order['clientOrderId'] == order['entry_id'] else self.broker.order(symbol, order['entry_id'])
                # A successful exact-ID REST/WS lookup disproves the prior
                # -2013; do not retire a subsequently visible live order.
                order.pop('entry_lookup_retry_at', None)
                order.pop('entry_missing_first_seen_at', None)
                status = entry.get('status')
                qty = D(entry['executedQty'])
                if order.get('entry_kind') in ('GTC', 'IOC') and status in ('NEW', 'PARTIALLY_FILLED'):
                    created = D(str(entry.get('time', 0))) / 1000 or D(str(order.get('submitted_at', self.clock())))
                    entry_ttl = 120 if order.get('entry_kind') == 'IOC' else ENTRY_TTL_SECONDS
                    expired = check_expiry and D(str(self.clock())) - created >= entry_ttl
                    if qty == 0 and not expired:
                        if not order.get('pending_notified'):
                            order['pending_notified'] = True
                            self.alert(f'⏳ ALIŞ LİMİTİ BEKLİYOR | {symbol}\n{order.get("entry_kind", "GTC")} limit: {order["price"]} | Miktar: {order["quantity"]}\nFiyat limite veya altına gelince gerçekleşebilir. Henüz dolum yok.')
                        return
                    # Stop the unfilled remainder before protecting the final filled quantity.
                    # Query after cancellation even when the DELETE response is uncertain.
                    order['expiry_cancel_requested'] = bool(expired)
                    order['partial_cancel_requested'] = qty > 0
                    self.save()
                    try:
                        self.broker.cancel_entry(symbol, order['entry_id'])
                    except Exception:
                        pass
                    entry = self.broker.order(symbol, order['entry_id'])
                    status = entry.get('status')
                    qty = D(entry['executedQty'])
                if status not in ('FILLED', 'EXPIRED', 'CANCELED', 'EXPIRED_IN_MATCH', 'REJECTED'):
                    raise ValueError('ENTRY_RESULT_NOT_FINAL')
                if qty == 0:
                    order['phase'] = 'NO_FILL'
                    self.save()
                    reason = (('2 dakika doldu; IOC alış iptal edildi.' if order.get('entry_kind') == 'IOC' else '8 saat doldu; bekleyen alış iptal edildi.') if order.get('expiry_cancel_requested') else 'Giriş emri dolmadan kapandı.')
                    self.alert(f'ℹ️ OTOMATİK İŞLEM | {symbol}\n{reason} Açık giriş emri bırakılmadı. Günlük hak kullanıldı.')
                    return
                if qty < 0 or qty > D(order['quantity']):
                    raise ValueError('INVALID_FILLED_QUANTITY')
                if order.get('entry_kind') == 'MARKET':
                    # WS events may omit average price. Query the original order
                    # (never issue a second BUY) before computing the actual TP.
                    avg = verified_fill_price(entry)
                    if avg is None and ws_order is not None:
                        confirmed = self.broker.order(symbol, order['entry_id'])
                        if (confirmed.get('status') != status
                                or D(str(confirmed['executedQty'])) != qty):
                            raise ValueError('MARKET_FILL_NOT_CONFIRMED')
                        avg = verified_fill_price(confirmed)
                    if avg is None:
                        raise ValueError('MARKET_AVERAGE_PRICE_NOT_CONFIRMED')
                    order['entry_avg_price'] = str(avg)
                    order['tp'] = str(rounded(avg * D('1.01'), order['bull_tp_tick_size'], True))
                order['filled_qty'] = str(qty)
                try:
                    avg = D(str(entry.get('avgPrice')))
                    if avg.is_finite() and avg > 0:
                        order['entry_avg_price'] = str(avg)
                except (ValueError, ArithmeticError, TypeError):
                    pass
                if order.get('entry_kind') != 'MARKET' and order.get('strategy') in (bull_entry.STRATEGY, bull_entry.MORNING_STAR_STRATEGY, bull_entry.MORNING_STAR_15M_STRATEGY, bull_entry.BULL_BOUNCE_STRATEGY, bull_entry.BULL_1H_STRATEGY, bull_entry.BYBIT25, bull_entry.v2.VERSION):
                    # Fill-based +1% TP; never lower protection on invalid fill data.
                    try:
                        avg = (verified_fill_price(entry) if order.get('bull_entry_offset_pct') == '0.5'
                               else D(str(entry.get('avgPrice'))))
                        if avg is not None and avg.is_finite() and 0 < avg <= D(order['price']):
                            order['entry_avg_price'] = str(avg)
                            order['tp'] = str(rounded(avg * D('1.01'), order['bull_tp_tick_size'], True))
                    except (ValueError, ArithmeticError, TypeError, KeyError):
                        pass
                # Report-only metadata: the exchange timestamp, not the
                # submission date, identifies the real fill day.
                if not order.get('entry_filled_at'):
                    try:
                        exchange_time = float(entry.get('updateTime') or 0)
                        if exchange_time > 0:
                            order['entry_filled_at'] = exchange_time / 1000
                    except (ValueError, TypeError, OverflowError):
                        pass
                order['phase'] = 'TP_UNKNOWN'
                self.save()  # On restart query this client ID; never duplicate TP.
                try:
                    kwargs = {'position_side': 'LONG'} if order.get('position_side') == 'LONG' else {}
                    self.broker.tp(symbol, order['filled_qty'], order['tp'], order['tp_id'], **kwargs)
                except Exception as error:
                    order['tp_submit_error'] = error_details(error)
                    self.save()
            if order['phase'] in ('TP_UNKNOWN', 'PROTECTED'):
                tp = ws_order if ws_order and ws_order['clientOrderId'] == order['tp_id'] else self.broker.order(symbol, order['tp_id'])
                expected_side = order.get('position_side', 'BOTH')
                if (tp.get('side') != 'SELL' or tp.get('positionSide', 'BOTH') != expected_side
                        or (expected_side == 'BOTH' and tp.get('reduceOnly') not in (True, 'true'))
                        or D(tp['origQty']) != D(order['filled_qty']) or D(tp['price']) != D(order['tp'])):
                    raise ValueError('TP_PROPERTIES_NOT_CONFIRMED')
                if tp.get('status') == 'FILLED':
                    order['phase'] = 'DONE'
                    try:
                        avg = D(str(tp.get('avgPrice')))
                        if avg.is_finite() and avg > 0:
                            order['tp_avg_price'] = str(avg)
                    except (ValueError, ArithmeticError, TypeError):
                        pass
                    # Report-only TP completion timestamp; no order logic change.
                    if not order.get('tp_filled_at'):
                        try:
                            exchange_time = float(tp.get('updateTime') or 0)
                            if exchange_time > 0:
                                order['tp_filled_at'] = exchange_time / 1000
                        except (ValueError, TypeError, OverflowError):
                            pass
                    self.release_verified_tp(order)
                    self.save()
                    self.alert(f'✅ OTOMATİK TP DOLDU | {symbol}\nTP: {order["tp"]}')
                elif tp.get('status') in ('NEW', 'PARTIALLY_FILLED'):
                    first = order['phase'] != 'PROTECTED'
                    order['phase'] = 'PROTECTED'
                    self.release_verified_tp(order)
                    self.save()
                    if first:
                        self.alert(f'✅ OTOMATİK GİRİŞ + TP DOĞRULANDI | {symbol}\nMiktar: {order["filled_qty"]} | {("Giriş ort.: " + str(order.get("entry_avg_price"))) if order.get("entry_kind") == "MARKET" else ("Giriş limit: " + order["price"])}\nTP: {order["tp"]} | 10x | SL yok')
                else:
                    raise ValueError('TP_NOT_ACTIVE')
        except Exception as error:
            if isinstance(error, BrokerError) and error.code == '-1003':
                self.log(f'[CRASH API COOLDOWN] {symbol}; sorgulama ertelendi')
                return
            if (isinstance(error, BrokerError) and error.code == '-2013'
                    and not error.uncertain and order['phase'] == 'ENTRY_UNKNOWN'):
                # Binance may return -2013 in the first seconds *after* a
                # successful BUY POST, before its order lookup is indexed.
                # ARIAUSDT: -2013 followed by account-WS NEW one second later.
                # Hold just the original entry for one short retry; NEVER
                # resubmit BUY or mark it NO_FILL merely from this -2013.
                submitted = float(order.get('submitted_at') or 0)
                age = self.clock() - submitted
                if not order.get('warned') and 0 <= age < 30:
                    order['entry_lookup_retry_at'] = submitted + 30
                    self.save()
                    self.log(f'[CRASH ENTRY LOOKUP GRACE] {symbol}; '
                             f'age_s={int(age)}; retry in <=30s; no duplicate BUY')
                    return
                order.pop('entry_lookup_retry_at', None)
                try:
                    # An existing global halt may mix TP and entry failures:
                    # only the atomic recover_* routines may clear it.
                    if not self.state.get('halt'):
                        proof = self._entry_live_proof(order)
                        if proof == 'PENDING':
                            order.pop('entry_missing_first_seen_at', None)
                            order['entry_pending_verified_at'] = self.clock()
                            order.pop('warned', None)
                            self.save()
                            self.log(f'[CRASH ENTRY LOOKUP VERIFIED] {symbol}; '
                                     'live flat + exact NEW unfilled BUY; no global halt')
                            return
                        if proof == 'ABSENT':
                            self._observe_missing_entry(order)
                            return
                        # A conflicting live order or exposure invalidates
                        # the first empty observation: consecutive proof only.
                        order.pop('entry_missing_first_seen_at', None)
                        self.save()
                except Exception as verify_error:
                    order.pop('entry_missing_first_seen_at', None)
                    self.save()
                    code = (verify_error.code if isinstance(verify_error, BrokerError)
                            else type(verify_error).__name__)
                    self.log(f'[CRASH ENTRY LOOKUP VERIFY WAIT] {symbol}; code={code}')
                # Open exposure, partial fill, conflicting order or failed
                # account query must retain fail-closed safety behavior.
            # Missing/cancelled TP after an operator closes a position is a
            # normal terminal event, IF the affected symbol is proven flat
            # and no normal/algo orders remain. Do not relax unresolved BUYs.
            missing_tp = (
                (isinstance(error, BrokerError) and error.code == '-2013'
                 and not error.uncertain)
                or (isinstance(error, ValueError)
                    and str(error) == 'TP_NOT_ACTIVE'))
            if missing_tp and order['phase'] in ('TP_UNKNOWN', 'PROTECTED'):
                if self._confirm_external_close(order):
                    return
            if order['phase'] in ('TP_UNKNOWN', 'PROTECTED'):
                # Scope a missing/uncertain TP to its symbol. Preserve any
                # existing global ENTRY_UNKNOWN or executor failure halt.
                self.quarantine_unverified_tp(order, error)
            elif order['phase'] == 'ENTRY_UNKNOWN':
                # Never resend a possibly-filled BUY. No global halt.
                self.quarantine_symbol(symbol, 'ENTRY_UNVERIFIED', order)
                if not order.get('warned'):
                    order['warned'] = True
                    self.alert(f'⚠️ GİRİŞ SONUCU BELİRSİZ | {symbol}\n'
                               + error_details(error)
                               + '\n8 saat sembol karantinası. Orijinal alış '
                                 've TP kontrolü sürer; diğer coinlerin '
                                 'alışları devam eder.',
                               blocks_entries=False)
            else:
                # Only malformed executor phases remain a global safety fault.
                if not self.state.get('halt'):
                    self.halt('BEKLENMEYEN İŞLEM DURUMU\n'
                              + error_details(error), symbol)
            code = error.code if isinstance(error, BrokerError) else type(error).__name__
            self.log(f'[CRASH NIGHT RECONCILE] {symbol} {order["phase"]}; '
                     f'code={code}; deferred={getattr(error, "deferred_reason", None)}')

    def expire_untracked_entries(self):
        # After ephemeral storage loss, identify only this bot's BUY entry IDs.
        fetch = getattr(self.broker, 'open_entry_orders', None)
        if not callable(fetch):
            return
        tracked = {o['entry_id'] for o in self.state['orders'].values() if 'entry_id' in o}
        for entry in fetch():
            cid = entry.get('clientOrderId', '')
            if (cid in tracked or not re.fullmatch(r'cbn[0-9a-f]{24}e', cid)
                    or entry.get('side') != 'BUY' or entry.get('type') != 'LIMIT'
                    or entry.get('positionSide', 'BOTH') not in ('BOTH', 'LONG')):
                continue
            created = D(str(entry.get('time', 0))) / 1000
            if created <= 0 or D(str(self.clock())) - created < ENTRY_TTL_SECONDS:
                continue
            symbol = entry['symbol']
            try:
                self.broker.cancel_entry(symbol, cid)
            except Exception:
                pass
            result = self.broker.order(symbol, cid)
            if result.get('status') not in ('FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED'):
                raise ValueError('ENTRY_EXPIRY_CANCEL_UNCONFIRMED')
            self.alert(f'ℹ️ 8 SAATLİK ALIŞ TAKİBİ | {symbol}\nBot giriş emri artık açık değil. Durum: {result.get("status")} | Dolan miktar: {result.get("executedQty")}\nAçık pozisyon ve TP emirleri iptal edilmedi.')

    def on_account_event(self, event):
        # Socket callbacks never mutate trading state or place orders.
        if event.get('e') == 'ACCOUNT_STREAM_RESYNC':
            self.account_resync.set()
            return
        try:
            self.account_events.put_nowait(event)
        except queue.Full:
            if not self.account_resync.is_set():
                self.log('[CRASH ACCOUNT WS OVERFLOW] REST mutabakati gerekli')
            self.account_resync.set()

    def process_account_events(self):
        from crash_user_stream import order_update
        now = self.clock()
        if self.account_resync.is_set() and now >= self.account_resync_after:
            self.account_resync.clear()
            self.account_resync_after = now+60
            self.next_poll = self.next_manual_scan = 0
            self.protected_poll.clear()
        for _ in range(200):
            if self.clock() < getattr(self.broker, 'cooldown_until', 0):
                break
            try:
                event = self.account_events.get_nowait()
            except queue.Empty:
                break
            try:
                stamp = int(event['E'])
                # Stale/replayed events cause authoritative reconciliation, not a late TP.
                if not -5 <= now-stamp/1000 <= 30:
                    self.account_resync.set()
                    continue
                if event.get('e') == 'ORDER_TRADE_UPDATE':
                    update = order_update(event)
                    key = ('order', update['symbol'], update['clientOrderId'])
                    version = (stamp, Decimal(update['executedQty']),
                               update['status'] in ('FILLED','CANCELED','EXPIRED','EXPIRED_IN_MATCH','REJECTED'))
                    if version <= self.account_versions.get(key, (-1, Decimal(0), False)):
                        continue
                    self.account_versions[key] = version
                    matched = False
                    for order in list(self.state['orders'].values()):
                        if order['symbol'] != update['symbol']:
                            continue
                        is_entry = update['clientOrderId'] == order['entry_id']
                        is_tp = update['clientOrderId'] == order['tp_id']
                        if not (is_entry or is_tp):
                            continue
                        matched = True
                        if (is_entry and order['phase'] != 'ENTRY_UNKNOWN') or (is_tp and order['phase'] not in ('TP_UNKNOWN','PROTECTED')):
                            break
                        expected = 'BUY' if is_entry else 'SELL'
                        if (update['side'] != expected or update['type'] != 'LIMIT'
                                or update['positionSide'] != order.get('position_side','BOTH')
                                or (is_entry and (Decimal(update['origQty']) != Decimal(order['quantity'])
                                    or Decimal(update['price']) != Decimal(order['price'])))):
                            self.account_resync.set()
                            break
                        self.log(f"[CRASH ACCOUNT ORDER] {update['symbol']}; status={update['status']}; filled={update['executedQty']}")
                        self.reconcile(order, check_expiry=False, ws_order=update)
                        self.protected_poll[order['entry_id']] = now+TP_POLL_SECONDS
                        break
                    if not matched:
                        self.ws_manual_symbols.add(update['symbol'])
                elif event.get('e') == 'ACCOUNT_UPDATE':
                    # This is a delta: omitted symbols are NOT closed positions.
                    tracked = {o['symbol'] for o in self.state['orders'].values() if o['phase'] not in TERMINAL_PHASES}
                    for p in event.get('a', {}).get('P', []):
                        key = ('position', p['s'], p.get('ps','BOTH'))
                        if stamp <= self.account_versions.get(key, -1):
                            continue
                        self.account_versions[key] = stamp
                        if p.get('ps','BOTH') in ('BOTH','LONG') and p['s'] not in tracked:
                            self.ws_manual_symbols.add(p['s'])
                        self.log(f"[CRASH ACCOUNT POSITION] {p['s']}; side={p.get('ps','BOTH')}; degisiklik alindi")
                if len(self.account_versions) > 10000:
                    self.account_versions.clear()
                    self.account_resync.set()
            except Exception as error:
                self.account_resync.set()
                self.log(f'[CRASH ACCOUNT EVENT ERR] {type(error).__name__}')
        if (self.manual_tp_enabled and self.ws_manual_symbols and now >= self.ws_manual_after
                and self.clock() >= getattr(self.broker, 'cooldown_until', 0)):
            if self.manual_guard is None:
                from crash_manual_tp import ManualTPGuard
                self.manual_guard = ManualTPGuard(self)
            symbols = set(self.ws_manual_symbols)
            self.ws_manual_symbols.clear()
            self.ws_manual_after = now+30
            # REST safety check is scoped to changed symbols; never treat a delta as a snapshot.
            self.manual_guard.scan(symbols=symbols)

    def step(self):
        while True:
            try:
                action, done, result = self.controls.get_nowait()
            except queue.Empty:
                break
            try:
                result['message'] = self.apply_control(action)
            except Exception:
                self.enabled.clear()
                result['message'] = '⚠️ Komut kaydedilemedi; yeni girişler kapalı.'
                raise
            finally:
                done.set()
        # Resolve persisted live profit locks BEFORE processing any new BUY.
        self.profit_lock.step()
        self._daily_size_update()
        if self.profit_lock.locked():
            # The close coordinator exclusively owns exchange TP orders now.
            # Legacy TP repair would resurrect orders intentionally replaced
            # by frozen LIMIT exits, causing duplicate/conflicting closures.
            # Fresh Binance positions/orders are polled by profit_lock.step().
            self.deliver_pending()
            return
        # A rate-limit pause suppresses exchange calls, not Telegram delivery/controls.
        if self.clock() < getattr(self.broker, 'cooldown_until', 0):
            self.deliver_pending()
            return
        self.process_account_events()
        if self.clock() >= self.next_safety_housekeeping:
            self.next_safety_housekeeping = self.clock() + ORDER_POLL_SECONDS
            self.safety_housekeeping()
        if self.state.get('halt') and self.clock() >= self.next_halt_recheck:
            self.next_halt_recheck = self.clock() + MANUAL_TP_POLL_SECONDS
            self.migrate_legacy_entry_halt_to_quarantine()
            if self.state.get('halt'):
                self.recover_tp_halt_to_quarantine()
            if self.state.get('halt'):
                self.recover_mixed_halt()
            if self.state.get('halt'):
                self.recover_closed_tp_halt()
            if self.state.get('halt'):
                self.recover_unknown_entry_halt()
        if (self.state['symbol_quarantine']
                and self.clock() >= self.next_quarantine_scan):
            self.next_quarantine_scan = self.clock() + MANUAL_TP_POLL_SECONDS
            self.review_quarantined_symbols()
        if self.clock() >= self.next_lock_audit:
            self.next_lock_audit = self.clock() + LOCK_AUDIT_SECONDS
            entry_unknown = sum(o.get('phase') == 'ENTRY_UNKNOWN'
                                for o in self.state['orders'].values())
            tp_unknown = sum(o.get('phase') == 'TP_UNKNOWN'
                             for o in self.state['orders'].values())
            if self.state.get('halt') or entry_unknown or tp_unknown or self.state['symbol_quarantine']:
                self.log(f'[CRASH LOCK AUDIT 30M] halt={self.state.get("halt") or "none"}; '
                         f'entry_unknown={entry_unknown}; tp_unknown={tp_unknown}; '
                         f'auto_enabled={self.enabled.is_set()}; '
                         f'alert_pending={len(self.state["outbox"])}; '
                         f'quarantine={",".join(sorted(self.state["symbol_quarantine"])) or "none"}')
        if self.clock() >= self.next_manual_close_scan:
            self.next_manual_close_scan = self.clock() + MANUAL_TP_POLL_SECONDS
            self.review_protected_manual_closes()
        # Manage protective orders even outside the entry window or when halted.
        entry_lookup_due = any(
            o.get('phase') == 'ENTRY_UNKNOWN' and
            o.get('entry_lookup_retry_at') is not None and
            self.clock() >= float(o['entry_lookup_retry_at'])
            for o in self.state['orders'].values())
        if (self.clock() >= self.next_poll or self.clock() >= self.next_expiry_scan
                or entry_lookup_due):
            self.next_poll = self.clock()+ORDER_POLL_SECONDS
            for order in list(self.state['orders'].values()):
                if order['phase'] == 'PROTECTED':
                    key = order['entry_id']
                    if self.clock() < self.protected_poll.get(key, 0):
                        continue
                    self.protected_poll[key] = self.clock()+TP_POLL_SECONDS
                if order['phase'] in ('ENTRY_UNKNOWN', 'TP_UNKNOWN', 'PROTECTED'):
                    self.reconcile(order, check_expiry=self.clock() >= self.next_expiry_scan)
            if self.manual_tp_enabled and self.clock() >= self.next_manual_scan:
                self.next_manual_scan = self.clock()+MANUAL_TP_POLL_SECONDS
                if self.manual_guard is None:
                    from crash_manual_tp import ManualTPGuard
                    self.manual_guard = ManualTPGuard(self)
                self.manual_guard.scan()
        if self.clock() >= self.next_expiry_scan:
            self.next_expiry_scan = self.clock()+ENTRY_EXPIRY_SCAN_SECONDS
            try:
                self.expire_untracked_entries()
            except BrokerError as error:
                if error.code != '-1003':
                    raise
                self.log('[CRASH API COOLDOWN] eski giriş taraması ertelendi')
        if any(item.get('blocks_entries', True) for item in self.state['outbox']):
            self.deliver_pending()
        # Never sleep inside the executor: maintain account WS, TP and
        # protective polls while waiting for a safe next-minute preflight.
        # Existing TP protection and housekeeping above are unaffected by
        # once-daily sizing or a missing closing-equity observation.
        if self.auto_sizing_pending or self.profit_lock.entries_blocked():
            self.deliver_pending()
            return
        now = self.clock()
        due = [(sid, retry) for sid, retry in self.preflight_retries.items()
               if now >= retry['retry_at']]
        if due:
            sid, retry = min(due, key=lambda item: item[1]['retry_at'])
            self.preflight_retries.pop(sid, None)
            if (now - retry['observed_at'] >= 120
                    or not self.enabled.is_set() or self.state.get('halt')):
                self.log(f'[CRASH NIGHT PREFLIGHT EXPIRED] {retry["record"]["symbol"]}; '
                         'recheck window closed or auto unavailable; no BUY sent')
            else:
                # Reuse the original observed_at; enter() rechecks all live
                # position/orders, daily limits, risk and paused/halt flags.
                current = dict(retry, retry_at=now)
                self.preflight_retries[sid] = current
                self.enter(retry['record'], retry['observed_at'])
                # Keep a newly rescheduled retry; clean up only if enter()
                # did not replace the placeholder with a future due time.
                if self.preflight_retries.get(sid) is current:
                    self.preflight_retries.pop(sid, None)
            return
        try:
            record, observed_at = self.queue.get_nowait()
        except queue.Empty:
            self.deliver_pending()
            return
        self.enter(record, observed_at)

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        if bull_entry.any_enabled():
            bull_entry.set_submitter(self.submit_bull)
        if isinstance(self.broker, BinanceBroker):
            try:
                import websocket
                from crash_user_stream import AccountStream
                self.account_stream = AccountStream(self.broker, self.on_account_event, self.log, websocket,
                    blocked=getattr(self, 'public_rest_blocked', lambda:False))
                self.account_stream.start()
            except Exception as error:
                self.log(f'[CRASH ACCOUNT WS START ERR] {type(error).__name__}; REST yedek aktif')
        def run():
            while True:
                try:
                    self.step()
                except Exception as error:
                    # Persistence/transport bugs must never allow additional entries.
                    already_halted = bool(self.state['halt'])
                    self.state['halt'] = 'EXECUTOR_ERROR'
                    if not already_halted:
                        self.state['outbox'].append({'text': '⚠️ OTOMATİK İŞLEM HATASI: Yeni girişler durdu. Binance pozisyonlarını ve TP emirlerini kontrol edin.', 'retry_at': 0})
                    self.log(f'[CRASH NIGHT ERR] {type(error).__name__}')
                    try:
                        self.save()
                    except Exception:
                        pass
                time.sleep(1)
        self.thread = threading.Thread(target=run, name='crash-night', daemon=True)
        self.thread.start()

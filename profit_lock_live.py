"""Live fixed-goal close coordinator for the Crash Night executor.

Explicit opt-in only. Persist before every exchange mutation. Never issue a
MARKET order. If a read or write is ambiguous, retain the entry lock and alert.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from zoneinfo import ZoneInfo

from fixed_profit_target import initial_state, observe, closing_verified, roll_after_midnight
from profit_close_reconcile import normalize_positions, reconcile_close

D = Decimal
PARIS = ZoneInfo("Europe/Paris")


class LiveProfitLock:
    def __init__(self, executor):
        self.ex = executor
        self.next_poll = 0
        self._startup_reconciled = False

    @property
    def state(self):
        return self.ex.state.get("profit_lock_live")

    def locked(self):
        return bool(self.state and self.state.get("phase") not in ("WAIT_TARGET", "WATCH_EXITS", "DONE_DAY"))

    def active(self):
        # A triggered lock is not dismissible by disabling the feature.
        return self.locked() or os.getenv("CRASH_FIXED_PROFIT_LOCK_ENABLED", "0") == "1"

    def entries_blocked(self):
        # Only a confirmed target-triggered close cycle can suspend new BUYs.
        # An old ERROR_LOCK without any cycle/snapshot/exit plan is a monitor
        # initialization failure, not evidence of a real closing operation.
        st = self.state or {}
        if st.get("phase") == "ERROR_LOCK" and not any(
                st.get(key) for key in ("cycle_id", "position_snapshot", "exit_plan")):
            return False
        return self.locked()

    def _save(self, state):
        self.ex.state["profit_lock_live"] = state
        self.ex.save()

    def _alert(self, msg):
        st = self.state or {}
        if st.get("last_alert") == msg:
            return
        st["last_alert"] = msg
        self._save(st)
        self.ex.alert("⚠️ SABİT KÂR HEDEFİ | " + msg)

    def cycle_settings(self):
        """Read-only settings for the recurring live target. Never uses paper state."""
        settings = self.ex.state.get("profit_cycle_settings") or {}
        return {
            "enabled": os.getenv("CRASH_PROFIT_CYCLE_ENABLED", "0") == "1",
            "initial_target": str(settings.get("initial_target") or
                                  os.getenv("CRASH_PROFIT_CYCLE_START", "1185")),
            "pct": str(settings.get("pct") or
                       os.getenv("CRASH_PROFIT_CYCLE_PCT", "1")),
            "pending_target": settings.get("pending_target"),
        }

    def cycle_status(self):
        """Safe Bot Status view; no signed API calls or trading mutations."""
        cfg = self.cycle_settings()
        st = self.state or {}
        return {"enabled": cfg["enabled"], "pct": cfg["pct"],
                "target": str(cfg["pending_target"] or st.get("target") or cfg["initial_target"]),
                "phase": st.get("phase", "BASLATILMADI"),
                "completed_cycles": int(st.get("completed_cycles") or 0),
                "last_completed_target": st.get("last_completed_target"),
                "pending_target": cfg["pending_target"],
                "mode": "RECURRING" if st.get("cycle_mode") else "INITIALIZING"}

    def cycle_control(self, key, raw):
        """Runs only in the NightExecutor serialized control queue."""
        if not self.cycle_settings()["enabled"]:
            raise ValueError("Tekrarlanan canli kar hedefi Render'da kapali")
        value = D(str(raw))
        if not value.is_finite():
            raise ValueError("Gecersiz kar hedefi")
        if key == "pct":
            if not D("0.5") <= value <= D("20"):
                raise ValueError("Kar artis yuzdesi 0.5-20 olmali")
            settings = self.ex.state.setdefault("profit_cycle_settings", {})
            settings["pct"] = str(value)
            self.ex.save()
            return "✅ Yeni kâr döngüsü artışı %" + str(value) + " (sonraki hedefte)"
        if key == "target":
            if not D("100") <= value <= D("10000000"):
                raise ValueError("Canli sabit kar hedefi 100-10000000 USDT olmali")
            st = self.state or {}
            if st.get("phase") not in (None, "WAIT_TARGET", "DONE_DAY"):
                raise ValueError("Kapanis devam ediyor; hedef degistirilmedi")
            settings = self.ex.state.setdefault("profit_cycle_settings", {})
            settings["initial_target"] = str(value)
            if st.get("phase") == "DONE_DAY" or not st:
                # The next safe re-arm will consume this exact user-supplied target.
                settings["pending_target"] = str(value)
            else:
                st["target"] = str(value)
                st["cycle_mode"] = True
                self._save(st)
            self.ex.save()
            self.next_poll = 0
            return "✅ Canlı kâr hedefi " + str(value) + " USDT"
        raise ValueError("Bilinmeyen kar dongusu ayari")

    def _cycle_arm(self, equity, instant):
        """Arm next target only after all PREVIOUS frozen exits are exchange-flat."""
        if not self.cycle_settings()["enabled"]:
            return False
        st = self.state
        if not st or st.get("phase") != "DONE_DAY":
            return False
        # DONE_DAY itself is persisted only after the frozen snapshot was
        # verified flat. A NEW independent position in the same symbol must
        # not block the next cycle, but an old close order still present must.
        normal, algo = self._orders()
        open_ids = {str(o.get("clientOrderId") or o.get("clientAlgoId") or "")
                    for o in normal + algo}
        prior_exit_ids = {x.get("id") for x in (st.get("exit_plan") or {}).values()}
        if prior_exit_ids.intersection(open_ids):
            self.ex.log("[PROFIT CYCLE RECURRING] previous exits still active; rearm deferred")
            return False
        return self._arm_next(equity, instant, {})

    def _arm_next(self, equity, instant, carried):
        st = self.state
        cfg = self.cycle_settings()
        pct = D(cfg["pct"])
        start = D(cfg["initial_target"])
        if not (D("0.5") <= pct <= D("20") and start.is_finite() and start > 0):
            raise ValueError("INVALID_RECURRING_PROFIT_SETTINGS")
        previous_target = D(str(st.get("target") or start))
        if st.get("cycle_mode"):
            next_target = previous_target * (D("1") + pct / 100)
            completed = int(st.get("completed_cycles") or 0) + 1
        else:
            next_target = start
            completed = 0
        if cfg["pending_target"] is not None:
            next_target = D(str(cfg["pending_target"]))
        next_target = next_target.quantize(D("0.01"), rounding=ROUND_HALF_UP)
        if not next_target.is_finite() or next_target <= 0:
            raise ValueError("INVALID_RECURRING_NEXT_TARGET")
        armed = initial_state(equity, pct, instant)
        for key in ("cashflow_from_ms", "cashflow_checked_ms",
                    "cashflow_seen", "cashflow_total"):
            if key in st:
                armed[key] = st[key]
        armed.update(carried=carried, target=str(next_target), reference=str(previous_target),
                     cycle_mode=True, completed_cycles=completed,
                     last_completed_target=(str(previous_target)
                                            if st.get("cycle_mode") else None),
                     cycle_started_day=instant.astimezone(PARIS).date().isoformat())
        settings = self.ex.state.setdefault("profit_cycle_settings", {})
        settings.pop("pending_target", None)
        # Observational counters only. Store them atomically with the new target.
        if st.get("cycle_mode"):
            day_key=instant.astimezone(PARIS).date().isoformat()
            counters=dict(self.ex.state.get("report_cycle_days") or {})
            # Verified Render re-arm history: 47 completed before Paris 20 Dec 2026.
            counters[day_key]=(max(0,completed-47) if day_key=="2026-12-20"
                               else int(counters.get(day_key,0))+1)
            self.ex.state["report_cycle_days"]={k:counters[k] for k in sorted(counters)[-65:]}
        self._save(armed)
        self.next_poll = self.ex.clock() + 120
        self.ex.log("[PROFIT CYCLE RECURRING] target=%s pct=%s completed=%d" %
                    (str(next_target), str(pct), completed))
        self.ex.alert("🎯 YENİ SABİT KÂR HEDEFİ | " + str(next_target)
                      + " USDT | Artış %" + str(pct) +
                      " | Tamamlanan döngü " + str(completed), blocks_entries=False)
        return True

    def _cycle_initialize(self, instant):
        """Replace an untriggered legacy target exactly once, never a live close."""
        if not self.cycle_settings()["enabled"]:
            return
        st = self.state
        if not st or st.get("phase") != "WAIT_TARGET" or st.get("cycle_mode"):
            return
        cfg = self.cycle_settings()
        target = D(str(cfg["pending_target"] or cfg["initial_target"]))
        pct = D(cfg["pct"])
        if not (target.is_finite() and target > 0 and D("0.5") <= pct <= D("20")):
            raise ValueError("INVALID_RECURRING_PROFIT_SETTINGS")
        st.update(target=str(target.quantize(D("0.01"), rounding=ROUND_HALF_UP)), pct=str(pct),
                  cycle_mode=True, completed_cycles=0,
                  cycle_started_day=instant.astimezone(PARIS).date().isoformat())
        self.ex.state.setdefault("profit_cycle_settings", {}).pop("pending_target", None)
        self._save(st)
        self.ex.log("[PROFIT CYCLE RECURRING] initial target=%s pct=%s" %
                    (st["target"], str(pct)))

    def _record_raw_daily_equity(self, equity, instant):
        """Publish the actual validated account equity, independently of transfers."""
        try:
            from pathlib import Path
            data_dir = Path(os.getenv("DATA_DIR", "/data"))
            data_dir.mkdir(parents=True, exist_ok=True)
            path = data_dir / "crash_live_raw_equity_observation.json"
            temp = path.with_suffix(".json.tmp")
            payload = {"mode": "LIVE_RAW", "sampled_at": instant.isoformat(),
                       "last_equity": str(equity), "definition": "TOTAL_MARGIN_BALANCE"}
            with temp.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, path)
        except (OSError, ValueError, TypeError) as exc:
            self._diagnostic("[CRASH DAILY RAW EQUITY] recording unavailable: " + type(exc).__name__)

    def _record_daily_equity(self, equity, instant):
        """Publish already-validated live equity for read-only daily Sheets.

        No new Binance requests; write errors never block real TP/BUY.
        """
        try:
            from pathlib import Path
            data_dir = Path(os.getenv("DATA_DIR", "/data"))
            data_dir.mkdir(parents=True, exist_ok=True)
            path = data_dir / "crash_live_equity_observation.json"
            temp = path.with_suffix(".json.tmp")
            payload = {"mode": "LIVE_VERIFIED", "sampled_at": instant.isoformat(),
                       "last_equity": str(equity),
                       "definition": "TOTAL_MARGIN_BALANCE_MINUS_VERIFIED_USDT_TRANSFERS"}
            with temp.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, path)
        except (OSError, ValueError, TypeError) as exc:
            self.ex.log("[CRASH DAILY EQUITY] recording unavailable: " + type(exc).__name__)

    def _diagnostic(self, message):
        # Observability must never affect a trading decision.
        try:
            logger = getattr(self.ex, "log", None)
            if callable(logger):
                logger(message)
        except Exception:
            pass

    def _log_equity(self, wallet, unreal, raw, transfers, equity, target, force_income):
        st = self.state or {}
        self._diagnostic(
            f"[PROFIT EQUITY CHECK] phase={st.get('phase', 'INITIALIZING')}; "
            f"wallet={wallet}; unrealized={unreal}; raw_equity={raw}; "
            f"net_transfers={transfers}; adjusted_equity={equity}; "
            f"target={target}; delta={equity-target}; "
            f"threshold_met={int(equity >= target)}; force_income={int(force_income)}; "
            f"completed={st.get('completed_cycles', 0)}"
        )

    @staticmethod
    def raw_target_equity():
        """Explicit opt-in: the fixed target is a real account equity amount."""
        return os.getenv("CRASH_FIXED_PROFIT_RAW_EQUITY", "1") == "1"

    def _sample(self, force_income=False):
        """Validate Binance account equity before any target comparison.

        Keep transfer-adjusted historical reporting independent of the optional
        raw-account target. No transfer or income-history error may change a
        validated raw target observation.
        """
        data_dir = os.getenv("DATA_DIR", "/data")
        config_path = os.path.join(data_dir, "daily_profit_lock_paper_settings.json")
        if os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as handle:
                config = json.load(handle)
        else:
            config = {"target_pct": os.getenv("DAILY_PROFIT_PAPER_TARGET_PCT", "5")}
        pct = D("1")  # User-defined fixed live target: 1% per completed cycle
        if not D("0.5") <= pct <= D("20"):
            raise ValueError("INVALID_USER_CONFIGURED_PERCENT")
        now = datetime.fromtimestamp(self.ex.clock(), timezone.utc)
        acc = self.ex.broker.request("GET", "/fapi/v3/account")
        if not isinstance(acc, dict):
            raise ValueError("INVALID_ACCOUNT_RESPONSE")
        # Binance account responses may omit multiAssetsMargin or encode it as
        # a string. Margin mode is not required for USDT-valued account totals.
        # Validate equity fields below instead of rejecting valid responses.
        assets = acc.get("assets")
        if not isinstance(assets, list):
            raise ValueError("INVALID_ACCOUNT_ASSETS")
        # In Multi-Assets mode Binance reports account totals in USDT value.
        # Do not reject non-USDT collateral; use validated account-wide equity.
        wallet = D(str(acc["totalWalletBalance"]))
        unreal = D(str(acc["totalUnrealizedProfit"]))
        raw = D(str(acc["totalMarginBalance"]))
        if raw <= 0 or abs(raw - wallet - unreal) > D("0.1"):
            raise ValueError("INCONSISTENT_ACCOUNT_EQUITY")

        # Reporting only; reuses the already validated account response.
        self._record_raw_daily_equity(raw, now)

        if self.raw_target_equity():
            target = D(str(self.state["target"])) if self.state else raw * (D("1") + pct / 100)
            try:
                # Do not change the existing cashflow-adjusted daily report.
                # Routine reconciliation is reporting-only, not a trigger prerequisite.
                self._sample_adjusted(raw, wallet, unreal, pct, now, False)
            except Exception as exc:
                self._diagnostic("[PROFIT REPORT CASHFLOW DEFERRED] " + type(exc).__name__)
            self._diagnostic(f"[PROFIT RAW TARGET EQUITY] raw_equity={raw}; target={target}; "
                             f"delta={raw-target}; threshold_met={int(raw >= target)}; "
                             "basis=TOTAL_MARGIN_BALANCE")
            return raw, pct, target, now

        return self._sample_adjusted(raw, wallet, unreal, pct, now, force_income)

    def _sample_adjusted(self, raw, wallet, unreal, pct, now, force_income):
        # On activation, import the already-published current fixed target.
        # No historical target reconstruction and no silent %1 substitution.
        if self.state is None:
            self._record_daily_equity(raw, now)
            initial_target = raw * (D("1") + pct / 100)
            self._log_equity(wallet, unreal, raw, D("0"), raw, initial_target, force_income)
            return raw, pct, initial_target, now

        st = self.state
        target = D(str(st["target"]))
        now_ms = int(self.ex.clock() * 1000)
        base = int(st.get("cashflow_from_ms") or 0)
        if base == 0:
            # First authenticated observation of a newly initialized lock.
            st["cashflow_from_ms"] = now_ms
            st["cashflow_checked_ms"] = now_ms
            st["cashflow_seen"] = []
            st["cashflow_total"] = "0"
            self._save(st)
            self._record_daily_equity(raw, now)
            self._log_equity(wallet, unreal, raw, D("0"), raw, target, force_income)
            return raw, pct, target, now
        previous = int(st.get("cashflow_checked_ms") or 0)
        if previous < base or now_ms - previous > 6 * 24 * 3600 * 1000:
            raise ValueError("CASHFLOW_HISTORY_GAP")
        # Check transfer/income history at most once per ten minutes during
        # ordinary monitoring. A possible profit-target hit forces a fresh
        # income reconciliation before any closing lock can be triggered.
        if not force_income and now_ms - previous < 600_000:
            adjusted = raw - D(str(st.get("cashflow_total", "0")))
            if adjusted <= 0:
                raise ValueError("INVALID_ADJUSTED_EQUITY")
            self._record_daily_equity(adjusted, now)
            self._log_equity(wallet, unreal, raw, raw-adjusted, adjusted, target, force_income)
            return adjusted, pct, target, now
        # Re-read five minutes to absorb late-arriving income records.
        start = max(base + 1, previous - 300000)
        rows = self.ex.broker.request("GET", "/fapi/v1/income",
                         {"startTime": start, "endTime": now_ms, "limit": 1000})
        if not isinstance(rows, list) or len(rows) >= 1000:
            raise ValueError("CASHFLOW_HISTORY_INCOMPLETE")
        seen = set(st.get("cashflow_seen", []))
        total = D(str(st.get("cashflow_total", "0")))
        transfer_types = {
            "TRANSFER", "INTERNAL_TRANSFER", "CROSS_COLLATERAL_TRANSFER",
            "COIN_SWAP_DEPOSIT", "COIN_SWAP_WITHDRAW",
            "STRATEGY_UMFUTURES_TRANSFER"
        }
        for row in rows:
            if row.get("incomeType") not in transfer_types:
                continue
            stamp = int(row["time"])
            if stamp <= base or stamp > now_ms:
                continue
            if row.get("asset") != "USDT":
                raise ValueError("NON_USDT_CASHFLOW")
            key = str(row.get("incomeType")) + ":" + str(
                row.get("tranId") or (
                    str(stamp) + ":" + str(row.get("income")) + ":" +
                    str(row.get("info"))))
            if key in seen:
                continue
            total += D(str(row["income"]))
            seen.add(key)
        # Strictly retain deduplication history. Removing keys could double
        # count transfers in overlapping future Binance income queries.
        st["cashflow_seen"] = sorted(seen)
        st["cashflow_total"] = str(total)
        st["cashflow_checked_ms"] = now_ms
        self._save(st)
        adjusted = raw - total
        if adjusted <= 0:
            raise ValueError("INVALID_ADJUSTED_EQUITY")
        self._record_daily_equity(adjusted, now)
        self._log_equity(wallet, unreal, raw, total, adjusted, target, force_income)
        return adjusted, pct, target, now

    def _positions(self):
        return self.ex.broker.positions()

    def _orders(self):
        # Both regular and Algo lists are required to verify closing state.
        normal = self.ex.broker.request("GET", "/fapi/v1/openOrders",
                                        budget_priority="protect")
        algo = self.ex.broker.request("GET", "/fapi/v1/openAlgoOrders",
                                      budget_priority="protect")
        if not isinstance(normal, list) or not isinstance(algo, list):
            raise ValueError("INVALID_ACCOUNT_ORDERS")
        return normal, algo

    def _tracked_ids(self):
        entries, exits = set(), set()
        for order in self.ex.state["orders"].values():
            if order.get("entry_id"):
                entries.add(order["entry_id"])
            if order.get("tp_id"):
                exits.add(order["tp_id"])
        st = self.state or {}
        for item in st.get("exit_plan", {}).values():
            exits.add(item["id"])
        return entries, exits

    def _verify(self):
        entries, exits = self._tracked_ids()
        positions = self._positions()
        normal, algo = self._orders()
        snapshot = self.state.get("position_snapshot") or []
        return reconcile_close(snapshot, positions, normal, algo, entries, exits), positions, normal, algo

    def _block(self):
        self.ex.enabled.clear()
        # Discard stale retry candidates while keeping all TP protection alive.
        self.ex.preflight_retries.clear()

    def _build_snapshot(self, positions):
        result = []
        for p in positions:
            amt = D(str(p["positionAmt"]))
            if not amt:
                continue
            side = p.get("positionSide", "BOTH")
            if side not in ("BOTH", "LONG", "SHORT"):
                raise ValueError("INVALID_HEDGE_SIDE")
            mark = D(str(p["markPrice"]))
            if mark <= 0:
                raise ValueError("INVALID_MARK_PRICE")
            result.append({"symbol": p["symbol"], "position_side": side,
                           "amount": str(amt), "price": str(mark)})
        return result

    def _cancel_verified_entries(self, normal):
        ids, _ = self._tracked_ids()
        for item in normal:
            cid = item.get("clientOrderId")
            if cid not in ids:
                continue
            # Only cancel an explicitly tracked, ordinary opening order.
            if item.get("side") != "BUY" or item.get("type") != "LIMIT":
                continue
            self.ex.broker.cancel_entry(item["symbol"], cid)

    def _cancel_owned_existing_tp(self, normal):
        _, tp_ids = self._tracked_ids()
        for item in normal:
            cid = item.get("clientOrderId")
            if cid not in tp_ids or not str(cid).startswith("cbn"):
                continue
            # Never cancel an unowned or manually submitted TP.
            self.ex.broker.cancel_owned_tp(item["symbol"], cid)

    def _prepare_exits(self, positions, normal, algo):
        """Cancel every account order during a verified target-close cycle.

        Includes manual orders. Only invoked after a persisted CLOSING trigger.
        Binance confirmation is checked again before any new LIMIT exit.
        """
        if (self.state or {}).get("phase") != "CLOSING" or not self.state.get("cycle_id"):
            raise ValueError("CLOSE_CYCLE_NOT_CONFIRMED")
        planned_ids = {v.get("id") for v in (self.state.get("exit_plan") or {}).values()}
        for order in normal:
            if order.get("clientOrderId") in planned_ids:
                continue  # Already submitted cycle close; never cancel/reissue it.
            symbol = order.get("symbol")
            order_id = order.get("orderId")
            client_id = order.get("clientOrderId")
            if not symbol or (order_id is None and not client_id):
                raise ValueError("UNIDENTIFIED_OPEN_ORDER")
            payload = {"symbol": symbol}
            if order_id is not None:
                payload["orderId"] = order_id
            else:
                payload["origClientOrderId"] = client_id
            self.ex.broker.request("DELETE", "/fapi/v1/order", payload)
        for order in algo:
            symbol = order.get("symbol")
            algo_id = order.get("algoId")
            client_id = order.get("clientAlgoId")
            if not symbol or (algo_id is None and not client_id):
                raise ValueError("UNIDENTIFIED_ALGO_ORDER")
            payload = {"symbol": symbol}
            if algo_id is not None:
                payload["algoId"] = algo_id
            else:
                payload["clientAlgoId"] = client_id
            self.ex.broker.request("DELETE", "/fapi/v1/algoOrder", payload)

    def _exit_one(self, item, live):
        key = item["symbol"] + "|" + item["position_side"]
        plan = self.state.setdefault("exit_plan", {})
        if key in plan:
            # NEVER resubmit after an uncertain write. Broker operator must
            # verify the deterministic client ID and position quantities.
            return
        side = "SELL" if D(str(live["positionAmt"])) > 0 else "BUY"
        position_side = live.get("positionSide", "BOTH")
        if position_side not in ("BOTH", "LONG", "SHORT"):
            raise ValueError("UNSUPPORTED_POSITION_MODE")
        info = self.ex.broker.info(item["symbol"], budget_priority="protect")
        filters = {x["filterType"]: x for x in info["filters"]}
        from crash_night import rounded
        tick = D(str(filters["PRICE_FILTER"]["tickSize"]))
        lot = D(str(filters["LOT_SIZE"]["stepSize"]))
        # Fresh current mark price, not a stale trigger snapshot. A favorable
        # price movement may fill immediately; it is still LIMIT, not MARKET.
        mark = D(str(live["markPrice"]))
        if not mark.is_finite() or mark <= 0:
            raise ValueError("INVALID_CURRENT_MARK_PRICE")
        price = rounded(mark, tick, up=(side == "SELL"))
        qty = rounded(abs(D(str(live["positionAmt"]))), lot)
        if price <= 0 or qty <= 0 or qty > abs(D(str(live["positionAmt"]))):
            raise ValueError("INVALID_LIMIT_CLOSE_QUANTITY")
        cid = "plc" + hashlib.sha256(
            (str(self.state.get("cycle_id") or self.state["triggered_day"]) + "|" + key).encode()
        ).hexdigest()[:24]
        payload = {"symbol": item["symbol"], "side": side, "type": "LIMIT",
                   "timeInForce": "GTC", "quantity": str(qty),
                   "price": str(price), "newClientOrderId": cid}
        if position_side == "BOTH":
            payload["reduceOnly"] = "true"
        else:
            payload["positionSide"] = position_side
        # Persist exact attempt before submission. On network timeout never
        # blindly issue the same (or another) close again.
        plan[key] = {"id": cid, "payload": payload, "status": "UNKNOWN"}
        self._save(self.state)
        self.ex.broker.request("POST", "/fapi/v1/order", payload)
        plan[key]["status"] = "SENT"
        self._save(self.state)

    def _closing_step(self):
        self._block()
        st = self.state
        verified, positions, normal, algo = self._verify()
        # A missing previously-submitted exit is not proof of completion.
        # If a position remains, halt retries and alert for manual review.
        live_keys = normalize_positions(positions)
        open_ids = {str(o.get("clientOrderId") or o.get("clientAlgoId") or "")
                    for o in normal + algo}
        for key, attempt in (st.get("exit_plan") or {}).items():
            symbol, position_side = key.split("|", 1)
            if (symbol, position_side) in live_keys and attempt["id"] not in open_ids:
                self._alert("LIMIT kapanış emri Binance açık emirlerinde görülmüyor: "
                            + symbol + " " + position_side + "; pozisyon hâlâ açık. "
                            "Otomatik tekrar yok; manuel kontrol gerekiyor.")
        if verified["all_clear"]:
            now = datetime.fromtimestamp(self.ex.clock(), timezone.utc)
            completed = closing_verified(st, True, True, True, now)
            # Closing is exchange-confirmed; immediately arm the next cycle.
            equity, pct, _, _ = self._sample()
            self._save(roll_after_midnight(completed, equity, pct, now, True, True, True))
            if not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                self.ex.enabled.set()
            next_phase = (self.state or {}).get("phase", "UNKNOWN")
            self.ex.log("[PROFIT CYCLE] BINANCE VERIFIED FLAT; lock released; next_phase=%s; entries_enabled=%s" %
                        (next_phase, self.ex.enabled.is_set()))
            self.ex.alert("✅ SABİT KÂR HEDEFİ | Binance pozisyon ve emirleri sıfır doğrulandı; "
                          "kapanış kilidi kaldırıldı. Yeni alış durumu: " +
                          ("AÇIK" if self.ex.enabled.is_set() else "KAPALI (başka kontrol)"))
            return
        # Cancel account-wide pending orders, including manual and algo orders.
        # Do not submit a close until Binance confirms both order books empty.
        planned_ids = {v.get("id") for v in (st.get("exit_plan") or {}).values()}
        unexpected = [o for o in normal if o.get("clientOrderId") not in planned_ids]
        if unexpected or algo:
            self._prepare_exits(positions, unexpected, algo)
            _, positions, normal, algo = self._verify()
            if any(o.get("clientOrderId") not in planned_ids for o in normal) or algo:
                return
        current = normalize_positions(positions)
        snap_keys = {(x["symbol"], x["position_side"])
                     for x in st["position_snapshot"]}
        # Late entry fills may appear after an acknowledged cancellation.
        # Freeze each newly discovered position once, before any exit POST.
        for row in positions:
            qty = D(str(row["positionAmt"]))
            key = (row["symbol"], row.get("positionSide", "BOTH"))
            if qty and key not in snap_keys:
                added = self._build_snapshot([row])[0]
                st["position_snapshot"].append(added)
                snap_keys.add(key)
                self._save(st)
        for item in st["position_snapshot"]:
            live_amount = current.get((item["symbol"], item["position_side"]))
            if live_amount is None:
                continue
            row = next(p for p in positions if p["symbol"] == item["symbol"]
                       and p.get("positionSide", "BOTH") == item["position_side"]
                       and D(str(p["positionAmt"])) != 0)
            self._exit_one(item, row)

    def _legacy_read_only_step(self):
        """Quarantine old cycles: inspect only, never cancel or place orders.

        A legacy snapshot is not an immutable target-time list. In particular,
        new manual orders must not be swept while waiting for old exits.
        """
        self._block()
        verified, _, _, _ = self._verify()
        if verified["all_clear"]:
            now = datetime.fromtimestamp(self.ex.clock(), timezone.utc)
            completed = closing_verified(self.state, True, True, True, now)
            equity, pct, _, _ = self._sample()
            self._save(roll_after_midnight(completed, equity, pct, now, True, True, True))
            if not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                self.ex.enabled.set()
            self.ex.alert("✅ SABİT KÂR HEDEFİ | Eski döngü Binance üzerinde boş doğrulandı; kilit kaldırıldı.")
        else:
            # Legacy cycles must never sweep new orders or add new positions.
            # Release the BUY lock only if each still-live frozen position has
            # an exchange-visible LIMIT close order from this very cycle.
            st = self.state
            snapshots = st.get("position_snapshot") or []
            plan = st.get("exit_plan") or {}
            positions = normalize_positions(self._positions())
            normal, algo = self._orders()
            open_ids = {str(o.get("clientOrderId") or o.get("clientAlgoId") or "")
                        for o in normal + algo}
            safe = bool(snapshots and plan and st.get("cycle_id"))
            for snap in snapshots:
                symbol, side = snap["symbol"], snap["position_side"]
                qty = positions.get((symbol, side))
                if qty is None:
                    continue
                original = D(str(snap["amount"]))
                attempt = plan.get(symbol + "|" + side)
                if (qty * original <= 0 or abs(qty) > abs(original) or
                        not attempt or attempt.get("status") != "SENT" or
                        str(attempt.get("id", "")) not in open_ids):
                    safe = False
                    break
            if safe:
                # WATCH_EXITS never places/cancels orders. Snapshot symbols
                # remain reserved until their old exits actually clear.
                st["one_shot_v2"] = True
                st["phase"] = "WATCH_EXITS"
                st["one_shot_released_at"] = self.ex.clock()
                self._save(st)
                if not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                    self.ex.enabled.set()
                self.ex.log("[PROFIT CYCLE LEGACY] Binance old LIMIT closes verified; entry lock released; reserved=%s" %
                            ",".join(sorted(self.closing_symbols())))
                self.ex.alert("✅ SABİT KÂR | Eski LIMIT kapanış emirleri Binance'de doğrulandı; "
                              "diğer coinlerde otomatik alış serbest. Eski emirler izleniyor.")
            else:
                self._alert("Eski kapanış döngüsü salt okunur korumada. "
                            "Bütün açık eski pozisyonların LIMIT kapanışları Binance'de "
                            "doğrulanamadı; otomatik alış kilidi güvenlik için korunuyor.")

    def closing_symbols(self):
        """Symbols reserved by this exact snapshot; never attach new entries."""
        st = self.state or {}
        if not st.get("one_shot_v2") or st.get("phase") not in ("CLOSING", "WATCH_EXITS"):
            return {key.split("|")[0] for key in st.get("carried", {})}
        return {p["symbol"] for p in st.get("position_snapshot", [])}

    def _verify_limit(self, key, attempt, qty, normal):
        symbol, side = key.split("|")
        payload = attempt["payload"]
        matches = [o for o in normal if o.get("clientOrderId") == attempt["id"]]
        if len(matches) != 1:
            raise ValueError("LIMIT_MISSING " + symbol)
        order = matches[0]
        if D(order["price"]) != D(payload["price"]):
            raise ValueError("LIMIT_PRICE_CHANGED " + symbol)
        if D(order["origQty"]) - D(order["executedQty"]) != abs(qty):
            raise ValueError("LIMIT_REMAINDER_CHANGED " + symbol)
        if (order["symbol"] != symbol or order["positionSide"] != side
                or order["side"] != ("SELL" if qty > 0 else "BUY")
                or order["type"] != "LIMIT" or order["timeInForce"] != "GTC"
                or order["status"] not in ("NEW", "PARTIALLY_FILLED")
                or (side == "BOTH" and str(order["reduceOnly"]).lower() != "true")
                or D(order["origQty"]) != D(payload["quantity"])
                ):
            raise ValueError("LIMIT_MISMATCH " + symbol)
        return order

    def _remaining(self, plans, live, normal):
        remaining = {}
        for key, attempt in plans.items():
            qty = live.get(tuple(key.split("|")))
            if qty is None:
                if any(o.get("clientOrderId") == attempt["id"] for o in normal):
                    raise ValueError("FLAT_WITH_OPEN_LIMIT " + key)
                continue
            self._verify_limit(key, attempt, qty, normal)
            remaining[key] = attempt
        flat = {key.split("|")[0] for key in plans} - {symbol for symbol, side in live}
        for order in self.ex.state["orders"].values():
            if order.get("symbol") in flat and order.get("phase") in ("PROTECTED", "TP_UNKNOWN"):
                order.update(phase="CLOSED_EXTERNALLY", flat_confirmed_at=self.ex.clock(),
                             close_verification="PROFIT_ONE_SHOT_LIVE_FLAT")
        return remaining

    def _roll_confirmed(self, equity, instant, normal, live):
        st = self.state
        plans = st.get("exit_plan", {})
        for snap in st["position_snapshot"]:
            key = snap["symbol"], snap["position_side"]
            if key in live and "|".join(key) not in plans:
                raise ValueError("NO_CONFIRMED_EXIT " + key[0])
        try:
            remaining = self._remaining(plans, live, normal)
        except ValueError as exc:
            # Previously released cycles need a target even if an old order was
            # changed outside the bot. Keep its ownership reservation and
            # require a fresh verification before any exchange mutation.
            if st["phase"] != "WATCH_EXITS":
                raise
            self.ex.log("[PROFIT CARRY REVIEW] " + str(exc)[:80])
            remaining = dict(plans)
        self._arm_next(equity, instant, remaining)

    def _amend_limit(self, key, old, match, normal):
        from crash_night import rounded
        qty = D(match["positionAmt"])
        order = self._verify_limit(key, old, qty, normal)
        symbol = order["symbol"]
        info = self.ex.broker.info(symbol, budget_priority="protect")
        tick = next(D(f["tickSize"]) for f in info["filters"]
                    if f["filterType"] == "PRICE_FILTER")
        price = rounded(D(match["markPrice"]), tick, up=qty > 0)
        if not price.is_finite() or price <= 0:
            raise ValueError("INVALID_AMEND_PRICE")
        plan = self.state["exit_plan"]
        if price == D(order["price"]):
            plan[key] = old
            self._save(self.state)
            return
        # Keep original total quantity including prior fills. Never cancel and
        # replace on timeout. A subsequent poll must verify the amended price.
        plan[key] = dict(old, payload=dict(old["payload"], price=str(price)),
                         status="UNKNOWN")
        self._save(self.state)
        self.ex.broker.request("PUT", "/fapi/v1/order", {
            "symbol": symbol, "origClientOrderId": old["id"],
            "side": order["side"], "quantity": order["origQty"], "price": str(price)})
        plan[key]["status"] = "SENT"
        self._save(self.state)

    def _one_shot_close(self, equity, instant):
        """Finish the frozen target-time exit plan, never sweep new manual orders."""
        st = self.state
        self._block()
        positions = normalize_positions(self._positions())
        normal, algo = self._orders()
        carried = st.get("carried", {})
        keep = {a["id"] for a in carried.values()}
        initial_ids = set(st.get("initial_order_ids") or []) - keep
        # Only the orders present when the target fired may be cancelled.
        for order in normal + algo:
            cid = str(order.get("clientOrderId") or order.get("clientAlgoId") or "")
            if cid not in initial_ids:
                continue
            symbol = order.get("symbol")
            if not symbol:
                raise ValueError("INITIAL_ORDER_SYMBOL_MISSING")
            if "algoId" in order or "clientAlgoId" in order:
                payload = {"symbol": symbol}
                if order.get("algoId") is not None:
                    payload["algoId"] = order["algoId"]
                else:
                    payload["clientAlgoId"] = cid
                self.ex.broker.request("DELETE", "/fapi/v1/algoOrder", payload)
            else:
                payload = {"symbol": symbol}
                if order.get("orderId") is not None:
                    payload["orderId"] = order["orderId"]
                else:
                    payload["origClientOrderId"] = cid
                self.ex.broker.request("DELETE", "/fapi/v1/order", payload)
        normal, algo = self._orders()
        if any(str(o.get("clientOrderId") or o.get("clientAlgoId") or "") in initial_ids
               for o in normal + algo):
            return
        live = normalize_positions(self._positions())
        planned = st.setdefault("exit_plan", {})
        # Snapshot is immutable: later positions are NEVER added.
        for snap in st.get("position_snapshot", []):
            symbol, side = snap["symbol"], snap["position_side"]
            key = (symbol, side)
            qty = live.get(key)
            if qty is None:
                continue
            original = D(str(snap["amount"]))
            if qty * original <= 0 or abs(qty) > abs(original):
                self._alert("Tek seferlik kapanışta " + symbol +
                            " miktarı/yönü değişti. Emir yenilenmedi; kontrol gerekli.")
                return
            if symbol + "|" + side in planned:
                continue
            # New manual orders on a snapshot symbol are not silently removed.
            unexpected = [o for o in normal + algo
                          if o.get("symbol") == symbol and
                          str(o.get("clientOrderId") or o.get("clientAlgoId") or "")
                          not in (keep | {x.get("id") for x in planned.values()})]
            if unexpected:
                self._alert("Kapanış öncesinde " + symbol +
                            " üzerinde yeni emir var. Müdahale edilmedi; kontrol gerekli.")
                return
            rows = self._positions()
            match = next((p for p in rows if p.get("symbol") == symbol and
                          p.get("positionSide", "BOTH") == side and
                          D(str(p.get("positionAmt", "0"))) == qty), None)
            if match is None:
                return
            name = "|".join(key)
            if name in carried:
                self._amend_limit(name, carried[name], match, normal)
            else:
                self._exit_one(snap, match)
        # Require confirmed live exchange acknowledgement for every still-open snapshot.
        normal, algo = self._orders()
        seen = {str(o.get("clientOrderId") or o.get("clientAlgoId") or "")
                for o in normal + algo}
        live = normalize_positions(self._positions())
        for snap in st.get("position_snapshot", []):
            key = snap["symbol"] + "|" + snap["position_side"]
            if (snap["symbol"], snap["position_side"]) in live:
                attempt = planned.get(key)
                if attempt and attempt.get("status") == "UNKNOWN" and attempt["id"] in seen:
                    self._verify_limit(key, attempt, live[(snap["symbol"], snap["position_side"])], normal)
                    attempt["status"] = "SENT"
                    self._save(st)
                if not attempt or attempt.get("status") != "SENT" or attempt["id"] not in seen:
                    self._alert("Kapanış LIMIT emri doğrulanamadı: " + snap["symbol"] +
                                ". Kilit korunuyor; tekrar emir yok.")
                    return
        if st.get("cycle_mode") and self.cycle_settings()["enabled"]:
            self._roll_confirmed(equity, instant, normal, live)
            if not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                self.ex.enabled.set()
            return
        st["phase"] = "WATCH_EXITS"
        st["one_shot_released_at"] = self.ex.clock()
        self._save(st)
        if not self.ex.state.get("paused") and not self.ex.state.get("halt"):
            self.ex.enabled.set()
        self.ex.log("[PROFIT CYCLE ONE SHOT] initial closing orders confirmed; "
                    "new BUYs allowed on other symbols; frozen_symbols=%s" %
                    ",".join(sorted(self.closing_symbols())))
        self.ex.alert("✅ SABİT KÂR TEK SEFERLİK | İlk pozisyonların LIMIT "
                      "kapanış emirleri doğrulandı. Yeni alışlar farklı coinlerde "
                      "serbest; eski kapanışlar ayrıca takip ediliyor.")

    def _watch_one_shot(self, equity, instant):
        st = self.state
        normal, algo = self._orders()
        live = normalize_positions(self._positions())
        seen = {str(o.get("clientOrderId") or o.get("clientAlgoId") or "")
                for o in normal + algo}
        all_done = True
        for snap in st.get("position_snapshot", []):
            symbol, side = snap["symbol"], snap["position_side"]
            key = symbol + "|" + side
            attempt = (st.get("exit_plan") or {}).get(key)
            if (symbol, side) in live:
                all_done = False
                if not attempt or attempt["id"] not in seen:
                    self._alert("Tek seferlik kapanış hâlâ açık: " + symbol +
                                "; LIMIT emir doğrulanamadı. Otomatik tekrar yok.")
            elif attempt and attempt["id"] in seen:
                all_done = False
            else:
                # Never assume TP filled: only live-flat verification is known.
                for order in self.ex.state["orders"].values():
                    if (order.get("symbol") == symbol and
                            order.get("phase") in ("PROTECTED", "TP_UNKNOWN")):
                        order["phase"] = "CLOSED_EXTERNALLY"
                        order["close_verification"] = "PROFIT_ONE_SHOT_LIVE_FLAT"
                        order["flat_confirmed_at"] = self.ex.clock()
                self.ex.save()
        if (not all_done and st.get("phase") == "WATCH_EXITS" and st.get("cycle_mode")
                and st.get("one_shot_v2") and self.cycle_settings()["enabled"]):
            self._roll_confirmed(equity, instant, normal, live)
            return
        if all_done:
            if st.get("phase") != "DONE_DAY":
                st["phase"] = "DONE_DAY"
                self._save(st)
                self.ex.log("[PROFIT CYCLE ONE SHOT] tracked exits flat; "
                            + ("recurring target rearm pending" if self.cycle_settings()["enabled"]
                               else "no new target until next Paris day"))
            if self.cycle_settings()["enabled"]:
                self._cycle_arm(equity, instant)
            elif instant.astimezone(PARIS).date().isoformat() != st.get("triggered_day"):
                new = initial_state(equity, D("1"), instant)
                for field in ("cashflow_from_ms", "cashflow_checked_ms",
                              "cashflow_seen", "cashflow_total"):
                    new[field] = st.get(field)
                self._save(new)
                self.ex.log("[PROFIT CYCLE ONE SHOT] new day target initialized")

    def _reconcile_restart(self):
        """Clear a stale lock at process startup only when Binance is fully flat.

        A persisted closing cycle with live positions/orders must be resumed,
        never forgotten; otherwise restart could allow overlapping exposure.
        """
        if self._startup_reconciled:
            return
        self._startup_reconciled = True
        st = self.state or {}
        phase = st.get("phase")
        if phase in (None, "WAIT_TARGET", "WATCH_EXITS", "DONE_DAY"):
            return
        if (self.cycle_settings()["enabled"] and phase == "CLOSING"
                and st.get("one_shot_v2") and st.get("cycle_id")):
            # Even if the exchange is already flat after a restart, preserve
            # this cycle's durable snapshot and count its completion exactly once.
            # The normal CLOSING -> WATCH_EXITS -> DONE_DAY verifier handles it.
            self.ex.log("[PROFIT CYCLE RECURRING] restart resumes recorded LIMIT close cycle")
            return
        if phase == "ERROR_LOCK" and not any(
                st.get(k) for k in ("cycle_id", "position_snapshot", "exit_plan")):
            self.ex.state.pop("profit_lock_live", None)
            self.ex.save()
            self.ex.log("[PROFIT CYCLE] restart cleared untriggered error lock")
            return
        try:
            positions = normalize_positions(self._positions())
            normal, algo = self._orders()
            if positions or normal or algo:
                self.ex.log("[PROFIT CYCLE] restart retains active closing lock: positions=%d orders=%d algo=%d" %
                            (len(positions), len(normal), len(algo)))
                return
            self.ex.state.pop("profit_lock_live", None)
            self.ex.save()
            self.ex.log("[PROFIT CYCLE] restart verified flat account; stale lock cleared; new target will initialize")
            if not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                self.ex.enabled.set()
            self.ex.alert("✅ SABİT KÂR HEDEFİ | Yeniden başlatmada Binance hesap boş doğrulandı; "
                          "eski kapanış kilidi kaldırıldı. Yeni alış: " +
                          ("AÇIK" if self.ex.enabled.is_set() else "KAPALI"))
        except Exception as exc:
            self.ex.log("[PROFIT CYCLE] restart reconciliation unavailable: %s; lock retained" %
                        type(exc).__name__)

    def step(self):
        self._reconcile_restart()
        st = self.state or {}
        if st.get("phase") == "ERROR_LOCK" and not any(
                st.get(key) for key in ("cycle_id", "position_snapshot", "exit_plan")):
            # Recover only an untriggered monitor error. Never reset a real
            # closing cycle, its exchange orders, or its persisted snapshot.
            self.ex.state.pop("profit_lock_live", None)
            self.ex.save()
            self.ex.log("[PROFIT CYCLE] cleared stale untriggered ERROR_LOCK; monitoring reinitializes")
            if not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                self.ex.enabled.set()
        if not self.active() or self.ex.clock() < self.next_poll:
            return
        # Routine exchange observations after a fully completed cycle are
        # five-minute checks.  Pending targets and active LIMIT-close cycles
        # retain two-minute monitoring; new BUY/TP events are handled by the
        # executor's separate immediate account-event path.
        poll_seconds = 300 if (self.state or {}).get("phase") == "DONE_DAY" else 120
        self.next_poll = self.ex.clock() + poll_seconds
        if self.locked():
            self._block()
        try:
            if self.raw_target_equity() and self.cycle_settings()["enabled"]:
                settings = self.ex.state.setdefault("profit_cycle_settings", {})
                if not settings.get("raw_equity_target_v1"):
                    # Migration is deliberately once-only; keep the existing
                    # target, prior close orders, and completed-cycle history.
                    settings["pct"] = "1"
                    settings["raw_equity_target_v1"] = True
                    self.ex.save()
                    self._diagnostic("[PROFIT RAW TARGET MIGRATION] basis=TOTAL_MARGIN_BALANCE; next_pct=1")
            equity, pct, imported_target, instant = self._sample()
            st = self.state
            if st and st.pop("monitor_error", None):
                self._save(st)
                if st.get("phase") == "WAIT_TARGET" and not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                    self.ex.enabled.set()
            if not st:
                st = initial_state(equity, pct, instant)
                # Retain the existing frozen target rather than using a
                # freshly computed transient intraday high.
                st["target"] = str(imported_target)
                st["reference"] = str(imported_target / (D("1") + pct / 100))
                start_ms = int(self.ex.clock() * 1000)
                st.update(cashflow_from_ms=start_ms, cashflow_checked_ms=start_ms,
                          cashflow_seen=[], cashflow_total="0")
                self._save(st)
            # Explicit operator re-arm for today's already completed one-shot cycle.
            # The marker is persisted before observing the new target, so a
            # restart cannot reopen the same completed cycle a second time.
            if self.cycle_settings()["enabled"] and st.get("phase") == "DONE_DAY":
                self._cycle_arm(equity, instant)
                st = self.state
            if self.cycle_settings()["enabled"]:
                self._cycle_initialize(instant)
                st = self.state
            rearm_marker = "2026-11-30:1170"
            if (not self.cycle_settings()["enabled"] and
                    st.get("phase") == "DONE_DAY" and
                    os.getenv("CRASH_FIXED_TARGET_ONCE", "").strip() == rearm_marker and
                    self.ex.state.get("profit_target_once_applied") != rearm_marker):
                prior = {(p["symbol"], p["position_side"])
                         for p in st.get("position_snapshot", [])}
                live = normalize_positions(self._positions())
                normal, algo = self._orders()
                open_ids = {str(o.get("clientOrderId") or o.get("clientAlgoId") or "")
                            for o in normal + algo}
                prior_exit_ids = {x.get("id") for x in (st.get("exit_plan") or {}).values()}
                if not (prior.intersection(live) or prior_exit_ids.intersection(open_ids)):
                    armed = initial_state(equity, pct, instant)
                    for field in ("cashflow_from_ms", "cashflow_checked_ms",
                                  "cashflow_seen", "cashflow_total"):
                        if field in st:
                            armed[field] = st[field]
                    armed["target"] = "1170"
                    armed["one_off_target"] = rearm_marker
                    self.ex.state["profit_target_once_applied"] = rearm_marker
                    self._save(armed)
                    st = armed
                    # Re-armed target monitoring must resume at two minutes.
                    self.next_poll = self.ex.clock() + 120
                    self.ex.log("[PROFIT CYCLE] operator re-armed completed day once: 1170 USDT")
                else:
                    self.ex.log("[PROFIT CYCLE] re-arm deferred: prior exits still active")
            if st["phase"] == "WAIT_TARGET":
                if st.get("carried"):
                    normal, _ = self._orders()
                    live = normalize_positions(self._positions())
                    try:
                        remaining = self._remaining(st["carried"], live, normal)
                    except ValueError as exc:
                        self.ex.log("[PROFIT CARRY REVIEW] " + str(exc)[:80])
                        if equity >= D(str(st["target"])):
                            raise
                        self._alert(str(exc)[:80] + " | Eski LIMIT kontrolü gerekli. Hedef izleniyor.")
                        remaining = st["carried"]
                    if remaining != st["carried"]:
                        st["carried"] = remaining
                        self._save(st)
                # Confirm a potential hit with a fresh account observation.
                # Only legacy adjusted targets require fresh income reconciliation.
                if equity >= D(str(st["target"])):
                    equity, pct, _, instant = self._sample(
                        force_income=not self.raw_target_equity())
                # One-off operator target, consumed durably before observation.
                # Never change a triggered close cycle or reapply after restart.
                override = os.getenv("CRASH_FIXED_TARGET_ONCE", "").strip()
                marker = "2026-11-30:1170"
                if (not self.cycle_settings()["enabled"] and override == marker and
                        self.ex.state.get("profit_target_once_applied") != marker):
                    target = D("1170")
                    if not target.is_finite() or target <= 0:
                        raise ValueError("INVALID_ONE_OFF_TARGET")
                    st["target"] = str(target)
                    st["one_off_target"] = marker
                    self.ex.state["profit_target_once_applied"] = marker
                    self._save(st)
                    self.ex.log("[PROFIT CYCLE] operator target held until close: 1170 USDT; 2026-11-30")
                new, hit = observe(st, equity, instant)
                self._diagnostic(
                    f"[PROFIT TARGET DECISION] phase={st['phase']}; "
                    f"{'raw_equity' if self.raw_target_equity() else 'adjusted_equity'}={equity}; target={st['target']}; "
                    f"delta={equity-D(str(st['target']))}; hit={int(hit)}; "
                    f"completed={st.get('completed_cycles', 0)}"
                )
                if hit:
                    self._block()
                    # Trigger and lock persist before any network mutations.
                    positions = self._positions()
                    new["position_snapshot"] = self._build_snapshot(positions)
                    new["exit_plan"] = {}
                    if os.getenv("CRASH_PROFIT_ONE_SHOT_V2", "0") == "1":
                        regular, algo = self._orders()
                        ids = [o.get("clientOrderId") or o.get("clientAlgoId")
                               for o in regular + algo]
                        if any(not x for x in ids):
                            raise ValueError("INITIAL_ORDER_ID_MISSING")
                        keep = {a["id"] for a in st.get("carried", {}).values()}
                        reserved = self.closing_symbols()
                        if any(o.get("symbol") in reserved and o.get("clientOrderId") not in keep
                               for o in regular + algo):
                            raise ValueError("CONFLICT_ON_CARRIED_SYMBOL")
                        new["initial_order_ids"] = [cid for cid in ids if cid not in keep]
                        new["one_shot_v2"] = True
                    new["cycle_id"] = str(int(self.ex.clock() * 1000))
                    self._save(new)
                    self._alert("Hedefe ulaşıldı; yalnız LIMIT kapanış başlatıldı. "
                                "Yeni alımlar kilitlendi.")
                    # Dispatch once in the trigger poll, after persisting the frozen plan.
                    if new["phase"] == "CLOSING" and new.get("one_shot_v2"):
                        self._one_shot_close(equity, instant)
                elif new != st:
                    self._save(new)
                return
            if st["phase"] == "CLOSING":
                if st.get("one_shot_v2"):
                    self._one_shot_close(equity, instant)
                else:
                    # Legacy persisted cycles have no immutable initial-order IDs.
                    # Never sweep account-wide orders or attach newer positions.
                    # Keep the entry lock until the legacy book is fully settled.
                    self._legacy_read_only_step()
            elif st["phase"] in ("WATCH_EXITS", "DONE_DAY"):
                self._watch_one_shot(equity, instant)
            elif st["phase"] in ("WAIT_REBASE", "WAIT_MIDNIGHT"):
                self._block()
                verify, _, _, _ = self._verify()
                new = roll_after_midnight(
                    st, equity, pct, instant, verify["positions_flat"],
                    verify["owned_entries_cleared"] and not verify["unknown_opening_orders"],
                    verify["closing_orders_cleared"] and not verify["unknown_closing_orders"])
                if new != st:
                    self._save(new)
                    if new["phase"] == "WAIT_TARGET" and not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                        self.ex.enabled.set()
        except Exception as err:
            # Monitoring failures must not disable entries unless a genuine
            # target-triggered closing cycle is underway.
            if self.locked() and (self.state or {}).get("phase") != "ERROR_LOCK":
                self._block()
            st = self.state or {"phase": "ERROR_LOCK", "target": None}
            st["monitor_error"] = type(err).__name__ + ": " + str(err)[:120]
            self._diagnostic(
                f"[PROFIT MONITOR ERROR] phase={st.get('phase')}; "
                f"target={st.get('target')}; error_type={type(err).__name__}; "
                f"api_code={getattr(err, 'code', None)}"
            )
            self._save(st)
            if st.get("phase") == "WAIT_TARGET" and not self.ex.state.get("paused") and not self.ex.state.get("halt"):
                self.ex.enabled.set()
            self._alert(type(err).__name__ + ": " + str(err)[:120] +
                        " | Kontrol gerekli, otomatik MARKET emri yok.")



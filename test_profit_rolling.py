import unittest
from decimal import Decimal
import test_profit_cycle_recurring as base
from profit_lock_live import LiveProfitLock


class RollingTests(unittest.TestCase):
    advance = base.RecurringProfitTests.advance
    position = base.RecurringProfitTests.position

    def setUp(self):
        base.RecurringProfitTests.setUp(self)
        self.b = b = self.ex.broker
        request = b.request
        self.timeout = False

        def exchange(method, path, params=None, **kw):
            if method == "PUT":
                b.writes.append((method, path, dict(params)))
                order = next(o for o in b.regular if o["clientOrderId"] == params["origClientOrderId"])
                self.assertEqual(order["origQty"], params["quantity"])
                order["price"] = params["price"]
                if self.timeout:
                    raise TimeoutError()
                return order
            result = request(method, path, params, **kw)
            if method == "POST":
                b.regular[-1].update(positionSide=params.get("positionSide", "BOTH"),
                    origQty=params["quantity"], executedQty="0", price=params["price"],
                    status="NEW", type="LIMIT", timeInForce="GTC")
            return result
        b.request = exchange
        self.ctrl.step()
        b.positions_data = [self.position(str(i)+"USDT") for i in range(6)]
        self.poll("1185")
        self.assertEqual(self.ctrl.state["target"], "1196.85", self.ctrl.state.get("monitor_error"))
        self.assertEqual(len(b.writes), 6)
        b.positions_data = b.positions_data[:1]
        b.regular = b.regular[:1]
        b.positions_data[0]["markPrice"] = "102"

    def poll(self, balance):
        self.b.balance = Decimal(balance)
        self.advance()
        self.ctrl.step()

    def test_partial_and_new(self):
        self.b.positions_data[0]["positionAmt"] = "0.3"
        self.b.regular[0].update(executedQty="0.7", status="PARTIALLY_FILLED")
        self.b.positions_data.append(self.position())
        self.poll("1197")
        self.assertEqual(self.ctrl.state["target"], "1208.82")
        self.assertEqual([x[0] for x in self.b.writes[6:]], ["PUT", "POST"])
        self.assertEqual(self.ctrl.closing_symbols(), {"0USDT", "ETHUSDT"})
        self.assertEqual(Decimal(self.b.regular[0]["price"]), 102)

    def test_timeout_restart(self):
        self.timeout = True
        self.poll("1197")
        self.assertEqual(self.ctrl.state["phase"], "CLOSING")
        self.ctrl = LiveProfitLock(self.ex)
        self.poll("1197")
        self.assertEqual(self.ctrl.state["completed_cycles"], 2)
        self.assertEqual(len(self.b.writes), 7)

    def test_missing(self):
        self.b.regular.clear()
        self.poll("1197")
        self.assertEqual(len(self.b.writes), 6)
        self.assertIn("LIMIT_MISSING", self.ctrl.state["monitor_error"])

    def test_flat(self):
        self.b.regular.clear()
        self.b.positions_data.clear()
        self.poll("1190")
        self.assertFalse(self.ctrl.closing_symbols())

    def test_pause(self):
        self.ex.state["paused"] = True
        self.ex.enabled.clear()
        self.poll("1197")
        self.assertFalse(self.ex.enabled.is_set())

    def test_unchanged(self):
        self.b.positions_data[0]["markPrice"] = "100"
        self.poll("1197")
        self.assertEqual(len(self.b.writes), 6)
        self.assertEqual(self.ctrl.state["completed_cycles"], 2)

    def test_conflicting_order(self):
        self.b.regular.append({"clientOrderId": "manual", "symbol": "0USDT"})
        self.poll("1197")
        self.assertEqual(len(self.b.writes), 6)
        self.assertIn("CONFLICT_ON_CARRIED_SYMBOL", self.ctrl.state["monitor_error"])

    def test_watch_migration(self):
        st = self.ctrl.state
        st.update(phase="WATCH_EXITS", target="1185", completed_cycles=0,
                  position_snapshot=self.ctrl._build_snapshot(self.b.positions_data),
                  one_shot_v2=True, exit_plan=st.pop("carried"))
        self.poll("1190")
        self.assertEqual(self.ctrl.state["target"], "1196.85")
        self.assertEqual(self.ctrl.closing_symbols(), {"0USDT"})
        self.assertEqual(len(self.b.writes), 6)

    def test_three_cycles(self):
        self.poll("1197")
        self.b.positions_data[0]["markPrice"] = "103"
        self.poll("1209")
        self.assertEqual(self.ctrl.state["completed_cycles"], 3)
        self.assertEqual([x[0] for x in self.b.writes[6:]], ["PUT", "PUT"])

    def test_watch_with_changed_order_keeps_monitoring_but_never_overwrites(self):
        st = self.ctrl.state
        st.update(phase="WATCH_EXITS", target="1185", completed_cycles=0,
                  position_snapshot=self.ctrl._build_snapshot(self.b.positions_data),
                  one_shot_v2=True, exit_plan=st.pop("carried"))
        self.b.regular[0]["price"] = "94"
        self.poll("1190")
        self.assertEqual(self.ctrl.state["target"], "1196.85")
        self.poll("1197")
        self.assertEqual(len(self.b.writes), 6)
        self.assertIn("LIMIT_PRICE_CHANGED", self.ctrl.state["monitor_error"])

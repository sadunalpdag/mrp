"""Offline regression tests: no network or live orders."""
import copy
import unittest
from unittest.mock import Mock
from decimal import Decimal as D
from crash_manual_tp import ManualTPGuard
from crash_night import BinanceBroker, BrokerError
from crash_rest_budget import estimated_weight, priority_for

CID = 'cbm' + 'a'*26
INFO = dict(status='TRADING',contractType='PERPETUAL',filters=[
    dict(filterType='PRICE_FILTER',tickSize='0.00001',minPrice='0.00001',maxPrice='1000'),
    dict(filterType='LOT_SIZE',stepSize='1',minQty='1',maxQty='100000')])

class Tests(unittest.TestCase):
    def setUp(self):
        self.b=Mock()
        self.e=Mock()
        self.e.broker=self.b
        self.e.state={'manual_tp':{},'orders':{}}
        self.e.clock.return_value=1000
        self.e.profit_lock.closing_symbols.return_value=set()
        self.g=ManualTPGuard(self.e)
        self.p=dict(symbol='CUSDT',entryPrice='0.05175',positionAmt='1161',positionSide='BOTH')
        self.r=dict(phase='PROTECTED',client_id=CID,entry='0.0518',qty='500',tp='0.05232',
                    position_side='BOTH',fingerprint='0.0518:5E+2',version=1,attempts=1,retry_at=0)
        self.g.state['CUSDT']=self.r
        self.o=dict(symbol='CUSDT',clientOrderId=CID,side='SELL',type='LIMIT',timeInForce='GTX',
                    status='NEW',positionSide='BOTH',reduceOnly=True,closePosition=False,
                    executedQty='0',origQty='500',price='0.05232')
        self.b.closing_orders.side_effect=lambda *a:[copy.deepcopy(self.o)]
        self.b.positions.side_effect=lambda:[copy.deepcopy(self.p)]
        self.b.protected_info.return_value=INFO
        self.b.best_bid.return_value=D('0.0518')
        self.b.order.side_effect=lambda *a:copy.deepcopy(self.o)
        self.b.amend_repair_tp.side_effect=self.amend
    def amend(self,symbol,qty,target,client_id,position_side):
        self.assertIn('amend_pending',self.r)
        self.o.update(origQty=qty,price=target)
    def test_amend_same_order(self):
        self.g.inspect(self.p)
        self.b.amend_repair_tp.assert_called_once_with('CUSDT','1161','0.05227',CID,position_side='BOTH')
        self.assertEqual(self.r['qty'],'1161')
        self.assertNotIn('amend_pending',self.r)
        self.g.inspect(self.p)
        self.assertEqual(self.b.amend_repair_tp.call_count,1)
        self.b.repair_tp.assert_not_called()
    def test_foreign_or_missing_state_refused(self):
        self.o['clientOrderId']='operator'
        with self.assertRaisesRegex(ValueError,'PARTIAL_TP'):self.g.inspect(self.p)
        self.b.amend_repair_tp.assert_not_called()
        self.b.repair_tp.assert_not_called()
    def test_multiple_closing_orders_refused(self):
        self.b.closing_orders.side_effect=lambda *a:[copy.deepcopy(self.o),dict(self.o,clientOrderId='other',origQty='100')]
        with self.assertRaisesRegex(ValueError,'PARTIAL_TP'):self.g.inspect(self.p)
        self.b.amend_repair_tp.assert_not_called()
    def test_target_reached_refused(self):
        self.b.best_bid.return_value=D('0.05227')
        with self.assertRaisesRegex(ValueError,'PARTIAL_TP'):self.g.inspect(self.p)
        self.b.amend_repair_tp.assert_not_called()
    def test_ambiguous_never_resends(self):
        self.b.amend_repair_tp.side_effect=BrokerError('UNKNOWN',uncertain=True)
        self.g.inspect(self.p)
        self.assertIn('amend_pending',self.r)
        self.g.inspect(self.p)
        self.b.amend_repair_tp.assert_called_once()
        self.b.repair_tp.assert_not_called()
        self.o.update(origQty='1161',price='0.05227')
        self.g.inspect(self.p)
        self.assertNotIn('amend_pending',self.r)
    def test_changed_position_refused(self):
        self.b.positions.side_effect=lambda:[dict(self.p,positionAmt='1200')]
        with self.assertRaisesRegex(ValueError,'PARTIAL_TP'):self.g.inspect(self.p)
        self.b.amend_repair_tp.assert_not_called()
    def test_partially_executed_tp_refused(self):
        self.o.update(status='PARTIALLY_FILLED',executedQty='100')
        with self.assertRaisesRegex(ValueError,'PARTIAL_TP'):self.g.inspect(self.p)
        self.b.amend_repair_tp.assert_not_called()
    def test_definitive_rejection_no_repeat(self):
        self.b.amend_repair_tp.side_effect=BrokerError('-2022')
        self.g.inspect(self.p)
        with self.assertRaisesRegex(ValueError,'PARTIAL_TP'):self.g.inspect(self.p)
        self.b.amend_repair_tp.assert_called_once()
    def test_hedge_and_oneway_payload(self):
        b=BinanceBroker('fake','fake')
        b.request=Mock()
        b.amend_repair_tp('CUSDT','1161','0.05227',CID)
        a=b.request.call_args.args
        self.assertEqual(a[:2],('PUT','/fapi/v1/order'))
        self.assertEqual(a[2]['reduceOnly'],'true')
        self.assertEqual(priority_for(*a),'protect')
        self.assertEqual(estimated_weight(a[1],a[2],method=a[0]),0)
        b.amend_repair_tp('CUSDT','1161','0.05227',CID,'LONG')
        self.assertNotIn('reduceOnly',b.request.call_args.args[2])
        with self.assertRaises(ValueError):b.amend_repair_tp('CUSDT','1161','0.05227','manual')
if __name__=='__main__':unittest.main()

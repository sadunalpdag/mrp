"""Offline tests of 0.5% Bull limit entry, using fake exchange only."""
import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from decimal import Decimal as D
from crash_night import NightExecutor, BinanceBroker, bull_limit_plan, bull_limit_strategy, ENTRY_TTL_SECONDS
import bull_pattern_entry_policy as policy
from test_crash_services import FakeBroker, INFO

class PendingBroker(FakeBroker):
    def buy(self,symbol,p,client_id):
        self.buys.append((symbol,dict(p),client_id))
        self.orders[client_id]=dict(status='NEW',executedQty='0',time=1800000000000)
        return self.orders[client_id]
    def cancel_entry(self,symbol,client_id):
        self.orders[client_id]['status']='CANCELED'

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now=1800000000.
        self.b=PendingBroker()
        self.b.request=Mock(return_value={'symbol':'AUSDT','askPrice':'10.10'})
        self.e=NightExecutor(self.tmp.name,self.b,Mock(return_value={'ok':True}),Mock(),clock=lambda:self.now,enabled=True)
        self.addCleanup(self.e.guard.close)
    def candidate(self,strategy,pattern):
        return dict(strategy=strategy,pattern=pattern,tf='1h',symbol='AUSDT',signal_id='x1',created_at=self.now,initial_status='confirmed',initial_position=None,signal_price=10,opening=10,pullback_low=9)
    def test_scope_and_plan(self):
        for s,k in [(policy.STRATEGY,'bull-flag'),(policy.BULL_1H_STRATEGY,'bull-flag'),(policy.v2.VERSION,'bull-flag'),(policy.v2.VERSION,'bull-pennant'),(policy.BULL_BOUNCE_STRATEGY,'Bull Bounce'),(policy.MORNING_STAR_STRATEGY,'Morning Star'),(policy.MORNING_STAR_15M_STRATEGY,'Morning Star')]:
            with self.subTest(s=s,k=k):
                r=self.candidate(s,k)
                self.assertTrue(bull_limit_strategy(r))
                p,ref=bull_limit_plan(r,INFO,500,'0.001',D('10.10'))
                self.assertEqual((p['entry_kind'],D(p['price']),D(p['tp']),ref),('GTC',D('9.95'),D('10.05'),D('10')))
                self.assertLessEqual(D(p['quantity'])*D(p['price']),D('500'))
        for s,k in [(policy.BYBIT25,'ST'),(policy.v2.VERSION,'Hammer'),(None,'Crash')]:
            self.assertFalse(bull_limit_strategy(self.candidate(s,k)))
    def test_invalid_reference_support(self):
        r=self.candidate(policy.MORNING_STAR_STRATEGY,'Morning Star')
        for val in [None,0,float('nan'),-1]:
            with self.assertRaisesRegex(ValueError,'BULL_SIGNAL_PRICE_MISSING'):
                bull_limit_plan(dict(r,signal_price=val),INFO,500,'0.001',D('10'))
        r=self.candidate(policy.BULL_BOUNCE_STRATEGY,'Bull Bounce')
        with self.assertRaisesRegex(ValueError,'BULL_BOUNCE_LIMIT_BELOW_SUPPORT'):
            bull_limit_plan(dict(r,pullback_low=9.99),INFO,500,'0.001',D('10'))
    def enter(self):
        r=self.candidate(policy.MORNING_STAR_STRATEGY,'Morning Star')
        with patch.object(policy,'fraction',return_value=D('1')):
            self.e.enter(r,self.now)
        o=self.e.state['orders']['x1']
        self.assertEqual(o['entry_kind'],'GTC')
        self.assertEqual(self.b.buys[0][1]['entry_kind'],'GTC')
        self.assertEqual(D(o['price']),D('9.95'))
        self.assertEqual(o['phase'],'ENTRY_UNKNOWN')
        self.assertFalse(self.b.tps)
        return o
    def test_pending_fill_actual_tp(self):
        o=self.enter()
        self.b.orders[o['entry_id']].update(status='FILLED',executedQty='5',avgPrice='9.90')
        self.e.reconcile(o)
        self.assertEqual(o['phase'],'PROTECTED')
        self.assertEqual(D(o['tp']),D('9.999'))
        self.assertEqual(len(self.b.buys),1)
    def test_expiry(self):
        o=self.enter()
        self.now += ENTRY_TTL_SECONDS
        self.e.reconcile(o)
        self.assertEqual(o['phase'],'NO_FILL')
        self.assertFalse(self.b.tps)
    def test_binance_limit_payload(self):
        b=BinanceBroker('fake','fake')
        b.request=Mock()
        b.buy('AUSDT',dict(entry_kind='GTC',quantity='5',price='9.95'),'id')
        p=b.request.call_args.args[2]
        self.assertEqual((p['type'],p['timeInForce'],p['price']),('LIMIT','GTC','9.95'))

if __name__=='__main__':unittest.main()

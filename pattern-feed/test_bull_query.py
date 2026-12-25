import unittest
from unittest.mock import patch
from datetime import datetime,timezone
import performance as p

class BullQueryTest(unittest.TestCase):
    def test_period_and_current_rule_replay(self):
        now=int(datetime(2026,12,25,20,tzinfo=timezone.utc).timestamp()*1000)
        # 08:30 Istanbul, an approved BUY/BUY Bull Flag slot.
        t=int(datetime(2026,12,25,5,30,tzinfo=timezone.utc).timestamp()*1000)
        def rec(id,mode='SANAL',out='TP',ts=t,state=('BUY','BUY'),close=''):
            return [mode,id,'BTCUSDT','bull-flag','15m',str(ts),'NO','Hafta içi',*state,'Yukarı','','','','','',out,out,close,str(ts) if mode=='GERCEK' else '','','10','10.1']
        def meta(id,pos,status='near'):
            return ['Pattern',id,'BTCUSDT','bull-flag','15m','BUY',str(t),'10','10.1','NO','BUY','BUY','','',status,str(pos)]
        rows=[rec('a'),rec('b',out='NO_TP'),rec('c',out='PENDING'),rec('d'),rec('e',ts=t-2*86400000),
              rec('formation2:a','GERCEK','TP'),rec('formation2:c','GERCEK','TP',close='EXTERNAL'),rec('a')]
        metadata=[meta('a',.60),meta('b',.59),meta('c',.79,'forming'),meta('e',.8),meta('d',.8,'forming')]
        with patch.object(p,'read_sheet',side_effect=[rows,metadata]):
            result=p.bull_query(1,now)
        paper=result['modes']['SANAL']['totals'][0]
        self.assertEqual((paper['all']['total'],paper['matched']['total'],paper['excluded']), (4,2,2))
        self.assertEqual((paper['matched']['h8']['n'],paper['matched']['h8']['hit'],paper['matched']['h8']['pending']), (1,1,1))
        real=result['modes']['GERCEK']['totals'][0]['matched']
        self.assertEqual((real['total'],real['h8']['n'],real['h8']['external']),(2,1,1))
        with patch.object(p,'read_sheet',side_effect=[rows,RuntimeError()]):
            result=p.bull_query(7,now)
        self.assertFalse(result['metadataAvailable'])
        self.assertEqual(result['modes']['SANAL']['totals'][0]['unknown'],5)
    def test_bad_days(self):
        for d in (0,31,1.5,True):
            with self.assertRaises(ValueError):p.bull_query(d)
    def test_month_explicit_coverage(self):
        with patch.object(p,'read_sheet',side_effect=[[],[]]):
            d=p.bull_query(30,1766682000000)
        self.assertEqual(d['sourceWindowDays'],21)
        self.assertIsNone(d['modes']['SANAL']['totals'][0]['all']['h8']['rate'])

if __name__=='__main__':unittest.main()

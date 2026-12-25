import json, unittest
from datetime import datetime
from unittest.mock import patch
import elliott_stocks as e
class StockTests(unittest.TestCase):
    def test_closed_slots_and_gap(self):
        a=int(datetime(2026,12,23,9,30,tzinfo=e.NY).timestamp())
        obj={'meta':{'tradingPeriods':[[{'start':a,'end':a+3600}]]},'timestamp':[a,a+900,a+2700],
             'indicators':{'quote':[{'open':[10,10,10],'high':[11,11,11],'low':[9,9,9],'close':[10,10,10]}]}}
        r=e.slots(obj,900,a+3600+60)
        self.assertEqual(len(r),4)
        self.assertIsNone(r[2][2])
        self.assertIsNone(e.combine(r,3600,e.periods(obj),a+3660)[0][2])
        self.assertEqual(len(e.slots(obj,900,a+1000)),1)
    def test_aggregation_and_short_close(self):
        a=int(datetime(2026,12,24,9,30,tzinfo=e.NY).timestamp()); day=datetime.fromtimestamp(a,e.NY).date()
        rows=[(a,a+3600,(10,12,9,11),day),(a+3600,a+5400,(11,13,10,12),day)]
        r=e.combine(rows,14400,{day:(a,a+5400)},a+5500)
        self.assertEqual(r[0][2],(10,13,9,12))
        self.assertEqual(r[0][1]-r[0][0],5400)
    def test_missing_and_warmup_do_not_create_signal(self):
        d=datetime(2026,12,24).date()
        r=e.summarize([(1,2,(10,11,9,10),d),(2,3,None,d)],900)
        self.assertEqual(r['status'],'data_gap');self.assertEqual(r['direction'],'BEKLE');self.assertIsNone(r['target'])
    def test_loading_shape(self):
        with patch.object(e,'CACHE',{}):
            v=json.loads(e.data());self.assertTrue(v['paper']);self.assertEqual(len(v['rows']),5)
            self.assertTrue(all(r['status']=='loading' for r in v['rows']))
if __name__=='__main__':unittest.main()

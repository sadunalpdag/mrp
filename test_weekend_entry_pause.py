import unittest
from datetime import datetime
from zoneinfo import ZoneInfo
from weekend_entry_pause import entry_paused, request_paused

def ts(day, hour, minute=0, second=0):
    return datetime(2027, 1, day, hour, minute, second, tzinfo=ZoneInfo("Europe/Istanbul")).timestamp()

class WeekendEntryPauseTests(unittest.TestCase):
    def test_weekly_boundaries(self):
        for day, hour, minute, second, expected in [
            (1,16,59,59,False),(1,17,0,0,True),(2,12,0,0,True),
            (3,16,59,59,True),(3,17,0,0,False),(4,0,0,0,False),
            (8,17,0,0,True),(10,17,0,0,False)]:
            with self.subTest(day=day,hour=hour,minute=minute,second=second):
                self.assertEqual(entry_paused(ts(day,hour,minute,second)),expected)
    def test_new_orders_and_closes(self):
        t=ts(2,12)
        for path in ("/fapi/v1/order","/fapi/v1/algoOrder"):
            self.assertTrue(request_paused("POST",path,{"side":"BUY","positionSide":"LONG"},t))
            self.assertTrue(request_paused("POST",path,{"side":"BUY","positionSide":"BOTH"},t))
            self.assertTrue(request_paused("POST",path,{"side":"SELL","positionSide":"SHORT"},t))
            self.assertFalse(request_paused("POST",path,{"side":"SELL","positionSide":"LONG"},t))
            self.assertFalse(request_paused("POST",path,{"side":"BUY","positionSide":"SHORT"},t))
            self.assertFalse(request_paused("POST",path,{"side":"SELL","reduceOnly":"true"},t))
            self.assertFalse(request_paused("POST",path,{"closePosition":True},t))
            for method in ("GET","DELETE","PUT"):
                self.assertFalse(request_paused(method,path,{"side":"BUY"},t))
            self.assertFalse(request_paused("POST",path,{"side":"BUY"},ts(3,17)))
    def test_non_order_request(self):
        self.assertFalse(request_paused("POST","/fapi/v1/leverage",{},ts(2,12)))

if __name__ == "__main__":
    unittest.main()

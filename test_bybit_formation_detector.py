import unittest
from unittest.mock import patch
import bybit_formation_detector as d


def bars(values, step=d.STEP):
    return [[i*step,*v] for i,v in enumerate(values)]


class DetectorTests(unittest.TestCase):
    def test_flag_position_and_stable_pole(self):
        series=bars([(100,101,99,100,10)]*8+
            [(100,104,99.5,103,30),(103,107,102.5,106,35),(106,111,105.5,110,40),(110,114,109,113,45)]+
            [(113,113.5,111.5,112,20),(112,112.8,110.8,111.4,18),(111.4,112.1,110,111,17),(111,111.8,109.8,110.5,15)])
        item=d.detect_flag(series,110.5)
        self.assertIsNotNone(item)
        self.assertEqual(item["type"],"bull-flag")
        self.assertEqual(item["status"],"forming")
        near=d.detect_flag(series,113.1)
        self.assertIsNotNone(near)
        self.assertEqual(near["status"],"near")
        self.assertEqual(item["flag"]["poleEnd"],near["flag"]["poleEnd"])
        self.assertIsNone(d.detect_flag(series,115))

    def test_hammer(self):
        series=bars([(110,111,108,109,10),(109,110,107,108,10),
                     (108,109,106,107,10),(107,108,105,106,10),
                     (106,107,103,105,10),(105,105.6,100,105.5,10)])
        self.assertIn("Hammer",[x["name"] for x in d.detect_candles(series,d.STEP)])

    def test_morning_star(self):
        series=bars([(110,111,108,109,10),(109,110,107,108,10),
                     (108,109,106,107,10),(107,107.5,102,102.5,10),
                     (102.5,103,101,102.2,10),(102.3,106,102,105.5,10)])
        self.assertIn("Morning Star",[x["name"] for x in d.detect_candles(series,d.STEP)])

    def test_closed_contiguous_native_bars(self):
        data={"category":"linear","symbol":"AUSDT","list":[
            [str(t*d.STEP),"1","2",".5","1","1","1"] for t in (4,3,2,1,0)]}
        parsed=d.parse_bars(data,"AUSDT",4*d.STEP)
        self.assertEqual(len(parsed),4)
        self.assertEqual(len(d.aggregate_hour(parsed,4*d.STEP)),1)
        data["list"].pop(2)
        parsed=d.parse_bars(data,"AUSDT",4*d.STEP)
        self.assertEqual(len(parsed),1)
        self.assertEqual(d.aggregate_hour(parsed,4*d.STEP),[])

    def test_shared_board_no_duplicate_scan(self):
        with patch.dict(d.os.environ,{"FORMATION_DETECTOR_SOURCE":"BYBIT"},clear=True), \
             patch.object(d,"_snapshot",None), patch.object(d.time,"time",return_value=1800), \
             patch.object(d,"_compute",return_value={("patterns","15m"):[{"id":"test"}]}) as scan:
            self.assertEqual(d.board("patterns","15m")["total"],1)
            self.assertEqual(d.board("candlesticks","1h")["total"],0)
            scan.assert_called_once()
            self.assertFalse(d.live_enabled())
            self.assertFalse(d.enabled("4h"))


if __name__=="__main__":
    unittest.main()

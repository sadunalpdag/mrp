import json
import unittest
import ai_predict as a

def row(timestamp="2026-12-25 16:00",h=15,target="price",actual="UP",ps=(.7,.4,.6),evaluated="2026-12-25 17:00"):
    return [timestamp,h,target,"SELL","SELL",49463,1.1,.07,*ps,.5,actual,"DOGRU","YANLIS","DOGRU","gemini-3.5-flash-lite",evaluated]

class Predict(unittest.TestCase):
    def test_common_sample_and_tie(self):
        rs=a.parse_rows([a.HEADER,row(),row("2026-12-25 15:45",ps=(.8,None,.6)),row("2026-12-25 15:30",ps=(.5,.8,.6))])
        m=a.metric(rs,"price")
        self.assertEqual(m["n"],1);self.assertEqual(m["resolved"],3)
        self.assertEqual(m["correct"],dict(stat=1,gemini=0,hybrid=1))
    def test_actual_flip_vs_persistence(self):
        rs=a.parse_rows([a.HEADER,row(target="st",actual="BUY",ps=(.1,.9,.2)),row("2026-12-25 15:45",target="st",actual="SELL",ps=(.1,.9,.2))])
        m=a.metric(rs,"st")
        self.assertEqual(m["baseline"],1);self.assertEqual(m["flips"],1)
        self.assertEqual(m["flip_hits"],dict(stat=0,gemini=1,hybrid=0))
        self.assertEqual(m["flip_false"]["gemini"],1)
    def test_immature_actual_ignored(self):
        r=a.parse_rows([a.HEADER,row(evaluated="2026-12-25 16:01")])[0]
        self.assertIsNone(r["actual"])
    def test_gviz_dates_and_numbers(self):
        values=row(timestamp="Date(2026,11,25,16,0,0)",evaluated="Date(2026,11,25,17,0,0)")
        raw="/*O_o*/\ngoogle.visualization.Query.setResponse("+json.dumps({"status":"ok","table":{"cols":[{"label":h} for h in a.HEADER],"rows":[{"c":[{"v":v} for v in values]}]}})+");"
        r=a.parse_rows(a.decode_gviz(raw))[0]
        self.assertEqual(r["t"],a.stamp("2026-12-25 16:00"));self.assertEqual(r["actual"],"UP")
    def test_duplicate_conflict(self):
        with self.assertRaises(ValueError):
            a.parse_rows([a.HEADER,row(),row(ps=(.1,.2,.3))])
    def test_summary_horizons(self):
        data=a.parse_rows([a.HEADER,row(),row(h=60),row(target="st",actual="SELL")])
        summary=a.summarize(data)
        self.assertEqual(set(summary["latest"]),{"15","60"})
        self.assertEqual(summary["stats"]["1"]["15"]["price"]["n"],1)
        self.assertEqual(summary["stats"]["7"]["15"]["st"]["baseline"],1)
if __name__=="__main__":unittest.main()

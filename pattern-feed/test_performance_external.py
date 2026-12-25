import unittest
from unittest.mock import patch
import performance as p

class ExternalTests(unittest.TestCase):
    def test_external_excluded(self):
        rows=[[x] for x in ("TP","NO_TP","EXTERNAL","EXTERNAL","PENDING")]
        self.assertEqual(p.summary(rows,0),dict(n=2,hit=1,miss=1,external=2,pending=1,rate=50))
        self.assertIsNone(p.summary([["EXTERNAL"]],0)["rate"])

    def test_real_comparison_excludes_external(self):
        rows=[]
        for ident,out in (("a","TP"),("b","EXTERNAL")):
            rows.append(["GERCEK",ident,"ABCUSDT","bull-flag","15m",p.CUTOFF+1,"YES","Hafta içi",
                         "BUY","BUY","Yukarı","","","","","",out,out,"EXTERNAL" if ident=="b" else "TP_FILLED","","","100","101"])
        result=p.comparison(rows)
        self.assertEqual(result["current"]["real"][0][-4:],[1,1,1,1])
        self.assertEqual(result["current"]["realAll"][0][-4:],[1,1,1,1])
    def test_external_followup_projection(self):
        t=p.CUTOFF+100
        with patch.object(p,"read_sheet", return_value=[["secret","ABCUSDT","Hammer","1h",str(t),str(t+1000),"100","101","NO_TP","TP"]]):
            result=p.external_followups(t+86400000)
        self.assertEqual(result["h8"]["miss"],1)
        self.assertEqual(result["h24"]["hit"],1)
        self.assertEqual(result["rows"][0][0],"ABCUSDT")
        self.assertNotIn("secret",str(result))

if __name__=="__main__":unittest.main()

import os
import unittest
from unittest.mock import patch
from llm_auto_context import MarketContext,extract_traps,cb_fetch,news_fetch

NOW=1800000000
def row(symbol="AUSDT",status="failed",**kw):
    return {"symbol":symbol,"tf":"15m","exchange":"binance-futures",
            "computedAt":(NOW-60)*1000,"item":{"status":status,"type":"rectangle",**kw}}
def board(rows,kind="patterns"):
    return {"kind":kind,"timeframe":"15m","exchange":"binance-futures","total":len(rows),"items":rows}
class Resp:
    def __init__(self,p):self.p=p
    def raise_for_status(self):pass
    def json(self):return self.p
class Http:
    def __init__(self,*r):self.responses=list(r);self.calls=[]
    def get(self,url,**kw):self.calls.append((url,kw));return Resp(self.responses.pop(0))
    def post(self,url,**kw):self.calls.append((url,kw));return Resp(self.responses.pop(0))
class ContextTests(unittest.TestCase):
    def test_bull_trap_direction_and_freshness(self):
        stale=row("EUSDT",breakDirection="up");stale["computedAt"]=(NOW-3000)*1000
        b=board([row(breakDirection="up"),row("BUSDT",breakDirection="down"),
                 row("CUSDT"),row("DUSDT","near"),stale,
                 row("FUSDT",breakDirection="up",breakoutDirection="down")])
        self.assertEqual([(s["symbol"],s["signal"]) for s in extract_traps(b,"patterns",NOW)],
                         [("AUSDT","BULL_TRAP"),("CUSDT","FAILED_DIRECTION_UNKNOWN"),
                          ("FUSDT","FAILED_DIRECTION_CONFLICT")])
    def test_quota_reserve(self):
        h=Http({"today":{"creditsLeft":104},"thisMinute":{"callsLeft":30}})
        with patch.dict(os.environ,{"api2":"test"}):
            self.assertEqual(cb_fetch("patterns",NOW,h)["status"],"QUOTA_RESERVED_OR_UNKNOWN")
        self.assertEqual(len(h.calls),1)
        h=Http({"today":{"creditsLeft":200},"thisMinute":{"callsLeft":30}},board([row(breakDirection="up")]))
        with patch.dict(os.environ,{"api2":"test"}):
            self.assertEqual(cb_fetch("patterns",NOW,h)["signals"][0]["signal"],"BULL_TRAP")
        self.assertEqual(len(h.calls),2)
    def test_news_requires_grounding(self):
        cand={"content":{"parts":[{"text":"Haber"}]}}
        with patch.dict(os.environ,{"GEMINI_API_KEY":"test"}):
            h=Http({"candidates":[cand]})
            self.assertEqual(news_fetch(["AUSDT"],NOW,h)["status"],"NO_VERIFIED_GROUNDING")
            cand["groundingMetadata"]={"groundingChunks":[{"web":{"uri":"https://example.com/news","title":"Source"}}]}
            h=Http({"candidates":[cand]})
            result=news_fetch(["AUSDT"],NOW,h)
            self.assertEqual(result["status"],"OK")
            self.assertEqual(result["sources"][0]["title"],"Source")
            self.assertEqual(h.calls[0][1]["json"]["tools"],[{"google_search":{}}])
    def test_context_outside_is_observation_only_and_stale_discarded(self):
        c=MarketContext(lambda:(NOW,["AUSDT"]),lambda x:None)
        c.boards["patterns"]={"status":"OK","at":NOW,"signals":extract_traps(
            board([row(breakDirection="up"),row("BUSDT",breakDirection="up")]),"patterns",NOW)}
        c.news={"status":"OK","at":NOW,"sources":[{"url":"https://example.com"}]}
        result=c.snapshot(NOW,{"AUSDT"})
        self.assertEqual(len(result["coinbeacon"]["matching_signals"]),1)
        self.assertEqual(result["coinbeacon"]["outside_top25_observation_only"][0]["symbol"],"BUSDT")
        result=c.snapshot(NOW+5000,{"AUSDT"})
        self.assertEqual(result["coinbeacon"]["matching_signals"],[])
        self.assertEqual(result["news"]["status"],"STALE_OR_WAITING")
if __name__=="__main__": unittest.main()

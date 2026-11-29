import tempfile
import unittest
from llm_auto_paper import PaperAgent, candles_for, prices

class PaperTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now=1800000000.0
        self.syms=[f"C{i}USDT" for i in range(25)]
        self.price={s:100 for s in self.syms}
        self.calls=[];self.messages=[];self.actions=[]
        self.agent=self.make()
    def make(self):
        return PaperAgent(self.tmp.name,lambda:(self.now,tuple(self.syms)),
            self.snapshot,self.candles,lambda x:self.messages.append(x) or {"ok":True},
            lambda x:None,self.ask,lambda:self.now)
    def snapshot(self,now):
        return [{"symbol":s,"lastPrice":p,"closeTime":now*1000,"priceChangePercent":-13}
                for s,p in self.price.items()]
    def candles(self,s):
        end=int(self.now*1000)//900000*900000
        return [[end-i*900000,100,101,99,100,10,end-(i-1)*900000-1] for i in range(30,0,-1)]
    def ask(self,payload):
        self.calls.append(payload)
        return {"actions":self.actions,"assessment":"test"}
    def action(self,s,a,**kw):
        return dict(symbol=s,action=a,stop_pct=2,target_pct=3,**kw)
    def test_universe_one_batch_and_invalid_actions(self):
        self.actions=[self.action(s,"LONG") for s in self.syms]+[self.action("OTHERUSDT","SHORT")]
        self.agent.step();self.agent.step()
        self.assertEqual(len(self.calls),1)
        self.assertEqual(len(self.calls[0]["markets"]),25)
        self.assertEqual(len(self.agent.state["open"]),5)
        self.assertNotIn("OTHERUSDT",self.agent.state["open"])
    def test_long_short_and_close_when_unranked_restart(self):
        a,b=self.syms[:2]
        self.actions=[self.action(a,"LONG"),self.action(b,"SHORT")]
        self.agent.step()
        self.now+=900
        self.syms.remove(a)
        self.price[a]=101;self.price[b]=99
        self.actions=[self.action(a,"CLOSE"),self.action(b,"CLOSE")]
        self.agent=self.make()
        self.agent.step()
        self.assertEqual(len(self.agent.state["open"]),0)
        self.assertEqual(self.agent.state["wins"],2)
        self.assertGreater(self.agent.state["realized"],1.5)
    def test_stop_and_hourly_report_no_duplicate_after_restart(self):
        a=self.syms[0]
        self.actions=[self.action(a,"LONG")]
        self.agent.step()
        self.now+=3600
        self.price[a]=96
        self.actions=[]
        self.agent.step()
        self.assertEqual(self.agent.state["closed"][0]["exit_reason"],"STOP")
        self.assertEqual(len(self.messages),1)
        self.agent=self.make();self.agent.step()
        self.assertEqual(len(self.messages),1)
        self.assertEqual(len(self.agent.state["open"]),0)
    def test_only_fresh_contiguous_real_candles(self):
        bars=self.candles("")
        self.assertEqual(len(candles_for(bars,self.now)),30)
        self.assertEqual(candles_for(bars[:-10],self.now),[])
        self.assertEqual(candles_for(bars[-20:],self.now),[])
        self.assertEqual(prices([{"symbol":"A","lastPrice":1,"closeTime":(self.now-121)*1000}],self.now),{})
    def test_model_error_no_order_no_repeat(self):
        def fail(p):
            raise RuntimeError("fail")
        self.agent.llm=fail;self.agent.step()
        self.assertEqual(len(self.agent.state["open"]),0)
        self.assertIn("hata",self.agent.state["last_status"])
        self.agent=self.make();self.agent.step()
        self.assertEqual(len(self.calls),0)
if __name__=="__main__":
    unittest.main()

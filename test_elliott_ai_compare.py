import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import elliott_ai_compare as e

def bar(i,p): return [i*900,p,p,p,p]
def candidate():
    return e.candidate([(0,-1,100,0),(1,1,120,1),(2,-1,108,2)],[bar(0,100),bar(1,120),bar(2,108),bar(3,110)])
def item(c=None):
    return dict(pair="BTCUSDT",tf="15m",entry=110.,candidates=[c] if c else [],
                v2=dict(id="v2",wave="3",side=1,target=140,stop=108,points=[]),v2_available=True,
                context={"frame_trend":{"ST":"BUY","STMA":"SELL"},"st15":{"st":"BUY","stma":"SELL"}})
def market(t):
    result={}
    for pair in e.PAIRS:
        result[pair]={}
        for tf,step in e.FRAMES.items():
            end=t//step*step
            b=[[end-i*step,110,111,109,110,1] for i in reversed(range(160))]
            result[pair][tf]=dict(end=end,price=110,market_bars=b,comparison_v2={"asof":end,"active":None})
    return result

class Compare(unittest.TestCase):
    def test_valid_candidate_and_invalid(self):
        c=candidate()
        self.assertEqual(c["wave"],"3")
        self.assertAlmostEqual(c["target"],140.36)
        self.assertEqual(c["stop"],108)
        self.assertIsNone(e.candidate([(0,-1,100,0),(1,1,120,1),(2,-1,90,2)],[bar(0,100),bar(1,120),bar(2,90),bar(3,95)]))
    def test_hybrid_consensus_and_unavailable(self):
        c=candidate();i=item(c)
        a=e.make_rows(0,{"BTCUSDT:15m":i},{"BTCUSDT:15m":{"primary":c["id"],"alternative":None}})
        self.assertEqual([r["status"] for r in a],["signal"]*3)
        c["side"]=-1
        a=e.make_rows(0,{"BTCUSDT:15m":i},{"BTCUSDT:15m":{"primary":c["id"],"alternative":None}})
        self.assertEqual(a[2]["status"],"wait")
        a=e.make_rows(0,{"BTCUSDT:15m":i},None)
        self.assertEqual([r["status"] for r in a],["signal","unavailable","unavailable"])
    def test_new_hybrid_uses_gemini_levels_not_v2(self):
        c=candidate();i=item(c)
        i["context"]["candles"]=[bar(0,100),bar(1,105),bar(2,108),bar(3,110)]
        choices={"BTCUSDT:15m":{"primary":c["id"],"alternative":None}}
        i["v2"]["side"]=-1
        rows=e.make_rows(2700,{"BTCUSDT:15m":i},choices,revision=True)
        self.assertEqual([r["model"] for r in rows],list(e.NEW_MODELS))
        self.assertEqual(rows[2]["target"],c["target"])
        self.assertEqual(rows[2]["stop"],c["stop"])
        i["context"]["frame_trend"]["ST"]="SELL"
        rows=e.make_rows(2700,{"BTCUSDT:15m":i},choices,revision=True)
        self.assertEqual(rows[2]["status"],"wait")
    def test_compact_payload_preserves_ids_and_reduces_input(self):
        c=candidate();i=item(c)
        i["context"].update(candles=[[x*900,110,111,109,110,150] for x in range(48)],
            indicators={"rsi":{"value":53.02,"history":list(range(500))}})
        compact=e.compact_payload({"BTCUSDT:15m":i})
        q=compact["BTCUSDT:15m"]
        self.assertEqual(q["candidates"][0]["id"],c["id"])
        self.assertEqual(len(q["bars"]),16)
        self.assertEqual(q["bars"][0][-1],0)
        self.assertNotIn("history",q["indicators"]["rsi"])
        raw=e.dump({"BTCUSDT:15m":dict(candidates=i["candidates"],**i["context"])})
        self.assertLess(len(e.dump(compact)),len(raw)/2)
    def test_horizons_after_invalid(self):
        r=e.new_row(0,item(),"V2",item()["v2"],"signal")
        bars=[[i*900,110,110.5,107 if i==1 else 109,110] for i in range(1,33)]
        bars[3][2]=112
        e.advance(r,bars)
        self.assertEqual(r["fib_result"],"invalid")
        self.assertEqual(r["outcomes"]["8"],1)
        self.assertIsNone(r["outcomes"]["24"])
        self.assertLess(r["mae"],0)
        self.assertEqual(r["dir8"],0)
    def test_gap_is_not_failure(self):
        r=e.new_row(0,item(),"V2",item()["v2"],"signal")
        e.advance(r,[[1800,110,120,100,111]])
        self.assertTrue(r["gap"]);self.assertIsNone(r["outcomes"]["8"])
    def test_simultaneous_target_invalidation(self):
        r=e.new_row(0,item(),"V2",item()["v2"],"signal")
        e.advance(r,[[900,110,150,100,112]])
        self.assertEqual(r["fib_result"],"both")
    def test_request_once_and_report_dimensions(self):
        with tempfile.TemporaryDirectory() as root:
            st=e.Study(root);calls=[]
            c=candidate()
            def call(items):
                calls.append(1)
                return ({k:{"primary":c["id"],"alternative":None} for k in items},{"totalTokenCount":123},"mock")
            with patch.object(e,"candidates",return_value=[c]):
                st.process(market(e.START),e.START,e.START+90,call)
                st2=e.Study(root);st2.process(market(e.START),e.START,e.START+90,call)
            self.assertEqual(len(calls),1)
            self.assertEqual(len(st2.state["rows"]),6)
            self.assertTrue(all(r['model'] in e.NEW_MODELS for r in st2.state['rows']))
            self.assertEqual(st2.state['revision_start'],e.START)
            self.assertEqual(len(list(Path(root,"pending").glob("*.json"))),1)
            table=e.report(st2.state,e.START+90)
            self.assertEqual(len(table),49);self.assertTrue(all(len(r)==36 for r in table))
            self.assertEqual(table[1][32],123)
    def test_existing_legacy_rows_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            st=e.Study(root)
            c=candidate();i=item(c)
            legacy=e.make_rows(e.START,{"BTCUSDT:15m":i},{"BTCUSDT:15m":{"primary":c["id"],"alternative":None}})
            st.state.update(start=e.START,last=e.START,rows=list(legacy))
            st.save()
            with patch.object(e,"candidates",return_value=[]):
                st.process(market(e.START+900),e.START+900,e.START+990)
            self.assertEqual([r["id"] for r in st.state["rows"][:3]],[r["id"] for r in legacy])
            self.assertEqual(st.state["revision_start"],e.START+900)
            self.assertTrue(all(r["model"] in e.NEW_MODELS for r in st.state["rows"][3:]))
            self.assertEqual(len(e.report(st.state,e.START+990)),49)
    def test_parquet_archive(self):
        import pyarrow.parquet as pq
        import io
        class S3:
            def __init__(self):self.objects={}
            def put_object(self,Bucket,Key,Body,ContentType,Metadata,IfNoneMatch):self.objects[Key]=(Body,Metadata)
            def head_object(self,Bucket,Key):
                b,m=self.objects[Key];return {"ContentLength":len(b),"Metadata":m}
        with tempfile.TemporaryDirectory() as root:
            st=e.Study(root)
            with patch.object(e,"candidates",return_value=[]):
                st.process(market(e.START),e.START,e.START+90)
            cli=S3();e.archive_pending(st,cli,"b")
            self.assertEqual(len(cli.objects),1)
            raw,_=next(iter(cli.objects.values()))
            self.assertEqual(pq.read_table(io.BytesIO(raw)).num_rows,7)
            self.assertFalse(list(Path(root,"pending").glob("*.json")))

if __name__=="__main__":unittest.main()

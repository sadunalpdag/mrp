import tempfile, time, unittest
from unittest.mock import patch
import st_paper_v2 as st

class STPaper(unittest.TestCase):
    def test_only_st_real_flips_and_context(self):
        end=int(time.time()*1000)//st.STEP*st.STEP
        coins=[dict(rank=i,symbol=("BTCUSDT" if i==1 else "ETHUSDT" if i==2 else f"C{i}USDT"),side="SELL",ma="BUY",price=100) for i in range(1,26)]
        coins[18]["side"]="BUY"
        data=dict(tf="15m",end=end,source="Bybit",coins=coins,rows=[
            dict(symbol="C19USDT",time=end,**{"from":"SELL","to":"BUY"}),
            dict(symbol="C20USDT",time=end,**{"from":"BUY","to":"SELL"}),
            dict(symbol="C21USDT",time=end,**{"from":"BUY","to":"SELL"}),
            dict(symbol="C17USDT",time=end-st.STEP,**{"from":"BUY","to":"SELL"}),
            dict(symbol="C16USDT",time=end,**{"from":"SELL","to":"BUY"})],
            ma_rows=[dict(symbol="C15USDT",time=end,from_side="SELL",to="BUY",price=100)])
        with tempfile.TemporaryDirectory() as root:
            st.captures(root,data,end);st.captures(root,data,end)
            rows=st.rows(root)
            self.assertEqual({x[1] for x in rows[1:]},{"C19USDT","C20USDT"})
            self.assertEqual(len(rows),3)
            self.assertTrue(all(x[7:11]==["SELL","BUY","SELL","BUY"] for x in rows[1:]))
            bars={sym:[[t,102,98,100] for t in range(end,end+96*st.STEP,st.STEP)] for sym in ("C19USDT","C20USDT")}
            with st.db(root) as con: st.settle(con,bars,end+96*st.STEP)
            self.assertTrue(all(r[-2:]==["TP","TP"] for r in st.rows(root)[1:]))
    def test_all_frames_and_missing_data(self):
        with tempfile.TemporaryDirectory() as root:
            end=int(time.time()*1000)//st.FRAMES["4h"]*st.FRAMES["4h"]
            coins=[dict(rank=i,symbol=("BTCUSDT" if i==1 else "ETHUSDT" if i==2 else f"C{i}USDT"),side="BUY",price=10) for i in range(1,26)]
            for tf in st.FRAMES:
                st.captures(root,dict(tf=tf,end=end,source="Bybit",coins=coins,rows=[dict(symbol="BTCUSDT",time=end,**{"from":"SELL","to":"BUY"})]),end)
            self.assertEqual({r[2] for r in st.rows(root)[1:]},set(st.FRAMES))
            with st.db(root) as con: st.settle(con,{},end+48*3600000)
            self.assertTrue(all(r[-2:]==["NO_DATA","NO_DATA"] for r in st.rows(root)[1:]))

if __name__=="__main__": unittest.main()

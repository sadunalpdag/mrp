import unittest, math
from unittest.mock import patch
import elliott_v2 as ew

def b(i,p): return (i,p,p,p,p)
def fixture(prices): return [b(i,p) for i,p in enumerate(prices)]
def pivots(prices):
    return [(i, -1 if i%2==0 else 1,p,i) for i,p in enumerate(prices)]

class V2Tests(unittest.TestCase):
    def test_classical_structure(self):
        values=[100,120,108,145,134,154,140,148,131]
        for n,stage in enumerate(['2','3','4','5','A','B','C','ABC tamam'],2):
            f=ew.candidate(pivots(values[:n]),fixture(values[:n]))
            self.assertIsNotNone(f,(n,stage))
            self.assertEqual(f['wave'],stage)
        down=[300-p for p in values]
        ps=[(j,-s,300-v,q) for j,s,v,q in pivots(values)]
        self.assertEqual(ew.candidate(ps[:8],fixture(down))['side'],1)
    def test_hard_rules(self):
        for prices in ([100,120,99],[100,120,108,140,119],[100,120,115,125,122,141]):
            self.assertIsNone(ew.candidate(pivots(prices),fixture(prices)))
    def test_experimental_fib_bands(self):
        # Structurally possible, but outside the chosen classical study.
        for prices in ([100,120,100.5],[100,120,108,145,125]):
            self.assertIsNone(ew.candidate(pivots(prices),fixture(prices)))
    def test_hidden_breach(self):
        # A low between the wave 1 and 2 pivots secretly breaks origin.
        rows=fixture([100,120,99,108])
        self.assertIsNone(ew.candidate([(0,-1,100,0),(1,1,120,1),(3,-1,108,3)],rows))
    def test_no_reissue_and_freeze(self):
        prices=[100,120,108,110,112,115,116,117,118,119,120,121,122,123,124,125,126,130,141]
        bars=fixture(prices)
        events={0:(0,-1,100,0),1:(1,1,120,1),3:(2,-1,108,3)}
        # Pad for RSI readiness, use controlled confirmation events.
        padding=fixture([100]*20)
        bars=padding+[(i+20,p,p,p,p) for i,p in enumerate(prices)]
        events={i+20:(j+20,s,v,q+20) for i,(j,s,v,q) in events.items()}
        with patch.object(ew,'pivot_events',return_value={k:v for k,v in events.items()}):
            early=ew.replay(bars[:28],1,0,1000)
            late=ew.replay(bars,1,0,1000)
        self.assertEqual(len(early['history']),1)
        self.assertEqual(len(late['history']),1)
        a,z=early['history'][0],late['history'][0]
        for key in ('id','start','target','stop','band','points','confirmation'):
            self.assertEqual(a[key],z[key],key)
        self.assertEqual(a['result'],'open')
        self.assertEqual(z['result'],'expired')
    def test_stale_target_rejected(self):
        prices=[100]*20+[100,120,108,141,125]
        events={20:(20,-1,100,20),21:(21,1,120,21),24:(22,-1,108,24)}
        with patch.object(ew,'pivot_events',return_value=events):
            report=ew.replay(fixture(prices),1,0,1000)
        self.assertEqual(report['reason'],'already_touched')
        self.assertEqual(report['history'],[])
    def test_both_and_mirror(self):
        f={'side':1,'target':110,'stop':90}
        self.assertEqual(ew.crosses(f,(1,111,89,100,100)),'both')
        self.assertEqual(ew.crosses(dict(side=-1,target=90,stop=110),(1,111,89,100,100)),'both')
    def test_causal_pivots(self):
        bars=fixture([100+9*math.sin(i*.21)+i*.04 for i in range(400)])
        full=ew.pivot_events(bars,ew.atr_series(bars))
        for n in (80,130,220,350):
            cut=bars[:n]
            self.assertEqual(ew.pivot_events(cut,ew.atr_series(cut)),{i:p for i,p in full.items() if i<n})
    def test_deterministic_replay(self):
        bars=fixture([100+9*math.sin(i*.21)+i*.04 for i in range(400)])
        full=ew.replay(bars,1,0,1000)
        first=ew.replay(bars[:250],1,0,1000)
        earlier={h['id']:h for h in full['history'] if h['start']<250}
        for h in first['history']:
            if h['id'] in earlier:
                for key in ('start','target','stop','points','confirmation'):
                    self.assertEqual(h[key],earlier[h['id']][key])
        self.assertEqual(len({h['id'] for h in full['history']}),len(full['history']))
    def test_fetch_incremental(self):
        pair='TEST';step=900;start=ew.first_open(step);end=start+1002*step
        calls=[]
        def fetch(pair,step,first,last,n):
            calls.append(n)
            return [[(first+i*step)*1000,'100','101','99','100'] for i in range(n)]
        rows=ew.update_rows(pair,step,end,fetch)
        self.assertEqual(len(rows),1002);self.assertEqual(calls,[1000,2])
        ew.update_rows(pair,step,end+step,fetch)
        self.assertEqual(calls,[1000,2,1])
        ew.STATE.clear()

if __name__=='__main__': unittest.main()

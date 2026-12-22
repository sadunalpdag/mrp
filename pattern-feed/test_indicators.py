import unittest, math, time
import indicators as m

def bar(i,c,o=None,h=None,l=None,v=100):
    o=c if o is None else o
    return (i,max(c,o)+1 if h is None else h,min(c,o)-1 if l is None else l,c,o,v)

def sample():
    return [bar(i,100+i*.12+5*math.sin(i*.53),100+(i-1)*.12+5*math.sin((i-1)*.53),v=100+30*math.cos(i))
            for i in range(160)]

def rows(bars):
    return [[(t-1)*1000,o,h,l,c,v] for t,h,l,c,o,v in bars]

class IndicatorsTest(unittest.TestCase):
    def test_rsi(self):
        self.assertEqual(m.wilder_rsi([bar(i,i+100) for i in range(64)])[-1],100)
        self.assertEqual(m.wilder_rsi([bar(i,200-i) for i in range(64)])[-1],0)
        self.assertEqual(m.wilder_rsi([bar(i,100) for i in range(64)])[-1],50)
    def test_fibonacci(self):
        b=[bar(i,100) for i in range(62)]+[bar(62,168),bar(63,166,160,h=169,l=160)]
        f=m.fib_info(b,[(10,-1,100),(50,1,200)],10)
        self.assertAlmostEqual(f['levels'][0],161.8)
        self.assertEqual(f['side'],1)
        self.assertAlmostEqual(f['extensions'][1],261.8)
    def test_structure_break(self):
        b=[bar(i,100) for i in range(63)]+[bar(63,108,100,h=109,l=99)]
        f=m.structure_info(b,[(12,1,105),(21,-1,95)])
        self.assertEqual(f['side'],1)
        self.assertEqual(f['note'],'break')
    def test_profile(self):
        f=m.volume_info([bar(i,100) for i in range(64)])
        self.assertAlmostEqual(sum(f['bins']),1.,places=4)
        self.assertTrue(f['val']<=f['poc']<=f['vah'])
        lo,hi=f['value_bins']
        self.assertGreaterEqual(sum(f['bins'][lo:hi+1]),.699)
    def test_outcomes(self):
        f=dict(side=1,target=110,stop=90)
        for h,l,res in [(111,91,'hit'),(109,89,'fail'),(111,89,'both'),(109,91,'expired')]:
            self.assertEqual(m.score_signal(f,[bar(i,100,h=h,l=l) for i in range(12)])[0],res)
        self.assertEqual(m.score_signal(f,[bar(0,100)])[0],'open')
        f=dict(side=-1,target=90,stop=110)
        self.assertEqual(m.score_signal(f,[bar(0,100,h=105,l=89)])[0],'hit')
    def test_walk_forward(self):
        b=sample()
        # First complete historical signal is independent of future candles.
        early=m.indicators(b[0:64]); later=m.indicators((b[:64]+[bar(64,200)])[:64])
        self.assertEqual(early,later)
        r=m.report(rows(b),1)
        for name in m.METHODS:
            sig=r[name]['signal']
            if sig:
                self.assertEqual(sig['start'],b[-1][0])
                self.assertEqual(sig['result'],'open')
            if r[name]['side']:
                self.assertIsNotNone(sig)
            for h in r[name]['history']:
                expected=m.indicators(b[h['start']-63:h['start']+1])[name]['side']
                self.assertEqual(expected,h['side'])
    def test_speed(self):
        start=time.perf_counter()
        for _ in range(3):
            m.report(rows(sample()),1)
        print('3 complete reports seconds:',round(time.perf_counter()-start,3))

if __name__=='__main__':
    unittest.main()

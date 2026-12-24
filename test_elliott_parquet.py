import copy
import hashlib
import io
import unittest
import elliott_parquet as e

class Rejected(Exception):
    def __init__(self,code): self.response={'Error':{'Code':code}}

class R2:
    def __init__(self): self.data={}; self.writes=0
    def get_object(self,Bucket,Key):
        if Key not in self.data: raise Rejected('NoSuchKey')
        body,meta,etag=self.data[Key]
        return dict(Body=io.BytesIO(body),ContentLength=len(body),Metadata=meta,ETag=etag)
    def put_object(self,Bucket,Key,Body,ContentType,Metadata,**lease):
        if Key in self.data:
            if lease.get('IfMatch')!=self.data[Key][2]: raise Rejected('PreconditionFailed')
        elif lease.get('IfNoneMatch')!='*': raise Rejected('PreconditionFailed')
        self.data[Key]=(Body,Metadata,'"'+hashlib.sha256(Body).hexdigest()+'"')
        self.writes+=1
    def head_object(self,Bucket,Key):
        body,meta,etag=self.data[Key]
        return dict(ContentLength=len(body),Metadata=meta,ETag=etag)

def sample(boundary):
    data={}
    for p in e.PAIRS:
        data[p]={}
        for tf,step in e.FRAMES.items():
            t=boundary//step*step
            f=dict(id='id',wave='3',points=[{'t':t-3*step,'price':101.,'label':'0','confirmed':t-2*step}],
                trend=1,side=1,target=110.,band=[110.,115.],stop=99.,structure=90.,ratios={'w2':.5},score=.8)
            a=dict(f,start=t,price=103.,result='open',resolved=None,
                confirmation=dict(momentum=True,candle=False,structure=True,divergence=False,
                                  confirmed=True,rsi=55.,macd_hist=.5))
            stats=dict(hit=0,fail=0,expired=0,both=0,open=1)
            data[p][tf]=dict(end=t,price=103.,history=[{'legacy':True}],indicators={'rsi':55.},
                v2=dict(version=e.VERSION,study_start=1798154100,study_end=1799882100,horizon=12,
                        asof=t,primary=f,alternative=None,active=a,reason='locked',
                        candles=[[t,102.,104.,101.,103.]],stats=stats,confirmed_stats=stats,
                        history=[a],pivot_count=4))
    return data

class ArchiveTest(unittest.TestCase):
    b=1798154100
    def test_append_and_idempotence(self):
        c=R2()
        key,n,size,status=e.archive(c,'bucket',sample(self.b),self.b,self.b+80)
        self.assertEqual((n,status),(8,'saved'))
        self.assertTrue(c.data[key][0].startswith(b'PAR1'))
        self.assertEqual(e.archive(c,'bucket',sample(self.b),self.b,self.b+90)[3],'already_saved')
        self.assertEqual(c.writes,1)
        b=self.b+900
        self.assertEqual(e.archive(c,'bucket',sample(b),b,b+80)[1],16)
        self.assertEqual(c.writes,2)
        rows=e.decode(c.data[key][0]).to_pylist()
        self.assertEqual(rows[0]['active']['target'],110.)
        self.assertEqual(rows[0]['active']['confirmation']['confirmed'],True)
        self.assertEqual(rows[0]['history'][0]['result'],'open')
        self.assertEqual(rows[0]['primary']['ratios']['w2'],.5)
        self.assertIn('legacy',rows[0]['legacy_json'])
    def test_reject_stale(self):
        d=sample(self.b);d['BTCUSDT']['15m']['v2']['asof']-=900
        c=R2()
        with self.assertRaises(ValueError):e.archive(c,'bucket',d,self.b,self.b+80)
        self.assertEqual(c.writes,0)
    def test_existing_bad_checksum(self):
        c=R2(); key,*_=e.archive(c,'bucket',sample(self.b),self.b,self.b+80)
        raw,meta,etag=c.data[key];c.data[key]=(raw,{'sha256':'bad'},etag)
        with self.assertRaises(ValueError):e.archive(c,'bucket',sample(self.b+900),self.b+900,self.b+980)
        self.assertEqual(c.writes,1)
    def test_daily_keys(self):
        self.assertTrue(e.object_key(self.b).endswith('2026-12-24.parquet'))
        self.assertTrue(e.object_key(self.b+86400).endswith('2026-12-25.parquet'))

if __name__=='__main__':unittest.main()

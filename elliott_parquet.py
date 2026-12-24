"""Private Elliott R2 archive. Typed V2 observations, no order or trading state.

One daily UTC partition, appended with an optimistic ETag lease. Each complete
15-minute capture is identified by (boundary, pair, timeframe). Retain legacy
research fields in a separate compatibility column, not a second JSON object.
"""
import hashlib
import io
import json
from datetime import datetime, timezone

FRAMES = {'15m':900,'1h':3600,'4h':14400,'1d':86400}
PAIRS = ('BTCUSDT','ETHUSDT')
PREFIX = 'elliott/v2/parquet/daily/'
MAX_BYTES = 32 * 1024 * 1024
VERSION = 'elliott-v2-classic-1'

def schema():
    import pyarrow as pa
    I,S,F,B=pa.int64(),pa.string(),pa.float64(),pa.bool_()
    def arr(t): return pa.list_(pa.field('element',t))
    point=pa.struct([('t',I),('price',F),('label',S),('confirmed',I)])
    ratios=pa.struct([(k,F) for k in ('w2','w3','w4','w5','A','B','C')])
    counts=pa.struct([(k,I) for k in ('hit','fail','expired','both','open')])
    confirmation=pa.struct([(k,B) for k in ('momentum','candle','structure','divergence','confirmed')]+
                           [('rsi',F),('macd_hist',F)])
    scenario=[('id',S),('wave',S),('points',arr(point)),('trend',I),('side',I),
              ('target',F),('band',arr(F)),('stop',F),('structure',F),('ratios',ratios),('score',F)]
    forecast=pa.struct(scenario+[('start',I),('price',F),('result',S),('resolved',I),
                                 ('confirmation',confirmation)])
    candle=pa.struct([('t',I),('open',F),('high',F),('low',F),('close',F)])
    return pa.schema([('boundary_utc',I),('captured_utc',I),('pair',S),('timeframe',S),
                      ('series_end',I),('price',F),('version',S),('asof',I),
                      ('study_start',I),('study_end',I),('horizon_bars',I),('reason',S),
                      ('pivot_count',I),('primary',pa.struct(scenario)),('alternative',pa.struct(scenario)),
                      ('active',forecast),('history',arr(forecast)),('stats',counts),
                      ('confirmed_stats',counts),('candles',arr(candle)),('legacy_json',S)],
                     metadata={b'format':b'elliott-parquet-v1',b'source':b'Binance Spot',
                               b'timestamps':b'UTC epoch seconds'})

def to_rows(data, boundary, captured):
    result=[]
    for pair in PAIRS:
        for tf,step in FRAMES.items():
            d=data[pair][tf]
            v=d['v2']
            end=boundary//step*step
            expected=min(end,v['study_end']//step*step+v['horizon']*step)
            if d['end']!=end or v['version']!=VERSION or v['asof']!=expected:
                raise ValueError('stale or incomplete Elliott V2 series')
            result.append(dict(boundary_utc=boundary,captured_utc=captured,pair=pair,timeframe=tf,
                series_end=d['end'],price=d['price'],version=v['version'],asof=v['asof'],
                study_start=v['study_start'],study_end=v['study_end'],horizon_bars=v['horizon'],
                reason=v['reason'],pivot_count=v['pivot_count'],primary=v['primary'],
                alternative=v['alternative'],active=v['active'],history=v['history'],
                stats=v['stats'],confirmed_stats=v['confirmed_stats'],
                candles=[dict(zip(('t','open','high','low','close'),c)) for c in v['candles']],
                legacy_json=json.dumps({k:x for k,x in d.items() if k!='v2'},separators=(',',':'),
                                       allow_nan=False)))
    return result

def object_key(boundary):
    when=datetime.fromtimestamp(boundary,timezone.utc)
    return PREFIX+when.strftime('%Y/%m/%Y-%m-%d')+'.parquet'

def decode(body):
    import pyarrow.parquet as pq
    table=pq.read_table(io.BytesIO(body))
    if not table.schema.equals(schema(),check_metadata=True):
        raise ValueError('archive schema mismatch')
    return table

def pack(table):
    import pyarrow.parquet as pq
    buf=io.BytesIO()
    pq.write_table(table,buf,compression='zstd',compression_level=3)
    raw=buf.getvalue()
    if len(raw)>MAX_BYTES: raise ValueError('daily Elliott partition too large')
    # Confirm a lossless local round-trip before uploading.
    if not decode(raw).equals(table,check_metadata=True):
        raise ValueError('Elliott Parquet roundtrip mismatch')
    return raw

def archive(client,bucket,data,boundary,captured):
    """Read / merge / conditional write. Old JSON files are left untouched."""
    import pyarrow as pa
    new=pa.Table.from_pylist(to_rows(data,boundary,captured),schema=schema())
    key=object_key(boundary)
    etag=None; previous=None
    try:
        response=client.get_object(Bucket=bucket,Key=key)
    except Exception as e:
        err=getattr(e,'response',{})
        if err.get('Error',{}).get('Code') not in ('NoSuchKey','404','NotFound'):
            raise
    else:
        stream=response['Body']
        try:
            body=stream.read(MAX_BYTES+1)
        finally:
            stream.close()
        if len(body)!=response['ContentLength'] or len(body)>MAX_BYTES:
            raise ValueError('Elliott daily archive invalid size')
        sha=response.get('Metadata',{}).get('sha256')
        if not sha or hashlib.sha256(body).hexdigest()!=sha:
            raise ValueError('Elliott daily archive checksum mismatch')
        previous=decode(body)
        etag=response.get('ETag')
        if not etag: raise ValueError('missing archive ETag')
    if previous is not None:
        key_columns=('boundary_utc','pair','timeframe')
        prior_keys=list(zip(*(previous[col].to_pylist() for col in key_columns)))
        new_keys=set(zip(*(new[col].to_pylist() for col in key_columns)))
        if len(prior_keys)!=len(set(prior_keys)):
            raise ValueError('duplicate existing Elliott observations')
        present=set(prior_keys)&new_keys
        if len(present)==len(new_keys):
            # Idempotent retried capture: do not replace a committed snapshot.
            return key,previous.num_rows,len(body),'already_saved'
        if present:
            raise ValueError('partial previously committed Elliott snapshot')
        table=pa.concat_tables([previous,new]).sort_by([('boundary_utc','ascending'),
                ('pair','ascending'),('timeframe','ascending')])
    else:
        table=new.sort_by([('boundary_utc','ascending'),('pair','ascending'),('timeframe','ascending')])
    raw=pack(table)
    sha=hashlib.sha256(raw).hexdigest()
    lease={'IfMatch':etag} if etag else {'IfNoneMatch':'*'}
    client.put_object(Bucket=bucket,Key=key,Body=raw,ContentType='application/vnd.apache.parquet',
                      Metadata={'sha256':sha},**lease)
    remote=client.head_object(Bucket=bucket,Key=key)
    if remote['ContentLength']!=len(raw) or remote.get('Metadata',{}).get('sha256')!=sha:
        raise ValueError('remote Elliott Parquet verification failed')
    return key,table.num_rows,len(raw),'saved'

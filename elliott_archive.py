"""Read-only market research mirror. No exchange calls or trade state."""
def run():
    import os, time, gzip, json
    from urllib.request import urlopen
    from datetime import datetime, timezone
    last = 0
    while True:
        try:
            end=int(time.time()-80)//900*900
            if end==last:
                time.sleep(45)
                continue
            import boto3
            from crash_report_storage import R2_ENV_NAMES
            account,bucket,key,secret=(os.environ[k].strip() for k in R2_ENV_NAMES)
            client=boto3.client('s3',endpoint_url='https://'+account+'.r2.cloudflarestorage.com',
                                aws_access_key_id=key,aws_secret_access_key=secret,region_name='auto')
            with urlopen('https://mrp-pattern-feed.onrender.com/waves',timeout=35) as r:
                data=json.load(r)
            frames={'15m':900,'1h':3600,'4h':14400,'1d':86400}
            if any(data.get(p,{}).get(tf,{}).get('end')!=end//step*step
                   for p in ('BTCUSDT','ETHUSDT') for tf,step in frames.items()):
                time.sleep(60)
                continue
            stamp=datetime.fromtimestamp(end,timezone.utc).strftime('%Y/%m/%d/%H%M')
            path='elliott/v1/'+stamp+'.json.gz'
            record=dict(source='Binance Spot',captured=int(time.time()),boundary=end,horizon=12,series=data)
            body=gzip.compress(json.dumps(record,separators=(',',':')).encode())
            try:
                client.put_object(Bucket=bucket,Key=path,Body=body,ContentType='application/json',
                                  ContentEncoding='gzip',IfNoneMatch='*')
            except Exception as err:
                if getattr(err,'response',{}).get('ResponseMetadata',{}).get('HTTPStatusCode')!=412: raise
            last=end
            print('EW_ARCHIVE saved',path,len(body),flush=True)
        except Exception as err:
            print('EW_ARCHIVE retry',type(err).__name__,getattr(err,'response',{}).get('Error',{}).get('Code',''),flush=True)
            time.sleep(120)

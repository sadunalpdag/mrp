"""Read-only market research mirror. No exchange calls or trade state."""
def run():
    import os, time, json, gzip
    from datetime import datetime, timezone
    from urllib.request import urlopen
    from elliott_parquet import archive
    # Independent public Bybit research, not connected to any order path.
    try:
        import threading
        from bybit_liquidation_research import run as collect_liquidation
        threading.Thread(target=collect_liquidation,daemon=True,name="bybit-liquidation-v1").start()
    except Exception as err:
        print("LIQ_V1_START",type(err).__name__,flush=True)
    last = 0
    while True:
        try:
            end=int(time.time()-80)//900*900
            if end==last:
                time.sleep(45)
                continue
            import boto3
            from botocore.config import Config
            from crash_report_storage import R2_ENV_NAMES
            account,bucket,key,secret=(os.environ[k].strip() for k in R2_ENV_NAMES)
            client=boto3.client('s3',endpoint_url='https://'+account+'.r2.cloudflarestorage.com',
                                aws_access_key_id=key,aws_secret_access_key=secret,region_name='auto',
                                config=Config(connect_timeout=5,read_timeout=30,retries={'max_attempts':2}))
            with urlopen('https://mrp-pattern-feed.onrender.com/waves',timeout=35) as r:
                data=json.load(r)
            try:
                from elliott_ai_compare import offer
                offer(data,end)
            except Exception as err:
                print("EW_AI_OFFER",type(err).__name__,flush=True)
            try:
                path,rows,size,status=archive(client,bucket,data,end,int(time.time()))
            except Exception as failure:
                # Keep the full capture if Parquet storage is temporarily
                # unavailable. Never mark it as a successful Parquet write.
                frames={'15m':900,'1h':3600,'4h':14400,'1d':86400}
                if any(data.get(p,{}).get(tf,{}).get('end')!=end//step*step
                       for p in ('BTCUSDT','ETHUSDT') for tf,step in frames.items()):
                    raise
                stamp=datetime.fromtimestamp(end,timezone.utc).strftime('%Y/%m/%d/%H%M')
                fallback='elliott/v2/recovery/'+stamp+'.json.gz'
                record=dict(source='Binance Spot',captured=int(time.time()),boundary=end,horizon=12,series=data)
                body=gzip.compress(json.dumps(record,separators=(',',':'),allow_nan=False).encode())
                try:
                    client.put_object(Bucket=bucket,Key=fallback,Body=body,ContentType='application/json',
                                      ContentEncoding='gzip',IfNoneMatch='*')
                except Exception as err:
                    if getattr(err,'response',{}).get('ResponseMetadata',{}).get('HTTPStatusCode')!=412: raise
                print('EW_PARQUET recovery',fallback,type(failure).__name__,flush=True)
                last=end
                continue
            last=end
            print('EW_PARQUET',status,path,'rows',rows,'bytes',size,flush=True)
        except Exception as err:
            print('EW_PARQUET retry',type(err).__name__,getattr(err,'response',{}).get('Error',{}).get('Code',''),flush=True)
            time.sleep(60)

"""Bounded, read-only-source R2 pilot; no exchange, order or Sheets calls."""
import os
import time
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

DURATION = 72 * 3600
INTERVAL = 3600
MAX_OBJECTS = 30
MAX_COMPRESSED = 8 * 1024 * 1024
PARIS = ZoneInfo("Europe/Paris")

def log(*args):
    print("[R2 PARQUET PILOT]", *args, flush=True)

def prefixes(now):
    result = set()
    for delta in range(2):
        day = now - timedelta(days=delta)
        month = day.strftime("%Y/%m")
        for root in ("candle-learning", "candlestick-paper", "llm-auto-paper",
                     "coinbeacon-ai-learning"):
            result.add(f"{root}/daily/{month}/")
        result.add("btc-direction/" + day.strftime("%Y/%m/%d/"))
        result.add("bull-bounce/" + day.strftime("%Y/%m/%d/"))
        for root in ("bull-flag-paper", "bull-patterns-learning"):
            result.add(f"{root}/{day.strftime('%Y-%m')}/")
    return sorted(result)

def run(data_dir):
    import hashlib
    import boto3
    from botocore.config import Config
    import r2_parquet_migrate as m
    from crash_report_storage import R2_ENV_NAMES, r2_configured
    if not r2_configured():
        log("NOT_CONFIGURED")
        return
    m.self_test()
    account, bucket, access, secret = [os.environ[n].strip() for n in R2_ENV_NAMES]
    client = boto3.client("s3", endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
        aws_access_key_id=access, aws_secret_access_key=secret, region_name="auto",
        config=Config(connect_timeout=5, read_timeout=30, retries={"max_attempts": 2}))
    db = sqlite3.connect(str(Path(data_dir) / "r2_parquet_pilot.sqlite3"))
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS pilot (id INTEGER PRIMARY KEY, start REAL NOT NULL)")
            db.execute("INSERT OR IGNORE INTO pilot VALUES (1, ?)", (time.time(),))
            db.execute("CREATE TABLE IF NOT EXISTS seen (key TEXT, etag TEXT, PRIMARY KEY(key, etag))")
        start = db.execute("SELECT start FROM pilot WHERE id=1").fetchone()[0]
        end = start + DURATION
        log("START", datetime.fromtimestamp(start, timezone.utc).isoformat(),
            "END", datetime.fromtimestamp(end, timezone.utc).isoformat())
        while time.time() < end:
            scanned = written = before = after = 0
            try:
                for prefix in prefixes(datetime.now(PARIS)):
                    for page in client.get_paginator("list_objects_v2").paginate(
                            Bucket=bucket, Prefix=prefix):
                        for obj in page.get("Contents", []):
                            if time.time() >= end or scanned >= MAX_OBJECTS:
                                break
                            key, etag = obj["Key"], obj.get("ETag", "")
                            if (not key.endswith((".json", ".json.gz", ".jsonl", ".jsonl.gz"))
                                    or obj["LastModified"].timestamp() < start
                                    or obj["Size"] > MAX_COMPRESSED):
                                continue
                            if db.execute("SELECT 1 FROM seen WHERE key=? AND etag=?",
                                          (key, etag)).fetchone():
                                continue
                            scanned += 1
                            try:
                                raw = m.read_object(client, bucket, key, MAX_COMPRESSED, etag)
                                try:
                                    packed, rows = m.convert(raw, key)
                                except Exception as exc:
                                    log("SKIP_CONVERSION", key, type(exc).__name__)
                                else:
                                    if len(packed) < len(raw):
                                        dest = m.DEST + key + ".parquet"
                                        source_sha = hashlib.sha256(raw).hexdigest()
                                        client.put_object(Bucket=bucket, Key=dest, Body=packed,
                                            ContentType="application/vnd.apache.parquet",
                                            Metadata={"source-sha256": source_sha})
                                        remote = m.read_object(client, bucket, dest, len(packed))
                                        if hashlib.sha256(remote).digest() != hashlib.sha256(packed).digest():
                                            raise ValueError("remote checksum mismatch")
                                        written += 1
                                        before += len(raw)
                                        after += len(packed)
                                        log("VERIFIED", key, rows, len(raw), len(packed))
                                    else:
                                        log("SKIP_NOT_SMALLER", key, len(raw), len(packed))
                                with db:
                                    db.execute("INSERT OR IGNORE INTO seen VALUES (?,?)", (key, etag))
                            except Exception as exc:
                                log("RETRY", key, type(exc).__name__)
                        if scanned >= MAX_OBJECTS or time.time() >= end:
                            break
                    if scanned >= MAX_OBJECTS or time.time() >= end:
                        break
            except Exception as exc:
                log("SCAN_ERROR", type(exc).__name__)
            log("CYCLE", "scanned", scanned, "written", written,
                "source_bytes", before, "parquet_bytes", after)
            time.sleep(max(0, min(INTERVAL, end - time.time())))
        log("EXPIRED; originals retained")
    finally:
        db.close()

def start(data_dir):
    def isolated():
        try:
            time.sleep(120)
            run(data_dir)
        except Exception as exc:
            log("DISABLED", type(exc).__name__)
    threading.Thread(target=isolated, daemon=True, name="r2-parquet-pilot").start()

"""Offline R2 research archive migration. Never changes trading state or deletes data.

Install: pip install 'pyarrow>=16' boto3
Dry run: python r2_parquet_migrate.py --prefix bull-flag-paper/
Write verified copies: append --write
Uses the existing CRASH_REPORT_R2_* environment variables.
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import PurePosixPath

from crash_report_storage import R2_ENV_NAMES, r2_configured

MAX_SOURCE = 32 * 1024 * 1024
MAX_DECODED = 64 * 1024 * 1024
DEST = "parquet-research/"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode(raw, key):
    if raw.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
            raw = f.read(MAX_DECODED + 1)
    if len(raw) > MAX_DECODED:
        raise ValueError("decoded size limit")
    txt = raw.decode("utf-8-sig")
    if key.endswith((".jsonl", ".jsonl.gz", ".ndjson", ".ndjson.gz")):
        return [json.loads(line) for line in txt.splitlines() if line.strip()], "lines"
    return json.loads(txt), "json"


def table_for(value, source_format):
    import pyarrow as pa
    if isinstance(value, list):
        rows, layout = value, {"kind": "list"}
    elif isinstance(value, dict):
        # Daily envelopes commonly hold a list of records plus summary metadata.
        candidates = [(k, v) for k, v in value.items()
                      if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        if len(candidates) == 1:
            key, rows = candidates[0]
            layout = {"kind": "envelope", "key": key,
                      "rest": {k: v for k, v in value.items() if k != key}}
        else:
            rows, layout = [value], {"kind": "object"}
    else:
        raise ValueError("unsupported JSON root")
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("not a nonempty record table")
    if not all(row for row in rows):
        raise ValueError("empty record")
    table = pa.Table.from_pylist(rows)
    if not table.num_columns:
        raise ValueError("empty schema")
    layout["source_format"] = source_format
    return table.replace_schema_metadata({b"r2_json_layout": canonical(layout)})


def restore(table):
    layout = json.loads(table.schema.metadata[b"r2_json_layout"])
    rows = table.to_pylist()
    if layout["kind"] == "object":
        return rows[0]
    if layout["kind"] == "envelope":
        return {**layout["rest"], layout["key"]: rows}
    return rows


def convert(raw, key):
    import pyarrow as pa
    import pyarrow.parquet as pq
    value, source_format = decode(raw, key)
    table = table_for(value, source_format)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=3)
    packed = buf.getvalue()
    # Reject missing fields, mixed types, numeric changes, and any semantic loss.
    restored = restore(pq.read_table(pa.BufferReader(packed)))
    if canonical(restored) != canonical(value):
        raise ValueError("roundtrip mismatch")
    return packed, table.num_rows


def read_object(client, bucket, key, max_bytes, etag=None):
    args = {"Bucket": bucket, "Key": key}
    if etag:
        args["IfMatch"] = etag
    response = client.get_object(**args)
    body = response["Body"]
    try:
        raw = body.read(max_bytes + 1)
    finally:
        body.close()
    if len(raw) > max_bytes or len(raw) != response["ContentLength"]:
        raise ValueError("object size mismatch or limit")
    return raw


def self_test():
    source = canonical({"day": "2026-12-17", "records": [
        {"symbol": "BTCUSDT", "rsi": 30.5, "tp": True} for _ in range(2000)
    ]})
    out, n = convert(gzip.compress(source), "test.json.gz")
    assert n == 2000 and out[:4] == b"PAR1"
    # Missing keys must not be silently converted to explicit null.
    try:
        convert(b'[{"a":1},{"b":2}]', "test.json")
    except (ValueError, TypeError):
        pass
    else:
        raise AssertionError("lossy input accepted")
    print("SELF_TEST_OK")


def main():
    import os
    import boto3
    from botocore.config import Config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", help="Explicit source prefix, e.g. bull-flag-paper/")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--write", action="store_true", help="Write verified smaller copies; never delete originals")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.prefix or args.prefix.startswith(DEST) or not args.prefix.endswith("/"):
        parser.error("an explicit non-output folder prefix ending in / is required")
    if args.limit < 1:
        parser.error("--limit must be positive")
    if not r2_configured():
        raise SystemExit("R2_NOT_CONFIGURED")
    account, bucket, access, secret = [os.environ[n].strip() for n in R2_ENV_NAMES]
    client = boto3.client("s3", endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
                          aws_access_key_id=access, aws_secret_access_key=secret,
                          region_name="auto", config=Config(connect_timeout=10,
                          read_timeout=60, retries={"max_attempts": 3}))
    seen = accepted = written = skipped = errors = before = after = 0
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=args.prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if not key.endswith((".json", ".json.gz", ".jsonl", ".jsonl.gz", ".ndjson", ".ndjson.gz")):
                continue
            if seen >= args.limit:
                break
            seen += 1
            if item["Size"] > MAX_SOURCE:
                skipped += 1
                print("SKIP_SIZE", key, item["Size"], flush=True)
                continue
            try:
                raw = read_object(client, bucket, key, MAX_SOURCE, item.get("ETag"))
                packed, rows = convert(raw, key)
                if len(packed) >= len(raw):
                    skipped += 1
                    print("SKIP_NOT_SMALLER", key, len(raw), len(packed), flush=True)
                    continue
                source_hash = hashlib.sha256(raw).hexdigest()
                dest = DEST + key + ".parquet"
                if args.write:
                    # No deletion; existing live keys and signed links stay intact.
                    client.put_object(Bucket=bucket, Key=dest, Body=packed,
                                      ContentType="application/vnd.apache.parquet",
                                      Metadata={"source-sha256": source_hash})
                    remote = read_object(client, bucket, dest, len(packed))
                    if hashlib.sha256(remote).digest() != hashlib.sha256(packed).digest():
                        raise ValueError("uploaded parquet checksum mismatch")
                    written += 1
                accepted += 1
                before += len(raw)
                after += len(packed)
                print("VERIFIED", key, rows, len(raw), len(packed), flush=True)
            except Exception as exc:
                errors += 1
                print("SKIP_ERROR", key, type(exc).__name__, flush=True)
        if seen >= args.limit:
            break
    print(json.dumps({"mode": "write" if args.write else "dry-run", "seen": seen,
                      "accepted": accepted, "written": written, "skipped": skipped,
                      "errors": errors, "source_bytes": before,
                      "parquet_bytes": after, "potential_saved_bytes": before-after},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

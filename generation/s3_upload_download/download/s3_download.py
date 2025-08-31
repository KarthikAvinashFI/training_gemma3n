#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import concurrent.futures as cf
from pathlib import Path
from typing import List, Dict, Tuple

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from tqdm import tqdm


def s3_join(*parts: str) -> str:
    return "/".join([str(p).strip("/") for p in parts if str(p).strip("/") != ""])

def ensure_trailing_slash(p: str) -> str:
    return p if p.endswith("/") else p + "/"

def make_s3_client(max_workers: int):
    return boto3.client(
        "s3",
        config=Config(
            max_pool_connections=max_workers + 8,
            retries={"max_attempts": 12, "mode": "adaptive"},
        ),
    )

def list_s3_keys_under_prefix(s3, bucket: str, prefix: str) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    paginator = s3.get_paginator("list_objects_v2")
    pref = ensure_trailing_slash(prefix)
    for page in paginator.paginate(Bucket=bucket, Prefix=pref):
        for obj in page.get("Contents", []):
            out.append((obj["Key"], int(obj["Size"])))
    return out

def head_size(s3, bucket: str, key: str) -> int:
    try:
        res = s3.head_object(Bucket=bucket, Key=key)
        return int(res.get("ContentLength", -1))
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
            return -1
        raise

def plan_downloads(config: Dict) -> Tuple[List[Tuple[str, str, int]], int]:
    """
    JSON schema:
    {
      "bucket": "futureagi-eval-benchmarking",
      "base_prefix": "protect",
      "dry_run": true,
      "max_workers": 32,
      "items": [
        {"type":"file",   "src":"audios/test/a.wav", "dest":"/tmp/test_downloads/"},
        {"type":"prefix", "src":"audios/trainB",     "dest":"/tmp/trainB_mirror"}
      ]
    }
    Semantics:
      - type=file: if dest endswith / or is an existing directory -> save as dest/<basename(src)>, else save exactly to dest path.
      - type=prefix: mirror structure under dest/<relative-from-prefix>.
    """
    bucket = config["bucket"]
    base_prefix = config.get("base_prefix", "")
    items = config.get("items", [])

    s3 = make_s3_client(config.get("max_workers", 32))

    plan: List[Tuple[str, str, int]] = []
    total_remote = 0

    for it in items:
        typ = it["type"].lower()
        src = s3_join(base_prefix, it["src"])
        dest = it["dest"]

        if typ == "file":
            size = head_size(s3, bucket, src)
            if size < 0:
                tqdm.write(f"⚠️ Missing on S3: s3://{bucket}/{src}")
                continue
            total_remote += 1

            dest_path = Path(dest)
            if str(dest).endswith(os.sep) or (dest_path.exists() and dest_path.is_dir()):
                local_path = str(dest_path / Path(src).name)
            else:
                local_path = str(dest_path)

            if os.path.exists(local_path) and os.path.getsize(local_path) == size:
                continue
            plan.append((src, local_path, size))

        elif typ == "prefix":
            if not src.endswith("/"):
                src = src + "/"
            items_under = list_s3_keys_under_prefix(s3, bucket, src)
            total_remote += len(items_under)
            for key, size in items_under:
                rel = key[len(src):]
                local_path = str(Path(dest) / rel)
                if os.path.exists(local_path) and os.path.getsize(local_path) == size:
                    continue
                plan.append((key, local_path, size))

        else:
            raise ValueError(f"Unsupported type: {typ}")

    return plan, total_remote

def ensure_parent(local_path: str):
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)

def download_all(config: Dict):
    bucket = config["bucket"]
    dry_run = bool(config.get("dry_run", False))
    max_workers = int(config.get("max_workers", 32))

    plan, total_remote = plan_downloads(config)

    print("\n=== Download plan ===")
    print(f"Remote objects discovered : {total_remote}")
    print(f"Will download             : {len(plan)}")

    if dry_run or not plan:
        if dry_run:
            print("\n(DRY-RUN) First few:")
            for key, lp, _ in plan[:10]:
                print(f"  s3://{bucket}/{key} -> {lp}")
        print("Exiting.")
        return

    s3 = make_s3_client(max_workers)

    ok = fail = 0
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = []
        for key, lp, _ in plan:
            ensure_parent(lp)
            futures.append(ex.submit(s3.download_file, bucket, key, lp))

        for fut, (key, lp, _) in zip(tqdm(cf.as_completed(futures), total=len(futures), unit="file"), plan):
            try:
                fut.result()
                ok += 1
            except ClientError as e:
                fail += 1
                tqdm.write(f"❌ {key} -> {lp}: {e}")

    print(f"\nDownload complete. OK={ok}, FAIL={fail}")

def main():
    ap = argparse.ArgumentParser(description="Download files/prefixes from S3 using a single JSON config.")
    ap.add_argument("--config", required=True, help="Path to download_map.json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    download_all(cfg)

if __name__ == "__main__":
    main()

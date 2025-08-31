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
from boto3.s3.transfer import TransferConfig
from tqdm import tqdm


def s3_join(*parts: str) -> str:
    return "/".join([str(p).strip("/") for p in parts if str(p).strip("/") != ""])

def last_segment(path: str) -> str:
    return str(path).rstrip("/").split("/")[-1]

def is_dir_like_s3(dest: str) -> bool:
    # Treat as container if endswith('/') OR last segment has no dot => "test" == "test/"
    return dest.endswith("/") or ("." not in last_segment(dest))

def make_s3_client(max_workers: int, tx_conc: int):
    return boto3.client(
        "s3",
        config=Config(
            max_pool_connections=max_workers + tx_conc,
            retries={"max_attempts": 12, "mode": "adaptive"},
        ),
    )

def make_transfer_config(tx_conc: int, part_mb: int = 8):
    part = part_mb * 1024 * 1024
    return TransferConfig(
        multipart_threshold=part,
        multipart_chunksize=part,
        max_concurrency=tx_conc,
        use_threads=True,
    )

def walk_dir(src_root: str) -> List[Tuple[str, str]]:
    out = []
    for r, _, files in os.walk(src_root):
        for fn in files:
            full = os.path.join(r, fn)
            rel  = os.path.relpath(full, src_root).replace("\\", "/")
            out.append((full, rel))
    return out

def head_size(s3, bucket: str, key: str) -> int:
    try:
        res = s3.head_object(Bucket=bucket, Key=key)
        return int(res.get("ContentLength", -1))
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code")
        if code in ("404", "NoSuchKey"):
            return -1
        raise

def head_sizes_concurrent(s3, bucket: str, pairs: List[Tuple[str, str]], max_workers: int) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(head_size, s3, bucket, key): key for _, key in pairs}
        for fut in cf.as_completed(futs):
            key = futs[fut]
            try:
                sizes[key] = fut.result()
            except Exception:
                sizes[key] = -1
    return sizes

def plan_uploads(config: Dict, s3):
    """
    Returns:
      to_upload: List[dict] with keys {local, key, action, local_size, remote_size}
      counts: dict summary
    """
    bucket = config["bucket"]
    base_prefix = config.get("base_prefix", "")
    items = config.get("items", [])

    pairs: List[Tuple[str, str]] = []  # (local_path, s3_key)

    for it in items:
        typ = it["type"].lower()
        src = os.path.abspath(it["src"])
        dest = str(it["dest"]).strip()

        if not os.path.exists(src):
            raise FileNotFoundError(f"Source not found: {src}")

        dest_root = s3_join(base_prefix, dest)

        if typ == "file":
            key = s3_join(dest_root, os.path.basename(src)) if is_dir_like_s3(dest_root) else dest_root
            pairs.append((src, key))
        elif typ == "dir":
            for abs_file, rel in walk_dir(src):
                key = s3_join(dest_root, rel)
                pairs.append((abs_file, key))
        else:
            raise ValueError(f"Unsupported type: {typ}")

    remote_sizes = head_sizes_concurrent(s3, bucket, pairs, max_workers=int(config.get("max_workers", 32)))

    to_upload = []
    counts = {"total_local": len(pairs), "create": 0, "overwrite": 0, "up_to_date": 0}
    for lp, key in pairs:
        lsize = os.path.getsize(lp)
        rsize = remote_sizes.get(key, -1)
        if rsize == -1:
            to_upload.append({"local": lp, "key": key, "action": "CREATE", "local_size": lsize, "remote_size": rsize})
            counts["create"] += 1
        elif int(rsize) != int(lsize):
            to_upload.append({"local": lp, "key": key, "action": "OVERWRITE", "local_size": lsize, "remote_size": rsize})
            counts["overwrite"] += 1
        else:
            counts["up_to_date"] += 1

    return to_upload, counts

def human_bytes(n: int) -> str:
    size = float(n)
    for unit in ["B","KB","MB","GB","TB","PB"]:
        if size < 1024.0 or unit == "PB":
            return f"{size:.2f}{unit}"
        size /= 1024.0

def upload_all(config: Dict):
    bucket = config["bucket"]
    dry_run = bool(config.get("dry_run", False))
    max_workers = int(config.get("max_workers", 32))
    tx_conc = int(config.get("tx_conc", 8))
    part_mb = int(config.get("part_mb", 8))

    s3 = make_s3_client(max_workers, tx_conc)
    to_upload, counts = plan_uploads(config, s3)

    print("\n=== Upload plan ===")
    print(f"Local files discovered : {counts['total_local']}")
    print(f"Already up-to-date     : {counts['up_to_date']}")
    print(f"Creates                : {counts['create']}")
    print(f"Overwrites             : {counts['overwrite']}")
    print(f"Will upload            : {len(to_upload)}")

    if to_upload:
        print("\nPlan details:")
        for item in to_upload[:50]:  # cap verbose output
            r, l = item["remote_size"], item["local_size"]
            if r == -1:
                print(f"  [{item['action']}] {item['local']} -> s3://{bucket}/{item['key']}  (new: {human_bytes(l)} | {l} bytes)")
            else:
                print(f"  [{item['action']}] {item['local']} -> s3://{bucket}/{item['key']}  ({human_bytes(r)} → {human_bytes(l)} | {r} → {l} bytes)")
        if len(to_upload) > 50:
            print(f"  ...and {len(to_upload)-50} more")

    # Strict dry-run: never upload
    if dry_run:
        print("\nDRY-RUN is true — no uploads will be performed.")
        return

    if not to_upload:
        print("Nothing to do.")
        return

    # NEW: confirm once if any overwrite is present (only when not dry-run)
    if counts["overwrite"] > 0:
        ans = input("\nOverwrite detected. Proceed with upload (will overwrite listed keys)? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Aborted due to overwrite not confirmed.")
            return

    tx_cfg = make_transfer_config(tx_conc, part_mb)

    ok = fail = 0
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(
            s3.upload_file, item["local"], bucket, item["key"],
            ExtraArgs={"ACL": "bucket-owner-full-control"},
            Config=tx_cfg
        ) for item in to_upload]

        for fut, item in zip(tqdm(cf.as_completed(futs), total=len(futs), unit="file"), to_upload):
            try:
                fut.result()
                ok += 1
            except ClientError as e:
                fail += 1
                tqdm.write(f"❌ {item['key']}: {e}")

    print(f"\nUpload complete. OK={ok}, FAIL={fail}")

def main():
    ap = argparse.ArgumentParser(description="Upload files/folders to S3 (HEAD-only delta; strict dry-run; overwrite confirm).")
    ap.add_argument("--config", required=True, help="Path to upload_map.json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    upload_all(cfg)

if __name__ == "__main__":
    main()

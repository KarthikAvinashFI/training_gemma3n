#!/usr/bin/env python3
import os
import sys
import concurrent.futures as cf
from typing import List, Tuple

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from boto3.s3.transfer import TransferConfig, S3Transfer
from tqdm import tqdm

# --- CONFIG ---
LIST_PATH       = "image_paths_main.txt"            # one path per line (contains 'images/...')
BUCKET          = "futureagi-eval-benchmarking"
S3_PREFIX       = "protect"                         # prefix before 'images/...'
LOCAL_ROOT      = "/home/ubuntu/fi-slm/images"
SKIP_IF_EXISTS  = True
# Tuning knobs
MAX_WORKERS         = 32      # overall parallel file downloads
MAX_CONCURRENCY     = 32      # per-file multipart threads used by TransferManager
MULTIPART_THRESHOLD = 8 * 1024 * 1024    # 8MB -> multipart if file larger than this
CHUNK_SIZE          = 16 * 1024 * 1024   # 16MB per part

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def normalize_image_path(raw: str) -> str:
    s = raw.strip().strip('"').strip("'")
    if not s:
        return ""
    i = s.find("images/")
    return s[i:] if i != -1 else ""

def s3_key_from_rel(rel_img_path: str) -> str:
    return f"{S3_PREFIX.rstrip('/')}/{rel_img_path.lstrip('/')}"

def local_path_from_rel(rel_img_path: str) -> str:
    rel = rel_img_path.lstrip("/")
    if rel.startswith("images/"):
        rel = rel[len("images/"):]
    return os.path.join(LOCAL_ROOT, rel)

def read_list(list_path: str) -> List[str]:
    if not os.path.exists(list_path):
        print(f"List file not found: {list_path}", file=sys.stderr)
        sys.exit(1)
    paths = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            rel = normalize_image_path(line)
            if rel:
                paths.append(rel)
    return sorted(set(paths))

def build_clients() -> Tuple[S3Transfer, str]:
    # Bigger pool and adaptive retries help when parallelizing
    cfg = Config(
        max_pool_connections=max(64, MAX_WORKERS * 2),
        retries={"max_attempts": 10, "mode": "adaptive"},
    )
    s3 = boto3.client("s3", config=cfg)
    tcfg = TransferConfig(
        multipart_threshold=MULTIPART_THRESHOLD,
        multipart_chunksize=CHUNK_SIZE,
        max_concurrency=MAX_CONCURRENCY,
        use_threads=True,
    )
    transfer = S3Transfer(client=s3, config=tcfg)
    return transfer, BUCKET

def download_one(transfer: S3Transfer, bucket: str, rel_img: str) -> str:
    """Return 'downloaded' | 'skipped' | 'missing' | 'error'"""
    s3_key = s3_key_from_rel(rel_img)
    local_path = local_path_from_rel(rel_img)
    ensure_dir(os.path.dirname(local_path))

    if SKIP_IF_EXISTS and os.path.exists(local_path):
        return "skipped"

    try:
        transfer.download_file(bucket, s3_key, local_path)
        return "downloaded"
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code in {"404", "NoSuchKey"}:
            return "missing"
        return "error"
    except Exception:
        return "error"

def main():
    rel_paths = read_list(LIST_PATH)
    if not rel_paths:
        print("No valid image paths found.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(rel_paths)} unique image paths in {LIST_PATH}")

    transfer, bucket = build_clients()

    downloaded = skipped = missing = errors = 0

    # Submit jobs
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {
            ex.submit(download_one, transfer, bucket, rel): rel
            for rel in rel_paths
        }
        for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="Downloading", unit="file"):
            status = fut.result()
            if status == "downloaded":
                downloaded += 1
            elif status == "skipped":
                skipped += 1
            elif status == "missing":
                missing += 1
            else:
                errors += 1

    print("\nDone.")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped (exists): {skipped}")
    print(f"Missing on S3: {missing}")
    print(f"Errors: {errors}")

if __name__ == "__main__":
    main()

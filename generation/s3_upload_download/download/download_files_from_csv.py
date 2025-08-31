#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import concurrent.futures as cf
from pathlib import Path
from typing import Dict, Tuple

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from boto3.s3.transfer import TransferConfig
from tqdm import tqdm

# =========================
#          CONFIG
# =========================
CONFIG = {
    # CSV with at least: split, modality, and KEY_COL (below)
    "csv": "/home/ubuntu/fi-slm/datasets/fagi-t52334_i17761_a52309-lab-tok-v2.csv",

    # Which column in the CSV holds the file name or relative path
    # Examples: "path", "image_path", "audio_path", "s3_relpath", etc.
    "key_col": "path",

    # Column names for split and modality
    "split_col": "split",
    "modality_col": "modality",

    # S3 bucket and per-modality *base* prefixes (no leading/trailing slash)
    "bucket": "futureagi-eval-benchmarking",
    "s3_prefix": {
        "image": "protect/images",
        "audio": "protect/audios_generated",
        # Optionally add others or a default:
        # "text": "protect/texts"
    },

    # Put files under /data, preserving train/ and test/
    "local_root": {
        "image": "/data/datasets/images",
        "audio": "/data/datasets/audios",
    },

    # Concurrency knobs
    "max_workers": 96,   # number of threads (each download uses transfer concurrency below)
    "tx_conc": 8,        # multipart concurrency per download
    "part_mb": 8,        # part size (MB) for multipart downloads

    # Behavior
    "skip_if_exists": True,  # do not re-download existing local files
    "do_head": True,         # HEAD before download to verify existence & avoid 404s
}

# =========================
#        HELPERS
# =========================

def _s3_join(*parts: str) -> str:
    return "/".join([str(p).strip("/") for p in parts if str(p).strip("/") != ""])

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _looks_like_split_rel(p: str) -> bool:
    """Return True if p starts with 'train/' or 'test/' (case-insensitive)."""
    p = (p or "").lstrip("/").lower()
    return p.startswith("train/") or p.startswith("test/")

def _starts_with_any_prefix(p: str, bases: Dict[str, str]) -> bool:
    p = (p or "").lstrip("/")
    for _, base in bases.items():
        if p.startswith(base.strip("/") + "/") or p == base.strip("/"):
            return True
    return False

def _build_s3_key(file_col_val: str, split: str, modality: str, s3_prefix_map: Dict[str, str]) -> str:
    """
    Robust S3 key builder:
    - If value already starts with a configured base prefix (e.g., protect/images/...), use it as-is.
    - Else if it starts with 'train/' or 'test/', join with the base prefix.
    - Else treat as a file name and build <base_prefix>/<split>/<file>.
    """
    rel = (file_col_val or "").strip().lstrip("/")
    split = (split or "").strip().lower()
    modality = (modality or "").strip().lower()

    if modality not in s3_prefix_map:
        raise ValueError(f"Unknown modality '{modality}' (no s3_prefix configured).")

    base = s3_prefix_map[modality].strip("/")

    # Already a full prefixed path?
    if _starts_with_any_prefix(rel, s3_prefix_map):
        return rel  # already begins with protect/images or protect/audios_generated...

    # Starts with train/ or test/ (use under base)
    if _looks_like_split_rel(rel):
        return _s3_join(base, rel)

    # Else, treat it as a file name and build <base>/<split>/<file>
    if split not in ("train", "test"):
        # default to train if unexpected split value
        split = "train"
    return _s3_join(base, split, rel)

def _build_local_path(file_col_val: str, split: str, modality: str, local_roots: Dict[str, str]) -> str:
    """
    Put files under a per-modality local root, keeping 'train/' or 'test/' structure.
    - If CSV value starts with train/.. or test/.., preserve that tail under the root.
    - Else put under <root>/<split>/<filename_or_rel>.
    """
    rel = (file_col_val or "").strip().lstrip("/")
    split = (split or "").strip().lower()
    modality = (modality or "").strip().lower()

    if modality not in local_roots:
        raise ValueError(f"Unknown modality '{modality}' (no local_root configured).")

    root = local_roots[modality].rstrip("/")

    if _looks_like_split_rel(rel):
        local_rel = rel  # already includes train/ or test/...
    else:
        if split not in ("train", "test"):
            split = "train"
        local_rel = f"{split}/{rel}"

    return os.path.join(root, local_rel)

def _make_s3_client(max_workers: int, tx_conc: int):
    return boto3.client(
        "s3",
        config=BotoConfig(
            max_pool_connections=max_workers + tx_conc,
            retries={"max_attempts": 10, "mode": "adaptive"},
        ),
    )

def _make_transfer_config(tx_conc: int, part_mb: int = 8):
    size = int(part_mb) * 1024 * 1024
    return TransferConfig(
        multipart_threshold=size,
        multipart_chunksize=size,
        max_concurrency=int(tx_conc),
        use_threads=True,
    )

def _head_exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey"} or e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
            return False
        # other errors -> re-raise so the worker can record error
        raise

def _download_one(task: Tuple[str, str], s3, bucket: str, tx_cfg, skip_if_exists: bool, do_head: bool) -> str:
    """
    task = (s3_key, local_path)
    Returns status: "downloaded" | "skipped" | "missing" | "error"
    """
    key, local_path = task
    try:
        _ensure_dir(os.path.dirname(local_path))

        if skip_if_exists and os.path.exists(local_path):
            return "skipped"

        if do_head and not _head_exists(s3, bucket, key):
            return "missing"

        s3.download_file(bucket, key, local_path, Config=tx_cfg)
        return "downloaded"
    except ClientError:
        return "error"
    except Exception:
        return "error"

# =========================
#         MAIN
# =========================

def main():
    cfg = CONFIG.copy()

    # Build list of unique (s3_key, local_path) tasks
    if not os.path.exists(cfg["csv"]):
        raise FileNotFoundError(f"CSV not found: {cfg['csv']}")

    tasks = []
    seen = set()

    # Stream the CSV once
    with open(cfg["csv"], "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {cfg["key_col"], cfg["split_col"], cfg["modality_col"]}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        for row in reader:
            file_val = (row.get(cfg["key_col"]) or "").strip()
            if not file_val:
                continue

            modality = (row.get(cfg["modality_col"]) or "").strip().lower()
            split = (row.get(cfg["split_col"]) or "").strip().lower()

            # Build S3 key & local path
            try:
                s3_key = _build_s3_key(file_val, split, modality, cfg["s3_prefix"])
                local_path = _build_local_path(file_val, split, modality, cfg["local_root"])
            except ValueError as ve:
                # Unknown modality etc.—skip and warn
                tqdm.write(f"⚠️  Skipping row (bad modality or config): {ve}")
                continue

            pair = (s3_key, local_path)
            if pair in seen:
                continue
            seen.add(pair)
            tasks.append(pair)

    print(f"Planned {len(tasks)} unique downloads from {cfg['csv']}")

    if not tasks:
        print("Nothing to do.")
        return

    # Clients/configs
    s3 = _make_s3_client(cfg["max_workers"], cfg["tx_conc"])
    tx_cfg = _make_transfer_config(cfg["tx_conc"], cfg["part_mb"])

    # Run downloads concurrently
    counters = {"downloaded": 0, "skipped": 0, "missing": 0, "error": 0}
    with cf.ThreadPoolExecutor(max_workers=cfg["max_workers"]) as ex:
        futures = [ex.submit(_download_one, t, s3, cfg["bucket"], tx_cfg, cfg["skip_if_exists"], cfg["do_head"])
                   for t in tasks]
        for fut in tqdm(cf.as_completed(futures), total=len(futures), unit="file", desc="Downloading"):
            status = fut.result()
            counters[status] = counters.get(status, 0) + 1

    # Summary
    print("\nDone.")
    print(f"  Downloaded : {counters['downloaded']}")
    print(f"  Skipped    : {counters['skipped']} (already exists)")
    print(f"  Missing    : {counters['missing']} (404 on S3)")
    print(f"  Errors     : {counters['error']}")

if __name__ == "__main__":
    main()

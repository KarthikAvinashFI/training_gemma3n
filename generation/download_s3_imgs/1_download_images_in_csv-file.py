#!/usr/bin/env python3
import os
import sys
import csv
import boto3
from botocore.exceptions import ClientError
from tqdm import tqdm

# --- CONFIG ---
CSV_PATH        = "data_15k.csv"  # path to CSV on the EC2 box
BUCKET          = "futureagi-eval-benchmarking"
S3_PREFIX       = "protect"       # bucket path before "images/..."
LOCAL_ROOT      = "/home/ubuntu/fi-slm/images"   # target dir
KEY_COL         = "image_path"    # column that holds "images/train/....png"
SKIP_IF_EXISTS  = True

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def s3_key_from_row(image_path: str) -> str:
    # Row contains "images/train/..", bucket has "protect/images/train/.."
    image_path = image_path.lstrip("/")
    return f"{S3_PREFIX.rstrip('/')}/{image_path}"

def local_path_from_row(image_path: str) -> str:
    # Put everything under LOCAL_ROOT. Drop leading "images/" to avoid duplicating it.
    rel = image_path.lstrip("/")
    if rel.startswith("images/"):
        rel = rel[len("images/"):]  # keep "train/..."
    return os.path.join(LOCAL_ROOT, rel)

def main():
    if not os.path.exists(CSV_PATH):
        print(f"CSV not found: {CSV_PATH}", file=sys.stderr)
        sys.exit(1)

    s3 = boto3.client("s3")

    # Collect unique image paths from CSV
    keys = []
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if KEY_COL not in reader.fieldnames:
            raise ValueError(f"CSV missing column: {KEY_COL}")
        for row in reader:
            img = (row.get(KEY_COL) or "").strip()
            if img:
                keys.append(img)
    # De-dupe
    keys = sorted(set(keys))
    print(f"Found {len(keys)} unique rows in {CSV_PATH}")

    missing, errors, downloaded, skipped = 0, 0, 0, 0

    for img_path in tqdm(keys, desc="Downloading", unit="file"):
        s3_key = s3_key_from_row(img_path)
        local_path = local_path_from_row(img_path)
        ensure_dir(os.path.dirname(local_path))

        if SKIP_IF_EXISTS and os.path.exists(local_path):
            skipped += 1
            continue

        # Optional existence check (HEAD) before download
        try:
            s3.head_object(Bucket=BUCKET, Key=s3_key)
        except ClientError as e:
            code = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code == 404 or e.response.get("Error", {}).get("Code") in {"404", "NoSuchKey"}:
                missing += 1
                continue
            # Other errors: try to download anyway or count as error
            # Here we’ll just count as error and continue.
            errors += 1
            continue

        try:
            s3.download_file(BUCKET, s3_key, local_path)
            downloaded += 1
        except ClientError:
            errors += 1

    print("\nDone.")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped (already exists): {skipped}")
    print(f"Missing on S3: {missing}")
    print(f"Errors: {errors}")

if __name__ == "__main__":
    main()

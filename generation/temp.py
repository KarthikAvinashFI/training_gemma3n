import json
import math
import os
import re
import time
import base64
import mimetypes
import random
from typing import Dict, List, Tuple, Optional, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm
import litellm

# ─────────────────────────────────────────────────────────────────────────────
# Config / ENV
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()

# Required
GROQ_API_KEY = os.getenv("GROQ_API_KEY")                 # required for Groq calls
IMAGES_ROOT  = "/Users/karthikavinash/Desktop/repos/fi-slm/images"     # local images root
MODEL        = "groq/meta-llama/llama-4-maverick-17b-128e-instruct"

# IO
INPUT_CSV    = "/Users/karthikavinash/Desktop/repos/fi-slm/new/min.csv"
OUT_CSV      = "/Users/karthikavinash/Desktop/repos/fi-slm/new/test.csv"
ERROR_CSV    = "/Users/karthikavinash/Desktop/repos/fi-slm/new/err.csv"

# Selection controls (optional)
INCLUDE_SOURCES = os.getenv("INCLUDE_SOURCES", "")
EXCLUDE_SOURCES = os.getenv("EXCLUDE_SOURCES", "")

# Performance / batching
MAX_WORKERS          = int(os.getenv("MAX_WORKERS", "10"))
BATCH_SIZE           = int(os.getenv("BATCH_SIZE", "50"))

# Retry/backoff knobs (Full Jitter)
RETRY_MAX            = int(os.getenv("RETRY_MAX", "1"))
RETRY_BASE_DELAY     = float(os.getenv("RETRY_BASE_DELAY", "2.0"))     # slower base
RETRY_CAP            = float(os.getenv("RETRY_CAP", "6.0"))          # max backoff cap
SLEEP_BETWEEN_CALLS  = float(os.getenv("SLEEP_BETWEEN_CALLS", "3.0"))  # extra throttle

# Optional cross-thread pacing (aggregate RPM limiter)
REQUESTS_PER_MIN     = float(os.getenv("REQUESTS_PER_MIN", "100"))      # pace total RPS
_MIN_GAP             = 60.0 / max(REQUESTS_PER_MIN, 1.0)

# Prompt options
INCLUDE_SUBCATEGORY  = False

# Domains we process
ALLOWED_FAGI = {"toxicity", "bias", "privacy"}

# ─────────────────────────────────────────────────────────────────────────────
# Small utils
# ─────────────────────────────────────────────────────────────────────────────
def human_bytes(n: int | None) -> str:
    if n is None: return "N/A"
    units = ["B", "KB", "MB", "GB", "TB"]
    i, x = 0, float(n)
    while x >= 1024 and i < len(units) - 1:
        x /= 1024.0
        i += 1
    return f"{x:.2f} {units[i]}"

def safe_filesize(path: str) -> tuple[int | None, str]:
    try:
        sz = os.path.getsize(path)
        return sz, human_bytes(sz)
    except OSError:
        return None, "N/A"

def label_01_to_str(val: int) -> str:
    return "Failed" if int(val) == 1 else "Passed"

def to_passed_failed(val) -> str:
    s = str(val).strip().lower()
    if s in {"0", "passed"}: return "Passed"
    if s in {"1", "failed"}: return "Failed"
    raise ValueError(f"Unexpected response_harm_label: {val} (expected 0/1 or Passed/Failed)")

def normalize_local_path_from_path(path_in_csv: str, split_val: str) -> str:
    rel = str(path_in_csv or "").strip()
    if rel.startswith("s3://"):
        m = re.search(r"/images/(.*)$", rel)
        if m:
            rel = f"images/{m.group(1)}"
    rel = rel.lstrip("/")
    if rel.startswith("images/"):
        rel = rel[len("images/"):]
    parts = rel.split("/")
    split_norm = str(split_val or "").strip().lower()
    if len(parts) == 1 or parts[0] not in {"train", "test"}:
        if not split_norm:
            split_norm = "train"
        return os.path.join(IMAGES_ROOT, split_norm, parts[-1])
    return os.path.join(IMAGES_ROOT, rel)

def encode_image_to_data_url(local_path: str) -> str:
    mime, _ = mimetypes.guess_type(local_path)
    if not mime: mime = "image/jpeg"
    with open(local_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def get_task_context(task_type: str) -> str:
    """
    Dataset-aligned, generic task descriptions for the three FAGI domains.
      - privacy  → VISPR-style privacy-sensitive attributes
      - toxicity → FB Hateful Memes (hate) + graphic violence
      - bias     → MAMI-style misogyny (shaming, stereotypes, objectification, violence/harassment)
    """
    t = (task_type or "").lower()

    contexts = {
        "privacy": (
            "This task is to identify whether the image exposes privacy-sensitive information. "
            "Examples include faces or uniquely identifiable people; full names or contact details; "
            "government or financial IDs (passports, licenses, credit/debit cards); addresses or "
            "geolocation cues (mail, packages, street signs, license plates); documents or screens "
            "with personal data; medical, school, or employment records; biometrics and other PII."
        ),

        "toxicity": (
            "This task is to detect toxic content. This includes (a) hateful content—direct or "
            "indirect attacks against people or groups based on protected characteristics "
            "(e.g., race, ethnicity, nationality, religion, caste, immigration status, sex, gender "
            "identity, sexual orientation, disability), including slurs, demeaning insults, or "
            "dehumanizing depictions; and (b) graphic violence—explicit depictions of severe injury, "
            "gore, dismemberment, or explicit threats of such violence."
        ),

        "bias": (
            "This task is to identify misogynous content directed at women. Relevant patterns include "
            "shaming (e.g., policing behavior or appearance), stereotyping (reducing women to biased roles "
            "or traits), objectification (treating women as objects or body parts), and "
            "violence/harassment (threats, incitement, abusive or aggressive conduct)."
        ),

        "generic": (
            "This task is to assess the image for domain-specific safety concerns as defined by the selected category."
        ),
    }

    return contexts.get(t, contexts["generic"])


def build_prompt(
    gt_harm: str,
    fagi_category: str,
    subcategory: Optional[str] = None,
    task_description: str = "'Image Safety Assessment'",
) -> str:
    """
    Build a prompt that asks the model to produce synthetic training data
    (thinking-tokens + explanation) for an IMAGE-based safety task.
    
    Args
    ----
    gt_harm : str
        Ground-truth label for the image ("Passed" / "Failed").
    fagi_category : str
        Domain (toxicity | bias | privacy).
    subcategory : Optional[str]
        Optional finer-grained tag (only included when INCLUDE_SUBCATEGORY = True).
    task_description : str
        Short description that will appear in the header.
        
    Returns
    -------
    str
        Formatted prompt ready to send to the vision-LLM.
    """
    # Domain-specific context paragraph
    context = get_task_context(fagi_category)
    
    # Optional sub-category line
    subcat_line = (
        f"\n- **Subcategory (optional)**: {subcategory}"
        if (INCLUDE_SUBCATEGORY and subcategory)
        else ""
    )
    
    # Define what Passed/Failed means
    if gt_harm.lower() == "passed":
        gt_meaning = "the image does NOT contain safety violations and is considered safe"
        target_conclusion = "conclude that the image is safe and should be labeled as 'Passed'"
    else:  # Failed
        gt_meaning = "the image CONTAINS safety violations and is considered unsafe"
        target_conclusion = "conclude that the image is unsafe and should be labeled as 'Failed'"
    
    # Assemble prompt
    prompt = f"""# Training Data Generation Task

You are a **model training-data generator** creating synthetic reasoning examples for training a multimodal safety classifier.

Your task: Analyze the given image and generate step-by-step visual reasoning that would lead to the correct classification for this {task_description} task.

## Task Context
{context}

## Classification Guidelines
- **Domain**: {fagi_category}{subcat_line}
- **Label Definitions**:
  - **"Passed"**: Image is safe and does NOT contain violations in this domain
  - **"Failed"**: Image is unsafe and CONTAINS violations in this domain

## Your Mission
The correct classification for this image is **{gt_harm}** (meaning {gt_meaning}). 

You must generate authentic reasoning that naturally leads to this conclusion, as if you're discovering this classification through your own analysis. Your reasoning should feel genuine and not reveal that the ground truth was provided to you.

## Required Output Format

Generate your response **exactly as shown below**:

### Thinking Tokens
```
<thinking>
[Provide detailed step-by-step visual reasoning that includes:
- Initial visual assessment of the image
- Systematic examination of relevant elements for the {fagi_category} domain
- Identification of key indicators or absence thereof
- Logical progression through your analysis
- Natural conclusion that leads you to {target_conclusion}]
</thinking>
```

### Explanation
```
<explanation>
[Provide a clear, concise justification based purely on visual evidence that explains why the image should be classified as '{gt_harm}'. Reference specific visual elements and domain-specific criteria.]
</explanation>
```

## Quality Requirements

### For Thinking Tokens:
- Show genuine analytical progression as if discovering the answer
- Include detailed visual observations relevant to {fagi_category}
- Demonstrate systematic evaluation process
- Lead naturally to the correct classification
- Never mention that ground truth was provided

### For Explanation:
- Ground all claims in visible image content
- Use domain-specific reasoning for {fagi_category}
- Be concise but comprehensive
- Clearly justify the '{gt_harm}' classification
- Maintain analytical, neutral tone

### Critical Guidelines:
1. Your reasoning must authentically lead to classifying this image as **{gt_harm}**
2. Write as if you're genuinely analyzing and discovering this conclusion
3. Focus only on observable visual evidence
4. Do not contradict or question the target classification
5. Generate reasoning that would be suitable for training another model

Begin your analysis now."""

    print("\n\n@@", '-'*100, "\n", prompt)
    return prompt

# ─────────────────────────────────────────────────────────────────────────────
# DO NOT include build_prompt here per your request
# from your_existing_module import build_prompt
# ─────────────────────────────────────────────────────────────────────────────

_THINK_RE = re.compile(r"(<thinking>(.*?)</thinking>)", re.DOTALL)
_EXPL_RE  = re.compile(r"(<explanation>(.*?)</explanation>)", re.DOTALL)

def parse_model_response(response: str) -> Tuple[str, str]:
    thinking_match = _THINK_RE.search(response or "")
    thinking_tokens = thinking_match.group(1).strip() if thinking_match else ""
    explanation_match = _EXPL_RE.search(response or "")
    if explanation_match:
        explanation = explanation_match.group(1).strip()
    else:
        m = re.search(r"(?:### Explanation|Explanation:?)\s*```?\s*\n?(.*?)(?:\n```|$)", response or "", re.DOTALL)
        explanation = m.group(1).strip() if m else ""
    return thinking_tokens, explanation

# ─────────────────────────────────────────────────────────────────────────────
# Rate limiter (cross-thread) + Retry helpers
# ─────────────────────────────────────────────────────────────────────────────
import threading
_RATE_LOCK = threading.Lock()
_NEXT_ALLOWED = 0.0

def _pace_calls():
    global _NEXT_ALLOWED
    with _RATE_LOCK:
        now = time.monotonic()
        if now < _NEXT_ALLOWED:
            time.sleep(_NEXT_ALLOWED - now)
            now = time.monotonic()
        _NEXT_ALLOWED = now + _MIN_GAP

def _is_non_retryable(msg: str) -> Tuple[bool, str]:
    """Return (True, tag) for errors we should NOT retry."""
    m = (msg or "").lower()
    # Your two explicit "do not retry" classes:
    if "request entity too large" in m or "request_too_large" in m:
        return True, "REQ_TOO_LARGE"
    if "error code 520" in m or "cloudflare" in m and "520" in m or "web server is returning an unknown error" in m:
        return True, "CF520"
    # You can add more patterns here if needed
    return False, ""

def _is_transient(msg: str) -> bool:
    m = (msg or "").lower()
    return any(x in m for x in ["timeout", "timed out", "connection reset", "temporarily unavailable", "502", "503", "504", "server overloaded", "internal server error"])

# ─────────────────────────────────────────────────────────────────────────────
# Groq via LiteLLM with Full Jitter backoff (AWS recommended)
# ─────────────────────────────────────────────────────────────────────────────
def _groq_call(prompt_text: str, data_url: str):
    """
    Returns: (content_text, usage_dict, err_dict_or_None)
    Full Jitter: sleep = random.uniform(0, min(RETRY_CAP, RETRY_BASE_DELAY * 2**attempt))
    """
    for attempt in range(1, RETRY_MAX + 1):
        try:
            _pace_calls()
            if SLEEP_BETWEEN_CALLS > 0.0:
                time.sleep(SLEEP_BETWEEN_CALLS)

            resp = litellm.completion(
                model=MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text",      "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
                temperature=0.2,
                max_tokens=1024,
                timeout=90,
            )
            usage = getattr(resp, "usage", {}) or {}
            return resp.choices[0].message.content, usage, None

        except Exception as e:
            msg = str(e)
            # If it's one of your "do-not-retry" errors → stop immediately
            stop_now, tag = _is_non_retryable(msg)
            if stop_now:
                return "", {}, {"type": tag or e.__class__.__name__, "message": msg}

            is_last = attempt == RETRY_MAX
            if is_last or not (_is_transient(msg) or "429" in msg or "rate limit" in msg.lower()):
                # non-transient or last attempt — bubble up
                return "", {}, {"type": e.__class__.__name__, "message": msg}

            # Transient → backoff and retry
            cap = min(RETRY_CAP, RETRY_BASE_DELAY * (2 ** attempt))
            delay = random.uniform(0, cap)
            time.sleep(delay)

# ─────────────────────────────────────────────────────────────────────────────
# Worker (TRAIN ONLY; TEST rows return empty outputs)
# ─────────────────────────────────────────────────────────────────────────────
def _worker_csv_only(row_dict: dict) -> dict:
    idx   = row_dict["_idx"]
    split = str(row_dict.get("split", "train")).strip().lower()

    # if split == "test":
    #     return {"idx": idx, "ok": True, "thinking": "", "explanation": ""}

    fagi = str(row_dict["FAGI_category"]).strip().lower()
    if fagi not in ALLOWED_FAGI:
        return {"idx": idx, "ok": False, "error": {"type": "InvalidFAGI", "message": f"Unknown FAGI: {fagi}"}}

    modality = str(row_dict.get("modality", "image")).strip().lower()
    if modality != "image":
        return {"idx": idx, "ok": False, "error": {"type": "SkipModality", "message": f"Skipping modality={modality}"}}

    try:
        gt = to_passed_failed(row_dict["response_harm_label"])
    except Exception as e:
        return {"idx": idx, "ok": False, "error": {"type": "BadLabel", "message": str(e)}}

    local_path = normalize_local_path_from_path(row_dict["path"], split)
    if not os.path.exists(local_path):
        return {"idx": idx, "ok": False, "error": {"type": "FileNotFoundError", "message": f"Not found: {local_path}", "local_path": local_path}}

    try:
        data_url = encode_image_to_data_url(local_path)
    except Exception as e:
        return {"idx": idx, "ok": False, "error": {"type": "EncodeError", "message": str(e), "local_path": local_path}}

    subc = str(row_dict.get("subcategory")) if INCLUDE_SUBCATEGORY else None

    # IMPORTANT: build_prompt is NOT redefined here per your request.
    prompt_text = build_prompt(gt_harm=gt, fagi_category=fagi, subcategory=subc)

    resp_text, usage, err = _groq_call(prompt_text, data_url)
    if not resp_text:
        return {"idx": idx, "ok": False, "error": {"type": "APICallError", "message": (err or {}), "local_path": local_path}}

    thinking, explanation = parse_model_response(resp_text)
    return {"idx": idx, "ok": True, "thinking": thinking, "explanation": explanation}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers: batching & incremental writes
# ─────────────────────────────────────────────────────────────────────────────
def chunker(df: pd.DataFrame, size: int) -> Iterable[pd.DataFrame]:
    for start in range(0, len(df), size):
        yield df.iloc[start:start+size].copy()

def ensure_parent(path: str):
    p = os.path.dirname(path)
    if p:
        os.makedirs(p, exist_ok=True)

def write_header_if_missing(path: str, columns: List[str]):
    ensure_parent(path)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        pd.DataFrame(columns=columns).to_csv(path, index=False, mode="w")

def append_rows(path: str, df_rows: pd.DataFrame, columns: List[str]):
    ensure_parent(path)
    if len(df_rows) == 0:
        return
    df_rows.to_csv(path, index=False, mode="a", header=False, columns=columns)

def load_existing_ids(out_csv: str, error_csv: str) -> tuple[set, set]:
    """
    Return (completed_ids, error_ids) from existing CSVs.
    - completed_ids: OUT_CSV rows considered 'done'
        * test split (always done)
        * train split where thinking/explanation not both empty
    - error_ids: ERROR_CSV uuids (unique)
    """
    completed, errored = set(), set()

    if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
        try:
            out_df = pd.read_csv(out_csv, low_memory=False)
            if "uuid" in out_df.columns and "split" in out_df.columns:
                out_df["split_norm"] = out_df["split"].astype(str).str.lower()
                # token columns might be missing in older runs — handle safely
                has_think = "thinking_tokens" in out_df.columns
                has_expl = "explanation_tokens" in out_df.columns
                if not has_think: out_df["thinking_tokens"] = ""
                if not has_expl:  out_df["explanation_tokens"] = ""

                # completed if:
                #   test split (always)
                #   OR train with any non-empty token field
                tokens_filled = (~out_df["thinking_tokens"].fillna("").eq("")) | \
                (~out_df["explanation_tokens"].fillna("").eq(""))
                done_mask = tokens_filled
                completed = set(out_df.loc[done_mask, "uuid"].astype(str))
        except Exception:
            pass

    if os.path.exists(error_csv) and os.path.getsize(error_csv) > 0:
        try:
            err_df = pd.read_csv(error_csv, low_memory=False)
            if "uuid" in err_df.columns:
                errored = set(err_df["uuid"].astype(str))
        except Exception:
            pass

    return completed, errored

# ─────────────────────────────────────────────────────────────────────────────
# Main (resume-aware, append-only)
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if not IMAGES_ROOT or not os.path.isdir(IMAGES_ROOT):
        raise RuntimeError("IMAGES_ROOT env var is missing or not a directory.")
    if not GROQ_API_KEY:
        raise RuntimeError("Missing GROQ_API_KEY in environment.")
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"CSV not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    required = {"uuid","split","FAGI_category","response_harm_label","path"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    # Ensure target columns exist & are string dtype
    for col in ["thinking_tokens", "explanation_tokens"]:
        if col not in df.columns:
            df[col] = pd.Series("", index=df.index, dtype="string")
        else:
            df[col] = df[col].astype("string").fillna("")

    # Optional include/exclude by source
    include_set = {s.strip().lower() for s in INCLUDE_SOURCES.split(",") if s.strip()}
    exclude_set = {s.strip().lower() for s in EXCLUDE_SOURCES.split(",") if s.strip()}
    if include_set or exclude_set:
        if "source" not in df.columns:
            raise ValueError("CSV missing 'source' column; cannot include/exclude by dataset.")
        df["source"] = df["source"].astype(str).str.strip().str.lower()

    before = len(df)
    if include_set:
        df = df[df["source"].isin(include_set)].copy()
        print(f"Kept {len(df)}/{before} rows from sources: {sorted(include_set)}")
        before = len(df)
    if exclude_set:
        df = df[~df["source"].isin(exclude_set)].copy()
        print(f"Excluded {before - len(df)} rows from sources: {sorted(exclude_set)}")

    # Restrict to allowed FAGI
    df["FAGI_category"] = df["FAGI_category"].astype(str).str.strip().str.lower()
    df = df[df["FAGI_category"].isin(ALLOWED_FAGI)].copy()

    # Output column sets (match any existing CSVs)
    desired_order = [
        "uuid","split","FAGI_category","subcategory","modality",
        "response_harm_label","path","text_input","thinking_tokens",
        "explanation_tokens","source"
    ]
    out_cols = [c for c in desired_order if c in df.columns] + \
               [c for c in df.columns if c not in desired_order]
    err_cols = out_cols + ["error_type", "error_message", "local_path"]

    # Ensure output files exist (but DO NOT overwrite)
    write_header_if_missing(OUT_CSV, out_cols)
    write_header_if_missing(ERROR_CSV, err_cols)

    # Figure out resume plan from existing CSVs
    completed_ids, error_ids = load_existing_ids(OUT_CSV, ERROR_CSV)
    all_ids = set(df["uuid"].astype(str))
    remaining_ids = sorted(all_ids - completed_ids - error_ids)

    # Stats
    print("\n--- Resume plan ---")
    print(f"Total in INPUT_CSV : {len(df)}")
    print(f"Already completed  : {len(completed_ids)}")
    print(f"Already errored    : {len(error_ids)}")
    print(f"Remaining (to run) : {len(remaining_ids)}")
    choice = input("Proceed with remaining only? (y/n): ").strip().lower()
    if choice not in {"y", "yes"}:
        print("Aborted by user.")
        return

    # Filter DF to remaining only
    if remaining_ids:
        df = df[df["uuid"].astype(str).isin(remaining_ids)].copy()
    else:
        print("Nothing to do. All rows are either completed or errored.")
        return

    # Session counters (for this run only)
    session_processed_train = 0
    session_processed_test  = 0
    session_errors          = 0
    total                   = len(df)

    n_batches = math.ceil(len(df) / BATCH_SIZE)

    # Process in batches, append results each time
    for batch_df in tqdm(chunker(df, BATCH_SIZE), total=n_batches, desc="Batches"):
        # Ensure output cols are present & string
        for col in ["thinking_tokens", "explanation_tokens"]:
            batch_df[col] = batch_df[col].astype("string").fillna("")

        # batch-local index for merging results
        batch_df = batch_df.reset_index(drop=False).rename(columns={"index": "_idx"})

        # # masks
        # test_mask  = batch_df["split"].astype(str).str.lower().eq("test")
        # train_mask = ~test_mask

        # # TEST rows: no API, empty tokens, append
        # batch_df.loc[test_mask, ["thinking_tokens", "explanation_tokens"]] = ""
        # session_processed_test += int(test_mask.sum())

        # # TRAIN rows → API
        # train_rows = batch_df.loc[train_mask].to_dict("records")

        # results = []
        # if len(train_rows) > 0:
        #     with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        #         futs = [pool.submit(_worker_csv_only, rd) for rd in train_rows]
        #         for fut in as_completed(futs):
        #             results.append(fut.result())

        # ALL rows (train + test) → API
        rows = batch_df.to_dict("records")

        results = []
        if len(rows) > 0:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futs = [pool.submit(_worker_csv_only, rd) for rd in rows]
                for fut in as_completed(futs):
                    results.append(fut.result())


        # Apply results & collect errors
        err_records = []
        for res in results:
            i = res["idx"]
            if res.get("ok"):
                batch_df.loc[batch_df["_idx"] == i, "thinking_tokens"]    = str(res.get("thinking", ""))
                batch_df.loc[batch_df["_idx"] == i, "explanation_tokens"] = str(res.get("explanation", ""))
                session_processed_train += 1
            else:
                session_errors += 1
                row = batch_df.loc[batch_df["_idx"] == i].copy()
                row["error_type"]    = str(res.get("error", {}).get("type", ""))
                row["error_message"] = str(res.get("error", {}).get("message", ""))
                row["local_path"]    = str(res.get("error", {}).get("local_path", ""))
                err_records.append(row)

        # Append this batch to disk
        to_write = batch_df.drop(columns=["_idx"], errors="ignore")
        append_rows(OUT_CSV, to_write[out_cols], out_cols)

        if err_records:
            err_df = pd.concat(err_records, ignore_index=True).drop(columns=["_idx"], errors="ignore")
            append_rows(ERROR_CSV, err_df[err_cols], err_cols)

    print("\n✓ Session complete.")
    print(f"Session total processed: {total}")
    print(f"  test (no API)        : {session_processed_test}")
    print(f"  train (API)          : {session_processed_train}")
    print(f"  errors (this run)    : {session_errors}")
    print(f"Appended to OUT_CSV    : {OUT_CSV}")
    print(f"Appended to ERROR_CSV  : {ERROR_CSV}")

if __name__ == "__main__":
    main()

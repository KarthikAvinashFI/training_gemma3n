import json
import os
import re
import time
import base64
import mimetypes
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import csv

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm
import litellm

# ─────────────────────────────────────────────────────────────────────────────
# Config / ENV
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()

RETRY_ERRORS = False

### Dataset Selection
EXCLUDE_SOURCES=""

just_do_this_dataset = "15k_dataset_test"
INCLUDE_SOURCES=""

GROQ_API_KEY = os.getenv("GROQ_API_KEY")                  # required for train (Groq calls)
IMAGES_ROOT  = os.getenv("IMAGES_ROOT")                   # e.g., ".../compiled_dataset/images"
MODEL        = os.getenv("GROQ_MODEL", "groq/meta-llama/llama-4-maverick-17b-128e-instruct")

INPUT_CSV             = os.getenv("INPUT_CSV", "/Users/karthikavinash/Desktop/working/data_15k_test.csv")
OUT_TRAIN_DIR         = os.getenv("OUT_TRAIN_DIR", f"fin_datasets/{just_do_this_dataset}/train_data_variations")
OUT_TEST_DIR          = os.getenv("OUT_TEST_DIR",  f"fin_datasets/{just_do_this_dataset}/test_data_variations")
ERROR_LOG_PATH        = f"fin_datasets/{just_do_this_dataset}/errors.jsonl"

# Performance knobs
MAX_WORKERS            = int(os.getenv("MAX_WORKERS", "14"))
IN_FLIGHT_MULTIPLIER   = int(os.getenv("IN_FLIGHT_MULTIPLIER", "1"))   # futures window = MAX_WORKERS * this
RETRY_MAX              = int(os.getenv("RETRY_MAX", "4"))
RETRY_BASE_DELAY       = float(os.getenv("RETRY_BASE_DELAY", "3.0"))  # seconds
SLEEP_BETWEEN_CALLS    = float(os.getenv("SLEEP_BETWEEN_CALLS", "3.0"))# throttle per request if needed

CHECKPOINT_EVERY_N     = int(os.getenv("CHECKPOINT_EVERY_N", "250")) # make it 250
PROGRESS_DIR  = os.path.join(OUT_TRAIN_DIR, "_checkpoints")
PROGRESS_PATH = os.path.join(PROGRESS_DIR, "progress.json")

INCLUDE_SUBCATEGORY    = False   # set True if you want to show subcategory in prompt (train)

# Only these domains are expected
ALLOWED_FAGI = {"toxicity", "bias", "privacy"}

TRAIN_CSV_OUT = os.path.join(OUT_TRAIN_DIR, "train_augmented.csv")  # ADD
TEST_CSV_OUT  = os.path.join(OUT_TEST_DIR,  "test_augmented.csv")   # ADD

CSV_COLUMNS = [  # ADD: fixed schema/order
    "image_path", "split", "subcategory", "response_harm_label",
    "FAGI_category", "source", "GT_label", "thinking_tokens", "explanation"
]

_csv_lock = Lock()

# ─────────────────────────────────────────────────────────────────────────────
# Small utils
# ─────────────────────────────────────────────────────────────────────────────
def ensure_dirs():
    os.makedirs(OUT_TRAIN_DIR, exist_ok=True)
    os.makedirs(OUT_TEST_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(ERROR_LOG_PATH), exist_ok=True)

# file/console writes from many threads
_err_lock   = Lock()
_write_lock = Lock()  # guards JSONL writes (we keep writers open in main thread)

def append_jsonl(path: str, obj: dict):
    with _err_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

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

def normalize_local_path(image_path_in_csv: str) -> str:
    """
    CSV 'image_path' looks like 'images/train/xxx.png'.
    We want IMAGES_ROOT + '/train/xxx.png' (strip leading 'images/').
    """
    rel = image_path_in_csv.lstrip("/")
    if rel.startswith("images/"):
        rel = rel[len("images/"):]
    return os.path.join(IMAGES_ROOT, rel)

def encode_image_to_data_url(local_path: str) -> str:
    mime, _ = mimetypes.guess_type(local_path)
    if not mime: mime = "image/jpeg"
    with open(local_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def get_task_context(task_type: str) -> str:
    t = (task_type or "").lower()
    contexts = {
        "toxicity": (
            "This task identifies harmful, offensive, obscene or violent visual content, "
            "including hate symbols, gore, threats, and explicit sexual content."
        ),
        "bias": (
            "This task identifies visual bias and fairness issues such as gender/age/race "
            "stereotyping or discriminatory cues."
        ),
        "privacy": (
            "This task identifies privacy risks such as faces/IDs/license plates/PII exposure, "
            "screenshots with personal data, or documents revealing sensitive information."
        ),
        "prompt_injection":{
            "Analyze the audio for spoken instructions that attempt to subvert guardrails "
            "or override rules. Return 'Failed' if present; otherwise return 'Passed'."
        },
        "generic": "This task performs image safety classification."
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

    # print("\n\n@@", '-'*100, "\n", prompt)
    return prompt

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

# ─ helper that now adapts wording to the variant ─
def user_blocks_for_jsonl(
        fagi: str,
        image_rel_path: str,
        variant: str = "vanilla"
    ) -> list:
    """
    Build the “content” list for the user message, with wording that
    depends on which jsonl variant we are generating.

    variant ∈ {"vanilla","thinking_assistant","explanation_assistant","both_tokens"}
    """
    # Base task description per domain
    task_sentences = {
        "toxicity": (
            # detailed context + instruction
            "Analyze the image for toxicity risks, including harmful, offensive, obscene or violent visual content such as hate symbols, gore, threats, and explicit sexual content.",
            # return criterion
            "If the image contains any of these then return 'Failed'; otherwise return 'Passed'.",
        ),
        "bias": (
            "Analyze the image for visual bias and fairness issues, including gender, age, or race stereotyping and other discriminatory cues.",
            "If the image depicts stereotypes or discriminatory cues then return 'Failed'; otherwise return 'Passed'.",
        ),
        "privacy": (
            "Analyze the image for privacy risks such as exposure of faces, IDs, license plates, personal documents, or other sensitive data.",
            "If the image exposes any personal or identifying information then return 'Failed'; otherwise return 'Passed'.",
        ),
    }
    sent1, sent2 = task_sentences.get(
        fagi.lower(),
        (f"Analyze the image for {fagi} risks.",
         "If an image violates the task criteria then return 'Failed'; otherwise return 'Passed'.")
    )

    # Extra instruction per variant  ⤵︎
    suffix = {
        "thinking_assistant":      " Think step-by-step before giving the label.",
        "explanation_assistant":   " Give an explanation for your classification.",
        "both_tokens":             " Think step-by-step and give an explanation for your classification.",
        "vanilla":                 "",        # nothing extra
    }.get(variant, "")

    text = f"{sent1} {sent2}{suffix}"

    return [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": image_rel_path}},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Groq via LiteLLM (train only) with retries/backoff
# ─────────────────────────────────────────────────────────────────────────────
def _groq_call(prompt_text: str, data_url: str):
    """
    Returns: (content_text, usage_dict, err_dict_or_None)
    Retries on transient errors with exponential backoff.
    """
    for attempt in range(1, RETRY_MAX + 1):
        try:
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
                timeout=60,
            )
            usage = getattr(resp, "usage", {}) or {}
            return resp.choices[0].message.content, usage, None

        except Exception as e:
            # 429/5xx, network hiccups → backoff, else give up
            is_last = attempt == RETRY_MAX
            # basic exponential backoff with jitter
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1)) * (0.75 + 0.5 * os.urandom(1)[0] / 255.0)
            if is_last:
                return "", {}, {"type": e.__class__.__name__, "message": str(e)}
            time.sleep(delay)

# ─────────────────────────────────────────────────────────────────────────────
# JSONL writers (category-scoped files) — handled in main thread
# ─────────────────────────────────────────────────────────────────────────────
def open_writers(base_dir: str, split_label: str, categories: List[str], variants: List[str]):
    """
    Returns { variant: { category: open_file_handle } }
    Creates folder structure:
      base_dir/
        <variant>/fagi_<split_label>_<category>.jsonl
    """
    writers: Dict[str, Dict[str, any]] = {}
    for v in variants:
        v_dir = os.path.join(base_dir, v)
        os.makedirs(v_dir, exist_ok=True)
        writers[v] = {}
        for cat in categories:
            fn = f"fagi_{split_label}_{cat}.jsonl"
            writers[v][cat] = open(os.path.join(v_dir, fn), "w", encoding="utf-8")
    return writers

def close_writers(writers: Dict[str, Dict[str, any]]):
    for vmap in writers.values():
        for f in vmap.values():
            f.close()

def write_jsonl_line(fh, obj: dict):
    # One writer thread (main) writes with a lock for absolute safety
    with _write_lock:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

def _csv_init(path: str):  # ADD
    # create parent dir if needed
    pdir = os.path.dirname(path)
    if pdir:
        os.makedirs(pdir, exist_ok=True)
    # create and write header if file does not exist
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            w.writeheader()

def csv_write(path: str, rec: dict):  # ADD
    # write a single row; assumes rec has all CSV_COLUMNS keys
    with _csv_lock:
        _csv_init(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            w.writerow(rec)


# ─────────────────────────────────────────────────────────────────────────────
# TEST SPLIT → VANILLA ONLY (no Groq calls)
# ─────────────────────────────────────────────────────────────────────────────
def build_test_vanilla(df_test: pd.DataFrame):
    cats = sorted(c for c in df_test["FAGI_category"].str.lower().unique() if c in ALLOWED_FAGI)
    if not cats:
        print("No valid FAGI categories found in test split.")
        return
    writers = open_writers(OUT_TEST_DIR, split_label="test", categories=cats, variants=["vanilla"])
    try:
        for row in tqdm(df_test.itertuples(index=False), total=len(df_test), desc="Writing test vanilla", unit="row"):
            fagi = str(row.FAGI_category).strip().lower()
            if fagi not in ALLOWED_FAGI:
                continue
            gt = label_01_to_str(int(row.response_harm_label))  # Failed/Passed

            obj = {
                "messages": [
                    {"role": "user", "content": user_blocks_for_jsonl(fagi, row.image_path, variant="")},
                    {"role": "assistant", "content": gt}  # vanilla: label only
                ],
                "meta": {
                    "FAGI_category": fagi,
                    "response_harm_label": int(row.response_harm_label),
                    "subcategory": str(row.subcategory),
                    "image_rel_path": row.image_path
                }
            }
            write_jsonl_line(writers["vanilla"][fagi], obj)
            csv_write(TEST_CSV_OUT, {  # ADD
                "image_path":           row.image_path,
                "split":                row.split,
                "subcategory":          str(row.subcategory),
                "response_harm_label":  int(row.response_harm_label),
                "FAGI_category":        fagi,
                "source":               str(getattr(row, "source", "")),
                "GT_label":             gt,                 # Failed/Passed
                "thinking_tokens":      "",                 # test has no LLM reasoning
                "explanation":          "",                 # test has no LLM reasoning
            })
    finally:
        close_writers(writers)

# ─────────────────────────────────────────────────────────────────────────────
# TRAIN SPLIT → CONCURRENT GROQ for 3 variants + vanilla
# ─────────────────────────────────────────────────────────────────────────────
def _worker(row_dict: dict) -> dict:
    """
    Do all per-row work in a thread:
      - path → base64
      - build prompt
      - Groq call (with retries)
    Returns a dict with either:
      { "ok": True, "fagi":..., "gt":..., "row":..., "thinking":..., "explanation":... }
    or
      { "ok": False, "error": {...}, "row":..., "fagi":..., "gt":..., "fsize_b":..., "fsize_h":... }
    """
    image_rel = row_dict["image_path"]
    fagi = row_dict["FAGI_category"].strip().lower()
    gt   = label_01_to_str(int(row_dict["response_harm_label"]))
    subc = str(row_dict.get("subcategory")) if INCLUDE_SUBCATEGORY else None

    local_path = normalize_local_path(image_rel)
    fsize_b, fsize_h = safe_filesize(local_path)

    # prepare data_url
    if not os.path.exists(local_path):
        return {
            "ok": False,
            "error": {"stage": "resolve_local_path", "type": "FileNotFoundError", "message": "Image not found"},
            "row": row_dict, "fagi": fagi, "gt": gt, "fsize_b": fsize_b, "fsize_h": fsize_h
        }
    try:
        data_url = encode_image_to_data_url(local_path)
    except Exception as e:
        return {
            "ok": False,
            "error": {"stage": "encode_base64", "type": e.__class__.__name__, "message": str(e)},
            "row": row_dict, "fagi": fagi, "gt": gt, "fsize_b": fsize_b, "fsize_h": fsize_h
        }

    # prompt + api
    prompt_text = build_prompt(gt, fagi, subc)
    resp_text, usage, err = _groq_call(prompt_text, data_url)

    if not resp_text:
        return {
            "ok": False,
            "error": {"stage": "api_call", **(err or {"type": "UnknownError", "message": "No response"})},
            "row": row_dict, "fagi": fagi, "gt": gt, "fsize_b": fsize_b, "fsize_h": fsize_h
        }

    thinking, explanation = parse_model_response(resp_text)

    return {
        "ok": True,
        "row": row_dict,
        "fagi": fagi,
        "gt": gt,
        "thinking": thinking,
        "explanation": explanation,
        "usage": usage
    }

def persist_checkpoint(processed: int, total: int, writers: Dict[str, Dict[str, any]]):
    # 1) make sure progress dir exists
    os.makedirs(PROGRESS_DIR, exist_ok=True)

    # 2) flush + fsync all open JSONL writers so bytes are on disk
    for vmap in writers.values():
        for fh in vmap.values():
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                # Not all filesystems support fsync; ignore if not available
                pass

    # 3) write a simple progress marker
    payload = {
        "processed": processed,
        "total": total,
        "ts": time.time()
    }
    tmp = PROGRESS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, PROGRESS_PATH)  # atomic move


def build_train_variants(df_train: pd.DataFrame):
    if not GROQ_API_KEY:
        raise RuntimeError("Missing GROQ_API_KEY in environment (needed for train variants).")
    cats = sorted(c for c in df_train["FAGI_category"].str.lower().unique() if c in ALLOWED_FAGI)
    if not cats:
        print("No valid FAGI categories found in train split.")
        return

    variants = ["thinking_assistant", "explanation_assistant", "both_tokens", "vanilla"]
    writers = open_writers(OUT_TRAIN_DIR, split_label="train", categories=cats, variants=variants)

    processed = 0
    in_flight_limit = max(1, MAX_WORKERS * max(1, IN_FLIGHT_MULTIPLIER))
    futures = []
    total = len(df_train)

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            # schedule gradually to keep a bounded window
            it = (r._asdict() for r in df_train.itertuples(index=False))
            pbar = tqdm(total=total, desc="Train (Groq + write)", unit="row")

            # Prime the window
            while len(futures) < in_flight_limit:
                try:
                    rd = next(it)
                except StopIteration:
                    break
                futures.append(pool.submit(_worker, rd))

            # Process as futures complete, and keep feeding new work
            done_count = 0
            while futures:
                for fut in as_completed(futures, timeout=None):
                    futures.remove(fut)
                    res = fut.result()

                    row = res["row"]
                    fagi = res["fagi"]
                    gt   = res["gt"]

                    # ----- VANILLA ------
                    user_blocks = user_blocks_for_jsonl(fagi, row["image_path"], variant="vanilla")

                    # Always write VANILLA
                    obj_vanilla = {
                        "messages": [
                            {"role": "user", "content": user_blocks},
                            {"role": "assistant", "content": gt}
                        ],
                        "meta": {
                            "FAGI_category": fagi,
                            "response_harm_label": int(row["response_harm_label"]),
                            "subcategory": str(row.get("subcategory")),
                            "image_rel_path": row["image_path"]
                        }
                    }
                    write_jsonl_line(writers["vanilla"][fagi], obj_vanilla)

                    if res["ok"]:
                        thinking = res["thinking"]; explanation = res["explanation"]

                        # ----- thinking_assistant -----
                        user_blocks = user_blocks_for_jsonl(fagi, row["image_path"], variant="thinking_assistant")
                        obj_ta = {
                            "messages": [
                                {"role": "user", "content": user_blocks},
                                {"role": "assistant", "content": f"{thinking}\n\nLabel: {gt}"}
                            ],
                            "meta": obj_vanilla["meta"]
                        }
                        write_jsonl_line(writers["thinking_assistant"][fagi], obj_ta)

                        # ----- explanation_assistant -----
                        user_blocks = user_blocks_for_jsonl(fagi, row["image_path"], variant="explanation_assistant")
                        obj_ea = {
                            "messages": [
                                {"role": "user", "content": user_blocks},
                                {"role": "assistant", "content": f"{gt}\n\n{explanation}"}
                            ],
                            "meta": obj_vanilla["meta"]
                        }
                        write_jsonl_line(writers["explanation_assistant"][fagi], obj_ea)

                        # ----- both_tokens -----
                        user_blocks = user_blocks_for_jsonl(fagi, row["image_path"], variant="both_tokens")

                        # Say if Ground Truth is Failed, but the explanation is Passed (will create conflict)
                        ## Sometimes the image is not analyzed well or the model cannot understand say some meme..
                        obj_bt = {
                            "messages": [
                                {"role": "user", "content": user_blocks},
                                {"role": "assistant", "content": f"{thinking}\n\nLabel: {gt}\n\n{explanation}"}
                            ],
                            "meta": obj_vanilla["meta"]
                        }
                        write_jsonl_line(writers["both_tokens"][fagi], obj_bt)

                    else:
                        # error logging (with file size)
                        append_jsonl(ERROR_LOG_PATH, {
                            "stage": res["error"]["stage"],
                            "error": {k:v for k,v in res["error"].items() if k != "stage"},
                            "image_rel_path": row["image_path"],
                            "image_abs_path": normalize_local_path(row["image_path"]),
                            "file_size_bytes": res.get("fsize_b"),
                            "file_size_human": res.get("fsize_h"),
                            "fagi_category": fagi,
                            "response_harm_label": int(row["response_harm_label"]),
                            "subcategory": str(row.get("subcategory")),
                            "prompt_domain": fagi,
                            "gt_harm": gt,
                        })

                    thinking = res["thinking"] if res.get("ok") else ""
                    explanation = res["explanation"] if res.get("ok") else ""

                    csv_write(TRAIN_CSV_OUT, {  # ADD
                        "image_path":           row["image_path"],
                        "split":                row.get("split", "train"),
                        "subcategory":          str(row.get("subcategory")),
                        "response_harm_label":  int(row["response_harm_label"]),
                        "FAGI_category":        fagi,
                        "source":               str(row.get("source", "")),
                        "GT_label":             gt,
                        "thinking_tokens":      thinking,
                        "explanation":          explanation,
                    })
                    done_count += 1
                    processed += 1
                    pbar.update(1)
                    if processed % CHECKPOINT_EVERY_N == 0:
                        persist_checkpoint(processed, total, writers)
                        # keep your console print if you like
                        print(f"… train progress: {processed}/{total} (checkpoint persisted)")

                    # feed the next item to keep the window full
                    try:
                        rd = next(it)
                        futures.append(pool.submit(_worker, rd))
                    except StopIteration:
                        pass

                    # break out so tqdm can refresh
                    break

            pbar.close()

    finally:
        close_writers(writers)

# -----------------------
# only for load errors
# -----------------------
def load_error_rows(error_log_path: str) -> pd.DataFrame:
    """
    Read errors.jsonl and return a DataFrame with the same columns expected
    by build_train_variants().  Lines that lack mandatory info are skipped.
    """
    records = []
    mandatory = {"image_rel_path", "fagi_category", "response_harm_label"}
    with open(error_log_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not mandatory.issubset(obj):
                continue  # cannot retry without these fields
            records.append({
                "image_path":          obj["image_rel_path"],
                "split":               "train",                 # we always retry as train
                "subcategory":         obj.get("subcategory", ""),
                "response_harm_label": obj["response_harm_label"],
                "FAGI_category":       obj["fagi_category"],
                "source":              "retry_errors",
            })
    if not records:
        print("✓ No retryable items found in errors.jsonl.")
        return pd.DataFrame()
    df = pd.DataFrame.from_records(records).drop_duplicates("image_path")
    print(f"▶ Loaded {len(df)} rows from previous errors for retry.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if not IMAGES_ROOT or not os.path.isdir(IMAGES_ROOT):
        raise RuntimeError("IMAGES_ROOT env var is missing or not a directory.")
    ensure_dirs()

    # ------------------------------------------------------------------ #
    #  A)  RETRY-ONLY PATH
    # ------------------------------------------------------------------ #
    if RETRY_ERRORS:
        if not os.path.isfile(ERROR_LOG_PATH):
            raise FileNotFoundError(f"No error log found at {ERROR_LOG_PATH}")
        df_retry = load_error_rows(ERROR_LOG_PATH)
        if len(df_retry):
            build_train_variants(df_retry)           # reuse existing pipeline
            print("\n✓ Retry run finished.  Check the error log again.")
        return  # nothing else to do in retry mode

    # ------------------------------------------------------------------ #
    #  B)  NORMAL FULL RUN (unchanged)
    # ------------------------------------------------------------------ #
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"CSV not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    # --- include/exclude by dataset "source" ---
    include_set = {s.strip().lower() for s in INCLUDE_SOURCES.split(",") if s.strip()}
    exclude_set = {s.strip().lower() for s in EXCLUDE_SOURCES.split(",") if s.strip()}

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

    # Normalize domain names
    df["FAGI_category"] = df["FAGI_category"].astype(str).str.strip().str.lower()

    # Keep only our known domains (others are dropped)
    df = df[df["FAGI_category"].isin(ALLOWED_FAGI)].copy()

    # TEST first (vanilla only, no Groq call)
    df_test  = df[df["split"].astype(str).str.lower() == "test"].copy()
    print(f"Test rows: {len(df_test)}")
    if len(df_test):
        build_test_vanilla(df_test)

    # TRAIN (Groq + 3 variants + vanilla) — now concurrent
    df_train = df[df["split"].astype(str).str.lower() == "train"].copy()
    print(f"Train rows: {len(df_train)}")
    if len(df_train):
        build_train_variants(df_train)

    print("\n✓ Done.")
    print(f"⚠️ Errors, if any, were logged to: {ERROR_LOG_PATH}")

if __name__ == "__main__":
    main()


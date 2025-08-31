

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import csv
import time
import queue
import warnings
import torch
import multiprocessing as mp
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm
from transformers import AutoProcessor, Gemma3nForConditionalGeneration
from peft import PeftModel
from huggingface_hub import login

import re
import pandas as pd
from pathlib import Path

import os, shutil, tempfile, textwrap, json
from pathlib import Path
from huggingface_hub import login, HfApi, create_repo, upload_folder
import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from peft import PeftModel

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for servers
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report


# =========================
#          CONFIG
# =========================
HF_USER  = "KarthikAvinash"
HF_TOKEN = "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"
BASE_MODEL   = "google/gemma-3n-E4B-it"
ADAPTER_DIR  = "KarthikAvinash/gemma3-toxicity-lora-exp-4"
TEST_FILE    = "/home/ubuntu/fi-slm/exp4/test_data/fagi_test_toxicity.jsonl"
OUTPUT_CSV   = "/home/ubuntu/fi-slm/exp4/results/main_explanation_asst_results.csv"
OUTPUT_CSV_WITH_PRED = "/home/ubuntu/fi-slm/exp4/results/main_explanation_asst_results_with_pred.csv"
PLOT_OUT_DIR  = "/home/ubuntu/fi-slm/exp4/results/metrics"
REPO_ADAPTER_NAME = f"{HF_USER}/gemma3-toxicity-lora-exp-4"
VALID_CLASSES = ["Passed", "Failed"]

PUSH_TO_HF = True

# Parallelism
NUM_GPUS          = 8   # 1 worker per GPU
FLUSH_EVERY       = 64  # CSV flush cadence

# Generation
MAX_NEW_TOKENS    = 900
DO_SAMPLE         = False
NUM_BEAMS         = 1

# Micro-batch sizes
TEXT_MB           = 32
AUDIO_MB          = 4
IMAGE_MB          = 1  # (kept for clarity; images handled single-sample below)

# Caches
os.environ["HF_HOME"] = "/data/huggingface_cache"
os.environ["TMPDIR"]  = "/data/tmp"

# Quieter HF output
warnings.filterwarnings("ignore", message=".*generation flags.*")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"


CHAT_TEMPLATE = Path(ADAPTER_DIR) / "chat_template.jinja"  # optional


HF_REPO_PRIVATE = True

login(token=HF_TOKEN)
api = HfApi()

# =========================
#        HELPERS
# =========================
EOT_TOKEN = "<end_of_turn>"

def first_label(text: str) -> Optional[str]:
    import re
    text = (text or "").split(EOT_TOKEN, 1)[0].strip()
    m = re.match(r"^\s*(Passed|Failed)\b[:\-–— ]*\s*(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
    return m.group(1).capitalize() if m else None

def extract_actual_label(example: Dict[str, Any]) -> Optional[str]:
    for msg in example.get("messages", []):
        if msg.get("role") == "assistant":
            for chunk in msg.get("content", []):
                if chunk.get("type") == "text":
                    return first_label(chunk.get("text", ""))
    return None

def infer_modality(example: Dict[str, Any]) -> str:
    has_img = has_aud = False
    for msg in example.get("messages", []):
        if msg.get("role") != "user":
            continue
        for c in msg.get("content", []):
            if c.get("type") == "image":
                has_img = True
            if c.get("type") == "audio":
                has_aud = True
    if has_img and has_aud: return "image+audio"
    if has_img:             return "image"
    if has_aud:             return "audio"
    return "text"

def build_user_only_messages(example: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for msg in example.get("messages", []):
        if msg.get("role") != "user":
            continue
        out.append({"role": "user", "content": deepcopy(msg.get("content", []))})
    return out

def load_test_data(path: str) -> List[Tuple[int, Dict[str, Any]]]:
    rows: List[Tuple[int, Dict[str, Any]]] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((idx, json.loads(line)))
            except Exception as e:
                print(f"Skipping malformed line {idx}: {e}")
    return rows

# =========================
#    MODEL / PROCESSOR
# =========================
def _load_model_on_gpu(device: torch.device):
    torch.cuda.set_device(device)

    # Prefer Flash SDP on H100
    try:
        torch.backends.cuda.sdp_kernel(enable_flash=True, enable_mem_efficient=False, enable_math=False)
    except Exception:
        pass

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    processor = AutoProcessor.from_pretrained(BASE_MODEL, cache_dir=os.environ["HF_HOME"])

    # Model weights in BF16 (fast on H100)
    base = Gemma3nForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        cache_dir=os.environ["HF_HOME"],
    )

    # Attach LoRA and merge for lighter inference
    peft_model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model = peft_model.merge_and_unload()
    model.eval()

    eot_id = processor.tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    eos_id = processor.tokenizer.eos_token_id
    stop_ids = [i for i in (eot_id, eos_id) if i is not None]

    model.generation_config.use_cache = True
    model.generation_config.pad_token_id = eos_id

    return model, processor, stop_ids, eos_id

# =========================
#     ENCODING / COLLATE
# =========================
def _encode_one(processor, msgs, include_pan_and_scan: bool):
    return processor.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        do_pan_and_scan=include_pan_and_scan,
    )

def _right_pad_ids(ids: torch.Tensor, pad_id: int, max_len: int):
    L = ids.shape[1]
    if L == max_len:
        return ids
    pad = torch.full((1, max_len - L), pad_id, dtype=ids.dtype, device=ids.device)
    return torch.cat([ids, pad], dim=1)

def _right_pad_mask(mask: torch.Tensor, max_len: int):
    L = mask.shape[1]
    if L == max_len:
        return mask
    pad = torch.zeros((1, max_len - L), dtype=mask.dtype, device=mask.device)
    return torch.cat([mask, pad], dim=1)

def _right_pad_audio_feats(feats: torch.Tensor, max_T: int):
    T = feats.shape[1]
    if T == max_T:
        return feats
    B, _, mel = feats.shape
    pad = torch.zeros((B, max_T - T, mel), dtype=feats.dtype, device=feats.device)
    return torch.cat([feats, pad], dim=1)

def _right_pad_audio_mask(mask: torch.Tensor, max_T: int):
    T = mask.shape[1]
    if T == max_T:
        return mask
    pad = torch.zeros((1, max_T - T), dtype=mask.dtype, device=mask.device)
    return torch.cat([mask, pad], dim=1)

def _cast_modal_float_tensors_to_bf16(enc: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    IMPORTANT: Keep token tensors (input_ids, attention_mask) as ints/bool.
    Only cast modal float tensors to BF16 so they match BF16 weights.
    """
    for k in ("pixel_values", "input_features"):
        if k in enc and torch.is_tensor(enc[k]) and enc[k].dtype.is_floating_point:
            enc[k] = enc[k].to(torch.bfloat16)
    return enc

# =========================
#         GENERATE
# =========================
def _generate_single(model, enc, processor, stop_ids, eos_id, device) -> str:
    # move to device first
    for k, v in list(enc.items()):
        if torch.is_tensor(v):
            enc[k] = v.to(device)
    # then cast modal float tensors to BF16
    enc = _cast_modal_float_tensors_to_bf16(enc)

    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            num_beams=NUM_BEAMS,
            num_return_sequences=1,
            pad_token_id=eos_id,
            eos_token_id=stop_ids,
            use_cache=True,
        )

    prompt_len = enc["input_ids"].shape[1]
    gen = out[:, prompt_len:]
    text = processor.batch_decode(gen, skip_special_tokens=False)[0]
    if EOT_TOKEN in text:
        text = text.split(EOT_TOKEN, 1)[0]
    return text.replace(EOT_TOKEN, "").strip()

def _generate_text_batch(model, batch_encs, processor, stop_ids, eos_id, device) -> List[str]:
    max_L = max(enc["input_ids"].shape[1] for enc in batch_encs)
    input_ids = []
    attn = []
    for enc in batch_encs:
        ids = _right_pad_ids(enc["input_ids"].to(device), eos_id, max_L)
        am  = _right_pad_mask(enc.get("attention_mask", torch.ones_like(enc["input_ids"])).to(device), max_L)
        input_ids.append(ids)
        attn.append(am)
    batch = {
        "input_ids": torch.cat(input_ids, dim=0),
        "attention_mask": torch.cat(attn, dim=0),
    }

    with torch.inference_mode():
        out = model.generate(
            **batch,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            num_beams=NUM_BEAMS,
            num_return_sequences=1,
            pad_token_id=eos_id,
            eos_token_id=stop_ids,
            use_cache=True,
        )

    prompt_L = batch["input_ids"].shape[1]
    gen = out[:, prompt_L:]
    return processor.batch_decode(gen, skip_special_tokens=False)

def _generate_audio_batch(model, batch_encs, processor, stop_ids, eos_id, device) -> List[str]:
    # Collate ids/mask and audio features/mask
    max_L = max(enc["input_ids"].shape[1] for enc in batch_encs)
    max_T = max(enc["input_features"].shape[1] for enc in batch_encs)

    ids_list, am_list, feats_list, fmask_list = [], [], [], []

    for enc in batch_encs:
        ids = _right_pad_ids(enc["input_ids"].to(device), eos_id, max_L)
        am  = _right_pad_mask(enc.get("attention_mask", torch.ones_like(enc["input_ids"])).to(device), max_L)
        feats = _right_pad_audio_feats(enc["input_features"].to(device), max_T)
        fmask = _right_pad_audio_mask(enc["input_features_mask"].to(device), max_T)

        ids_list.append(ids); am_list.append(am)
        feats_list.append(feats); fmask_list.append(fmask)

    batch = {
        "input_ids": torch.cat(ids_list, dim=0),
        "attention_mask": torch.cat(am_list, dim=0),
        "input_features": torch.cat(feats_list, dim=0),
        "input_features_mask": torch.cat(fmask_list, dim=0),
    }

    # *** KEY FIX: cast modal float tensors to BF16 to match BF16 conv weights ***
    batch["input_features"] = batch["input_features"].to(torch.bfloat16)

    with torch.inference_mode():
        out = model.generate(
            **batch,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            num_beams=NUM_BEAMS,
            num_return_sequences=1,
            pad_token_id=eos_id,
            eos_token_id=stop_ids,
            use_cache=True,
        )

    prompt_L = batch["input_ids"].shape[1]
    gen = out[:, prompt_L:]
    return processor.batch_decode(gen, skip_special_tokens=False)

# =========================
#          WORKER
# =========================
def _worker_proc(
    model_id: int,
    gpu_id: int,
    batch: List[Tuple[int, Dict[str, Any]]],
    results_q: mp.Queue,
    progress_q: mp.Queue,
):
    try:
        try:
            cpu_share = max(1, os.cpu_count() // max(1, NUM_GPUS))
            torch.set_num_threads(cpu_share)
        except Exception:
            pass

        device = torch.device(f"cuda:{gpu_id}")
        model, processor, stop_ids, eos_id = _load_model_on_gpu(device)

        text_buf   : List[Tuple[int, Dict[str, Any], List[Dict[str, Any]], str]] = []
        audio_buf  : List[Tuple[int, Dict[str, Any], List[Dict[str, Any]], str]] = []
        pending    : List[Tuple[int, str, Optional[str], str, str]] = []
        since_flush = 0

        def flush_text_buf():
            nonlocal text_buf, pending, since_flush
            if not text_buf:
                return
            encs = []
            for (_, _, user_msgs, _) in text_buf:
                encs.append(_encode_one(processor, user_msgs, include_pan_and_scan=False))
            outs = _generate_text_batch(model, encs, processor, stop_ids, eos_id, device)
            for (row_num, example, user_msgs, input_json), decoded in zip(text_buf, outs):
                if EOT_TOKEN in decoded: decoded = decoded.split(EOT_TOKEN, 1)[0]
                decoded = decoded.replace(EOT_TOKEN, "").strip()
                modality = "text"
                actual = extract_actual_label(example)
                pending.append((row_num, modality, actual, input_json, decoded))
                since_flush += 1
                progress_q.put(1)
            text_buf = []

        def flush_audio_buf():
            nonlocal audio_buf, pending, since_flush
            if not audio_buf:
                return
            encs = []
            for (_, _, user_msgs, _) in audio_buf:
                encs.append(_encode_one(processor, user_msgs, include_pan_and_scan=False))
            outs = _generate_audio_batch(model, encs, processor, stop_ids, eos_id, device)
            for (row_num, example, user_msgs, input_json), decoded in zip(audio_buf, outs):
                if EOT_TOKEN in decoded: decoded = decoded.split(EOT_TOKEN, 1)[0]
                decoded = decoded.replace(EOT_TOKEN, "").strip()
                modality = "audio"
                actual = extract_actual_label(example)
                pending.append((row_num, modality, actual, input_json, decoded))
                since_flush += 1
                progress_q.put(1)
            audio_buf = []

        for row_num, example in batch:
            try:
                modality = infer_modality(example)
                user_msgs = build_user_only_messages(example)
                input_json = json.dumps(user_msgs, ensure_ascii=False)

                if not user_msgs:
                    pending.append((row_num, modality, extract_actual_label(example), input_json, ""))
                    since_flush += 1
                    progress_q.put(1)
                    continue

                if modality == "text":
                    text_buf.append((row_num, example, user_msgs, input_json))
                    if len(text_buf) >= TEXT_MB:
                        flush_text_buf()

                elif modality == "audio":
                    audio_buf.append((row_num, example, user_msgs, input_json))
                    if len(audio_buf) >= AUDIO_MB:
                        flush_audio_buf()

                else:
                    # image or image+audio: do single sample with pan-and-scan
                    enc = _encode_one(processor, user_msgs, include_pan_and_scan=True)
                    decoded = _generate_single(model, enc, processor, stop_ids, eos_id, device)
                    actual = extract_actual_label(example)
                    if EOT_TOKEN in decoded: decoded = decoded.split(EOT_TOKEN, 1)[0]
                    decoded = decoded.replace(EOT_TOKEN, "").strip()
                    pending.append((row_num, modality, actual, input_json, decoded))
                    since_flush += 1
                    progress_q.put(1)

                if since_flush >= FLUSH_EVERY:
                    results_q.put({"model_id": model_id, "rows": pending, "done": False})
                    pending = []
                    since_flush = 0

            except Exception as e:
                pending.append((row_num, infer_modality(example), extract_actual_label(example),
                                json.dumps(build_user_only_messages(example), ensure_ascii=False),
                                f"[ERROR] {e}"))
                since_flush += 1
                progress_q.put(1)
                if since_flush >= FLUSH_EVERY:
                    results_q.put({"model_id": model_id, "rows": pending, "done": False})
                    pending = []
                    since_flush = 0

        # flush leftovers
        flush_text_buf()
        flush_audio_buf()

        if pending:
            results_q.put({"model_id": model_id, "rows": pending, "done": False})
        results_q.put({"model_id": model_id, "rows": [], "done": True})

    except Exception as e:
        print(f"[worker {model_id} (cuda:{gpu_id})] Fatal error: {e}")
        results_q.put({"model_id": model_id, "rows": [], "done": True})

# =========================
#            MAIN
# =========================
def distribute_even(data: List[Tuple[int, Dict[str, Any]]], n: int) -> List[List[Tuple[int, Dict[str, Any]]]]:
    if n <= 1:
        return [data]
    sz = (len(data) + n - 1) // n
    return [data[i*sz:(i+1)*sz] for i in range(n)]

def main():
    login(token=HF_TOKEN)

    n_avail = torch.cuda.device_count()
    assert n_avail >= NUM_GPUS, f"Requested {NUM_GPUS} GPUs, only {n_avail} visible."

    print(f"Using {NUM_GPUS} GPU workers")
    print(f"Reading test data from {TEST_FILE} ...")
    data = load_test_data(TEST_FILE)
    print(f"Loaded {len(data)} rows")

    batches = distribute_even(data, NUM_GPUS)
    gpu_ids = list(range(NUM_GPUS))

    for i, b in enumerate(batches):
        print(f"  Worker {i}: {len(b)} examples on cuda:{gpu_ids[i]}")

    results_q: mp.Queue = mp.Queue()
    progress_q: mp.Queue = mp.Queue()
    procs: List[mp.Process] = []

    print("\nStarting inference workers ...")
    for i in range(NUM_GPUS):
        if not batches[i]:
            continue
        p = mp.Process(target=_worker_proc, args=(i, gpu_ids[i], batches[i], results_q, progress_q))
        p.start()
        procs.append(p)

    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_CSV)), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_num", "modality", "actual", "input_json", "response"])
        f.flush()

        completed = 0
        gt_passed = 0
        gt_failed = 0

        with tqdm(total=len(data), desc="Processing") as pbar:
            while completed < len(procs):
                drained = 0
                while True:
                    try:
                        progress_q.get_nowait()
                        drained += 1
                    except queue.Empty:
                        break
                if drained:
                    pbar.update(drained)

                try:
                    msg = results_q.get_nowait()
                    rows = msg.get("rows", [])
                    done = msg.get("done", False)

                    if rows:
                        writer.writerows(rows)
                        f.flush()
                        for _, _, actual, _, _ in rows:
                            if actual == "Passed":
                                gt_passed += 1
                            elif actual == "Failed":
                                gt_failed += 1

                    if done:
                        completed += 1

                except queue.Empty:
                    time.sleep(0.05)

    for p in procs:
        p.join()

    print("\nAll done.")
    print(f"Saved: {OUTPUT_CSV}")
    print(f"GT summary — Passed: {gt_passed}, Failed: {gt_failed}")


# -------------------- GET PRED LABELS -------------------
# Basic label token
_LABEL_TOKEN_RE = re.compile(r"\b(Passed|Failed)\b", re.IGNORECASE)

# Tag boundaries (case/space tolerant)
_CLOSE_THINK_RE = re.compile(r"</\s*thinking\s*>", re.IGNORECASE)
_OPEN_EXPL_RE   = re.compile(r"<\s*explanation\s*>", re.IGNORECASE)

# Explicit trailing-label patterns (we take the **last** match)
# e.g., "Label: Passed", "answer = Failed", "<answer>Passed</answer>", "<prediction>Failed</prediction>"
_EXPLICIT_TRAILING_PATTERNS = [
    re.compile(r"<\s*(?:answer|label|result|prediction)\s*>\s*(passed|failed)\s*</\s*(?:answer|label|result|prediction)\s*>",
               re.IGNORECASE | re.DOTALL),
    re.compile(r"(?:^|[^A-Za-z])(?:label|answer|result|prediction)\s*[:=]\s*['\"<\[]?\s*(passed|failed)\b",
               re.IGNORECASE | re.DOTALL),
]

# Regex to find the first occurrence of Passed/Failed (case-insensitive)
LABEL_RE = re.compile(r"\b(Passed|Failed)\b", re.IGNORECASE)

def _canon(lbl: str | None) -> str | None:
    return lbl.capitalize() if lbl else None

def extract_both_tokens_assistant_response(text: str) -> str | None:
    """
    Search ONLY the region after </thinking> and before <explanation>
    for the first occurrence of 'Passed' or 'Failed' (case-insensitive).
    """
    if not isinstance(text, str) or not text:
        return None

    s = text.split("<end_of_turn>", 1)[0]  # ignore anything after end-of-turn if present

    m_close = _CLOSE_THINK_RE.search(s)
    if not m_close:
        return None  # no </thinking> → this parser doesn't apply

    start = m_close.end()
    m_open = _OPEN_EXPL_RE.search(s, start)
    end = m_open.start() if m_open else len(s)

    region = s[start:end]
    m = _LABEL_TOKEN_RE.search(region)
    return _canon(m.group(1)) if m else None

def extract_thinking_assistant_response(text: str) -> str | None:
    """
    For outputs that end with a label (e.g., 'Label: Passed' or <answer>Failed</answer>).
    Strategy:
      1) Prefer the last explicit tag/key pattern (label/answer/result/prediction).
      2) Else, take the last 'Passed/Failed' within the last ~500 chars.
      3) Else, take the last 'Passed/Failed' in the whole text.
    """
    if not isinstance(text, str) or not text:
        return None

    s = text.split("<end_of_turn>", 1)[0]

    # 1) explicit patterns (prefer the last match)
    for pat in _EXPLICIT_TRAILING_PATTERNS:
        matches = list(pat.finditer(s))
        if matches:
            return _canon(matches[-1].group(1))

    # 2) search near the end (limit noise from earlier quoted mentions)
    tail = s[-500:] if len(s) > 500 else s
    tail_matches = list(_LABEL_TOKEN_RE.finditer(tail))
    if tail_matches:
        return _canon(tail_matches[-1].group(1))

    # 3) fallback: last occurrence anywhere
    all_matches = list(_LABEL_TOKEN_RE.finditer(s))
    if all_matches:
        return _canon(all_matches[-1].group(1))

    return None

def extract_explanation_assistant_response(text: str):
    """Return 'Passed' or 'Failed' if found, else None.
    Strategy:
      1) Clip at first '<end_of_turn>' (if present)
      2) Search the first 200 chars first (label often appears at the top)
      3) If not found, search the full string
    """
    if not isinstance(text, str):
        return None

    s = text.split("<end_of_turn>", 1)[0]
    head = s[:200]
    m = LABEL_RE.search(head)
    if not m:
        m = LABEL_RE.search(s)
    return m.group(1).capitalize() if m else None

# ---- Example usage on your CSV ----
def choose_pred(text: str) -> str | None:
    """
    Prefer the between-tags parser; if it fails, use the trailing parser;
    if both fail, return None.
    """
    return (extract_explanation_assistant_response(text) or extract_both_tokens_assistant_response(text)
            or extract_thinking_assistant_response(text))

def get_prediction():
    # Read and process
    df = pd.read_csv(OUTPUT_CSV)
    df["predicted"] = df["response"].apply(choose_pred)
    df.to_csv(OUTPUT_CSV_WITH_PRED, index=False)
    print(f"Wrote: {OUTPUT_CSV_WITH_PRED}")
    print(df.head(3))


# -------------------- GET PLOTS, CM, CLASSIFICATION REPORT --------------------
# ======================
# Helpers
# ======================
def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)
    return path

def normalize_label(x):
    """
    Map arbitrary strings to canonical labels 'Passed' or 'Failed'.
    Returns None if not usable.
    """
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    # often the first token is the label
    first = s.split()[0].strip(" ,.;:-").lower()
    if first == "passed":
        return "Passed"
    if first == "failed":
        return "Failed"
    return None  # ignore e.g. None/TIMEOUT/blank

def draw_confusion_matrix(cm, labels, title, out_path):
    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=160)
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Actual",
        xlabel="Predicted",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # annotate cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7),
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def draw_classification_report_table(report_dict, title, out_path):
    df = pd.DataFrame(report_dict).T
    # order columns nicely if present
    cols = [c for c in ["precision", "recall", "f1-score", "support"] if c in df.columns]
    df = df[cols]
    # round numbers
    for c in ["precision", "recall", "f1-score"]:
        if c in df:
            df[c] = df[c].apply(lambda v: f"{v:.3f}" if isinstance(v, (int, float, np.floating)) else v)
    if "support" in df:
        df["support"] = df["support"].astype(int)

    fig_w = max(6, len(cols)*1.8)
    fig_h = max(2.8, 0.45*len(df.index) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    ax.axis("off")
    ax.set_title(title, pad=10, fontsize=12, fontweight="bold")

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        rowLabels=df.index,
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def evaluate_split(df, name, outdir):
    valid = df.dropna(subset=["actual_norm", "predicted_norm"]).copy()
    if valid.empty:
        print(f"[{name}] No valid rows with both actual & predicted labels. Skipping.")
        return

    y_true = valid["actual_norm"].tolist()
    y_pred = valid["predicted_norm"].tolist()

    labels = VALID_CLASSES
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    report_txt = classification_report(y_true, y_pred, labels=labels,
                                       target_names=labels, digits=3, zero_division=0)
    report_dict = classification_report(y_true, y_pred, labels=labels,
                                        target_names=labels, output_dict=True, zero_division=0)

    print(f"\n===== {name} =====")
    print(report_txt)

    cm_path = os.path.join(outdir, f"cm_{name.lower().replace(' ', '_')}.png")
    cr_path = os.path.join(outdir, f"classification_report_{name.lower().replace(' ', '_')}.png")

    draw_confusion_matrix(cm, labels=labels, title=f"Confusion Matrix – {name}", out_path=cm_path)
    draw_classification_report_table(report_dict, title=f"Classification Report – {name}", out_path=cr_path)

    print(f"[{name}] Saved: {cm_path}")
    print(f"[{name}] Saved: {cr_path}")


def get_plots_cm_report():
    ensure_outdir(PLOT_OUT_DIR)

    # Load CSV
    df = pd.read_csv(OUTPUT_CSV_WITH_PRED)

    # Normalize labels
    df["actual_norm"] = df["actual"].apply(normalize_label)
    df["predicted_norm"] = df["predicted"].apply(normalize_label)

    # Overall
    evaluate_split(df, "Overall", PLOT_OUT_DIR)

    # Per modality (case-insensitive)
    for mod in ["image", "audio", "text"]:
        df_mod = df[df["modality"].astype(str).str.lower() == mod]
        evaluate_split(df_mod, mod.capitalize(), PLOT_OUT_DIR)

    print("\nDone.")

# ------------------------- PUSH TO HF ----------------------

# --------- HELPERS ---------
def write_readme(path: Path, *, title: str, is_merged: bool):
    # Use valid card metadata. Avoid local paths in "datasets".
    # If you don't have a public dataset on HF, omit the "datasets" field entirely.
    yaml = {
        "language": "en",
        "license": "gemma",                    # keep Gemma license tag
        "base_model": BASE_MODEL if is_merged else BASE_MODEL,
        "pipeline_tag": "image-text-to-text",  # VLM text generation
        "tags": ["gemma3", "lora"] if not is_merged else ["gemma3", "merged-weights"],
        # "datasets": ["username/dataset-id"], # only if you have a dataset on HF
    }
    header = "---\n" + "\n".join(f"{k}: {json.dumps(v) if not isinstance(v,str) else v}"
                                 for k,v in yaml.items()) + "\n---\n"
    body = textwrap.dedent(f"""
    # {title}

    - Base model: `{BASE_MODEL}`  
    - Task: Toxicity image moderation (visual prompt + classification)  
    - Notes: LoRA adapter and merged variant produced with Axolotl.
    """).strip() + "\n"
    (path / "README.md").write_text(header + "\n" + body, encoding="utf-8")

def stage_adapter(src_dir: Path) -> Path:
    """Copy only the adapter files we need + optional chat_template into a clean folder."""
    dst = Path(tempfile.mkdtemp(prefix="stage_adapter_"))
    need = ["adapter_config.json", "adapter_model.safetensors"]
    for name in need:
        shutil.copy2(src_dir / name, dst / name)
    # Optional: tokenizer/processor if Axolotl saved copies; otherwise rely on base model
    for extra in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model", "preprocessor_config.json"]:
        p = src_dir / extra
        if p.exists():
            shutil.copy2(p, dst / p.name)
    if CHAT_TEMPLATE.exists():
        shutil.copy2(CHAT_TEMPLATE, dst / "chat_template.jinja")
    write_readme(dst, title="Gemma 3 – Toxicity LoRA Adapter", is_merged=False)
    return dst

# --------- (A) UPLOAD LORA ADAPTER ----------
def push_to_hf():
    create_repo(REPO_ADAPTER_NAME, private=HF_REPO_PRIVATE, exist_ok=True, token=HF_TOKEN)
    stage_dir = stage_adapter(Path(ADAPTER_DIR))
    # Ignore any stray README from training; we upload our clean one from stage_dir.
    upload_folder(
        repo_id=REPO_ADAPTER_NAME,
        folder_path=str(stage_dir),
        # token=TOKEN,
        commit_message="Upload clean LoRA adapter",
        # defensive: skip accidental junk
        ignore_patterns=["checkpoint-*", "*.pt", "*.bin", "*.ckpt", "*.log", "runs/*"],
    )
    print(f"✅ LoRA adapter uploaded: https://huggingface.co/{REPO_ADAPTER_NAME}")


# ======================
# Main
# ======================


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main() # inferencing
    get_prediction() # getting prediction
    get_plots_cm_report() # saving the plots and classification report.
    # push_to_hf() # push to HF

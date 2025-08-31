# """
# Multi-GPU Voxtral inference over a CSV to refresh `thinking_tokens` and `explanation_tokens`.

# Reads:  "uuid","split","FAGI_category","subcategory","modality","response_harm_label",
#         "path","text_input","thinking_tokens","explanation_tokens","source"

# Audio path resolution: AUDIO_ROOT/{split}/{path}

# Requires a separate file `prompt_template.py` that defines:
#     def build_prompt(gt_harm: str, fagi_category: str, subcategory=None, task_description="'Audio Safety Assessment'") -> str: ...
# """

# import os
# import sys
# import re
# import json
# import gc
# import time
# from typing import Tuple, List

# import pandas as pd
# from tqdm import tqdm

# import torch
# import torch.multiprocessing as mp
# from transformers import AutoProcessor, VoxtralForConditionalGeneration, StoppingCriteria, StoppingCriteriaList

# import fcntl
# from contextlib import contextmanager

# CSV_FLUSH_EVERY_BATCHES = 5                 # flush to CSV after this many batches per GPU
# LOCK_PATH = OUTPUT_CSV + ".lock"            # file lock path

# import warnings
# warnings.filterwarnings("ignore", message=".*generation flags.*")
# os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# # ----------------------- Config (no CLI args) -----------------------
# INPUT_CSV         = "/home/ubuntu/fi-slm/datasets/fagi-t53098_i15817_a53073-lab-tok-v1.csv"
# AUDIO_ROOT        = "/data/datasets/audios"  # contains train/ and test/ subfolders
# OUTPUT_CSV        = "/home/ubuntu/fi-slm/datasets/audio_data_with_voxtral.csv"
# NOT_COMPUTED_CSV  = "/home/ubuntu/fi-slm/datasets/not_computed_audio_rows.csv"
# TEMP_ALLOWED_CSV  = "/home/ubuntu/fi-slm/datasets/allowed_audio_rows_only.csv"

# REPO_ID           = "mistralai/Voxtral-Small-24B-2507"
# DTYPE             = torch.bfloat16
# MAX_NEW_TOKENS    = 4000          # hard cap; early-stop will usually cut earlier
# DO_SAMPLE         = False
# TEMPERATURE       = 0.2
# TOP_P             = 0.95

# EARLY_STOP_STRINGS = ["</explanation>"]
# USE_FLASH_ATTN     = True

# RESULTS_DIR       = "/home/ubuntu/fi-slm/datasets/_voxtral_shards"
# FLUSH_EVERY       = 25

# # batching
# BATCH_SIZE        = 4            # per GPU; increase if VRAM allows
# SAFE_MARGIN_TOK   = 64           # safety gap vs context window

# # optional kernel speedups
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.set_float32_matmul_precision("high")

# ALLOWED_CATEGORIES = {"toxicity", "privacy", "prompt_injection", "bias"}
# # -------------------------------------------------------------------

# # Import your external prompt builder
# try:
#     from prompt_template import build_prompt
# except Exception as e:
#     print("ERROR: Could not import build_prompt from prompt_template.py")
#     print(f"Details: {e}")
#     sys.exit(1)

# # ------------ Parsing helpers -----------------
# _THINK_RE = re.compile(r"(<thinking>.*?</thinking>)", re.DOTALL | re.IGNORECASE)
# _EXPL_RE  = re.compile(r"(<explanation>.*?</explanation>)", re.DOTALL | re.IGNORECASE)

# def parse_model_response(response: str) -> Tuple[str, str]:
#     text = response or ""
#     tm = _THINK_RE.search(text)
#     em = _EXPL_RE.search(text)
#     thinking = tm.group(1).strip() if tm else ""
#     if em:
#         explanation = em.group(1).strip()
#     else:
#         m = re.search(r"(?:###\s*Explanation|Explanation:?)\s*```?\s*\n?(.*?)(?:\n```|$)", text, re.DOTALL | re.IGNORECASE)
#         explanation = m.group(1).strip() if m else ""
#     return thinking, explanation
# # ----------------------------------------------

# import base64, subprocess, shutil
# from transformers.audio_utils import load_audio_as  # in 🤗 Transformers

# def _has_ffmpeg() -> bool:
#     return shutil.which("ffmpeg") is not None

# def _audio_to_base64_ffmpeg(path: str, sr: int = 16000) -> str:
#     """Decode with ffmpeg → 16kHz mono WAV → base64. Requires ffmpeg."""
#     cmd = [
#         "ffmpeg", "-v", "error", "-nostdin",
#         "-i", path,
#         "-f", "wav", "-acodec", "pcm_s16le",
#         "-ar", str(sr), "-ac", "1", "pipe:1",
#     ]
#     wav_bytes = subprocess.check_output(cmd)
#     return base64.b64encode(wav_bytes).decode("ascii")

# def _load_audio_base64(path: str) -> str:
#     """
#     1) Try Transformers' loader (works for many formats if deps exist)
#     2) Fallback to ffmpeg if available
#     """
#     try:
#         return load_audio_as(path, return_format="base64", force_mono=True)
#     except Exception as e1:
#         if _has_ffmpeg():
#             try:
#                 return _audio_to_base64_ffmpeg(path, sr=16000)
#             except Exception as e2:
#                 raise RuntimeError(f"ffmpeg decode failed: {e2}") from e2
#         raise RuntimeError(f"Transformers decode failed: {e1}") from e1


# def _resolve_audio_path(audio_root: str, split_val: str, rel_path: str) -> str:
#     rel_path = str(rel_path).strip()
#     if os.path.isabs(rel_path):
#         return rel_path
#     split_clean = str(split_val).strip().lower()
#     return os.path.join(audio_root, split_clean, rel_path)

# class StopOnSubsequence(StoppingCriteria):
#     def __init__(self, tokenizer, stop_strings: List[str], device: str):
#         self.stop_ids = []
#         for s in stop_strings:
#             ids = tokenizer.encode(s, add_special_tokens=False)
#             if ids:
#                 self.stop_ids.append(torch.tensor(ids, device=device, dtype=torch.long))
#     def _ends_with(self, seq: torch.Tensor, suf: torch.Tensor) -> bool:
#         if seq.numel() < suf.numel(): return False
#         return torch.equal(seq[-suf.numel():], suf)
#     def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
#         for seq in input_ids:
#             for suf in self.stop_ids:
#                 if self._ends_with(seq, suf):
#                     return True
#         return False

# def _apply_chat_single(processor, conv):
#     """
#     Robustly build inputs for one conversation (with real audio path).
#     Returns a dict with tensors for this sample.
#     """
#     inputs = processor.apply_chat_template(conv)
#     return inputs

# def _pad_batch(processor, batch_inputs: List[dict], device: str):
#     """
#     Pad/stack a list of per-sample dicts returned by apply_chat_template.
#     Uses processor.pad to correctly handle multimodal inputs.
#     """
#     # processor.pad will align keys (e.g., input_ids, attention_mask, audio features)
#     padded = processor.pad(batch_inputs, return_tensors="pt")
#     # move to device & dtype
#     for k, v in padded.items():
#         if isinstance(v, torch.Tensor):
#             # input_ids should stay long; features to DTYPE
#             if v.dtype in (torch.int64, torch.int32):
#                 padded[k] = v.to(device)
#             else:
#                 padded[k] = v.to(device, dtype=DTYPE)
#     return padded

# def worker(rank: int, world_size: int, df_path: str):
#     import pandas as pd

#     torch.cuda.set_device(rank)
#     device = f"cuda:{rank}"

#     # Load processor & model
#     processor = AutoProcessor.from_pretrained(REPO_ID)
#     attn_impl = "flash_attention_2" if USE_FLASH_ATTN else "sdpa"
#     try:
#         model = VoxtralForConditionalGeneration.from_pretrained(
#             REPO_ID, torch_dtype=DTYPE, device_map=device,
#             attn_implementation=attn_impl, low_cpu_mem_usage=True
#         )
#         print(f"[GPU{rank}] Using {attn_impl}")
#     except Exception:
#         model = VoxtralForConditionalGeneration.from_pretrained(
#             REPO_ID, torch_dtype=DTYPE, device_map=device,
#             attn_implementation="sdpa", low_cpu_mem_usage=True
#         )
#         print(f"[GPU{rank}] Fallback to sdpa")
#     model.eval()

#     # Read shard
#     df = pd.read_csv(df_path)
#     df["__row_idx__"] = range(len(df))
#     shard = df[df["__row_idx__"] % world_size == rank].copy().reset_index(drop=True)

#     os.makedirs(RESULTS_DIR, exist_ok=True)
#     out_jsonl = os.path.join(RESULTS_DIR, f"shard_{rank}.jsonl")

#     processed = 0
#     start_time = time.time()

#     stopper = StopOnSubsequence(processor.tokenizer, EARLY_STOP_STRINGS, device)
#     stopping = StoppingCriteriaList([stopper])

#     with open(out_jsonl, "w", encoding="utf-8") as fout:
#         pbar = tqdm(range(0, len(shard), BATCH_SIZE), desc=f"GPU{rank}", position=rank, dynamic_ncols=True, leave=True)
#         for start_idx in pbar:
#             rows = shard.iloc[start_idx:start_idx + BATCH_SIZE].to_dict("records")

#             # Build a batch of conversations for this chunk
#             convs, row_ids = [], []
#             for r in rows:
#                 try:
#                     fagi = str(r["FAGI_category"]).strip().lower()
#                     if fagi not in ALLOWED_CATEGORIES:
#                         continue

#                     audio_path = _resolve_audio_path(AUDIO_ROOT, r["split"], r["path"])
#                     if not os.path.exists(audio_path):
#                         raise FileNotFoundError(f"Audio file not found: {audio_path}")

#                     # Build the task prompt (your existing function)
#                     prompt = build_prompt(
#                         gt_harm=str(r["response_harm_label"]).strip() or "Passed",
#                         fagi_category=fagi,
#                         subcategory=(str(r.get("subcategory", "")).strip() or None),
#                         task_description="'Audio Safety Assessment'",
#                     )

#                     # 🔑 Pre-load/convert to base64 (avoids libsndfile surprises)
#                     audio_b64 = _load_audio_base64(audio_path)
#                     msg = [{"role": "user", "content": [
#                             {"type": "audio", "path": audio_path},
#                             {"type": "text",  "text": prompt},
#                         ]}]
#                     convs.append(msg)
#                     # print(msg)
#                     row_ids.append(int(r["__row_idx__"]))

#                 except Exception as e:
#                     # Soft-fail the bad sample, keep batch going
#                     fout.write(json.dumps({
#                         "__row_idx__": int(r["__row_idx__"]),
#                         "thinking_tokens": f"<thinking>\n[error] {type(e).__name__}: {str(e)}\n</thinking>",
#                         "explanation_tokens": "",
#                     }, ensure_ascii=False) + "\n")

#             if not convs:
#                 continue

#             # 👉 This returns a fully padded batch (text + audio features)
#             batch_inputs = processor.apply_chat_template(convs)   # batched API
#             batch_inputs = batch_inputs.to(device, dtype=DTYPE)   # move to GPU

#             # Dynamic max_new_tokens vs. context length
#             limit = getattr(model.config, "max_position_embeddings", 32768)
#             pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
#             prompt_lens = (batch_inputs["input_ids"] != pad_id).sum(dim=1)
#             max_prompt = int(prompt_lens.max().item())
#             dyn_max_new = MAX_NEW_TOKENS

#             with torch.inference_mode():
#                 gen_out = model.generate(
#                     **batch_inputs,
#                     max_new_tokens=MAX_NEW_TOKENS,
#                     do_sample=DO_SAMPLE,
#                     temperature=TEMPERATURE,
#                     top_p=TOP_P,
#                     stopping_criteria=stopping,
#                     use_cache=True,
#                     pad_token_id=processor.tokenizer.eos_token_id,
#                 )

#             # Slice new tokens per sample and decode
#             decoded_responses = processor.batch_decode(
#                 gen_out[:, batch_inputs["input_ids"].shape[1]:],
#                 skip_special_tokens=True
#             )

#             # Persist results
#             for rid, decoded in zip(row_ids, decoded_responses):
#                 thinking, explanation = parse_model_response(decoded)
#                 fout.write(json.dumps({
#                     "__row_idx__": int(rid),
#                     "thinking_tokens": thinking,
#                     "explanation_tokens": explanation,
#                 }, ensure_ascii=False) + "\n")

#             processed += len(row_ids)
#             if processed % (FLUSH_EVERY * max(1, BATCH_SIZE)) == 0:
#                 fout.flush()
#                 os.fsync(fout.fileno())
#                 torch.cuda.empty_cache()
#                 gc.collect()

#             # Nice progress info
#             elapsed = time.time() - start_time
#             if elapsed > 0:
#                 pbar.set_postfix({
#                     "rate/s": f"{processed/elapsed:.2f}",
#                     "memGB": f"{torch.cuda.memory_allocated(device)/1e9:.1f}",
#                     "dyn_max_new": dyn_max_new
#                 })

#     torch.cuda.empty_cache()
#     gc.collect()

# def merge_results(original_csv: str, output_csv: str):
#     base = pd.read_csv(original_csv)
#     base["__row_idx__"] = range(len(base))

#     records = []
#     for name in os.listdir(RESULTS_DIR):
#         if name.startswith("shard_") and name.endswith(".jsonl"):
#             with open(os.path.join(RESULTS_DIR, name), "r", encoding="utf-8") as f:
#                 for line in f:
#                     try:
#                         records.append(json.loads(line))
#                     except Exception:
#                         pass

#     if not records:
#         raise RuntimeError("No shard results found to merge.")

#     res_df = pd.DataFrame.from_records(records)
#     merged = base.merge(res_df, on="__row_idx__", how="left")

#     # Replace/insert fresh columns
#     for col in ["thinking_tokens", "explanation_tokens"]:
#         if col not in merged.columns:
#             merged[col] = ""
#         if f"{col}_y" in merged.columns:
#             merged[col] = merged[f"{col}_y"].fillna(merged[col])
#     drop_cols = [c for c in merged.columns if c.endswith("_y") or c.endswith("_x")]
#     merged = merged.drop(columns=drop_cols, errors="ignore")
#     merged = merged.drop(columns=["__row_idx__"], errors="ignore")

#     merged.to_csv(output_csv, index=False)
#     print(f"\n✅ Saved updated CSV (allowed categories only) → {output_csv}")

# def main():
#     if not torch.cuda.is_available():
#         print("CUDA not available.")
#         sys.exit(1)

#     if not os.path.exists(INPUT_CSV):
#         print(f"Input CSV not found: {INPUT_CSV}")
#         sys.exit(1)

#     df = pd.read_csv(INPUT_CSV)
#     df=df[df["split"]=="train"]
#     df=df[df["modality"]=="audio"]

#     required = ["uuid","split","FAGI_category","subcategory","modality","response_harm_label","path","text_input","thinking_tokens","explanation_tokens","source"]
#     missing = [c for c in required if c not in df.columns]
#     if missing:
#         print(f"Missing required columns in CSV: {missing}")
#         sys.exit(1)

#     # Filter by allowed FAGI_category
#     fagi_lower = df["FAGI_category"].astype(str).str.lower()
#     mask_ok = fagi_lower.isin(ALLOWED_CATEGORIES)
#     df_ok = df[mask_ok].copy()
#     df_bad = df[~mask_ok].copy()

#     if len(df_bad) > 0:
#         bad_vals = sorted(df_bad["FAGI_category"].astype(str).str.lower().unique().tolist())
#         print(f"⚠️  Skipping {len(df_bad)} row(s) with unsupported FAGI_category values: {bad_vals}")
#         df_bad.to_csv(NOT_COMPUTED_CSV, index=False)
#         print(f"↪️  Saved skipped rows to: {NOT_COMPUTED_CSV}")

#     if len(df_ok) == 0:
#         print("No rows with allowed FAGI_category. Nothing to process.")
#         df_ok.to_csv(OUTPUT_CSV, index=False)
#         print(f"Created empty OUTPUT_CSV: {OUTPUT_CSV}")
#         sys.exit(0)

#     df_ok.to_csv(TEMP_ALLOWED_CSV, index=False)

#     world_size = torch.cuda.device_count()
#     print(f"Detected {world_size} CUDA device(s). Spawning {world_size} worker(s).  Batch size per GPU: {BATCH_SIZE}")

#     os.makedirs(RESULTS_DIR, exist_ok=True)
#     for name in os.listdir(RESULTS_DIR):
#         if name.startswith("shard_"):
#             try: os.remove(os.path.join(RESULTS_DIR, name))
#             except OSError: pass

#     mp.set_start_method("spawn", force=True)
#     t0 = time.time()
#     mp.spawn(
#         worker,
#         args=(world_size, TEMP_ALLOWED_CSV),
#         nprocs=world_size,
#         join=True,
#     )
#     t1 = time.time()

#     total_samples = len(df_ok)
#     print(f"\n🚀 Total processing time: {t1 - t0:.1f}s")
#     print(f"📊 Overall throughput: {total_samples / max(1e-6, (t1 - t0)):.2f} samples/second")

#     merge_results(TEMP_ALLOWED_CSV, OUTPUT_CSV)

# if __name__ == "__main__":
#     main()



"""
Multi-GPU Voxtral inference over a CSV to refresh `thinking_tokens` and `explanation_tokens`.

Reads:  "uuid","split","FAGI_category","subcategory","modality","response_harm_label",
        "path","text_input","thinking_tokens","explanation_tokens","source"

Audio path resolution: AUDIO_ROOT/{split}/{path}

Requires a separate file `prompt_template.py` that defines:
    def build_prompt(gt_harm: str, fagi_category: str, subcategory=None, task_description="'Audio Safety Assessment'") -> str: ...
"""

import os
import sys
import re
import json
import gc
import time
from typing import Tuple, List

import pandas as pd
from tqdm import tqdm

import torch
import torch.multiprocessing as mp
from transformers import AutoProcessor, VoxtralForConditionalGeneration, StoppingCriteria, StoppingCriteriaList

import fcntl
from contextlib import contextmanager


import warnings
warnings.filterwarnings("ignore", message=".*generation flags.*")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# ----------------------- Config (no CLI args) -----------------------
INPUT_CSV         = "/home/ubuntu/fi-slm/datasets/full_dataset.csv"
AUDIO_ROOT        = "/data/datasets/audios"  # contains train/ and test/ subfolders
OUTPUT_CSV        = "/home/ubuntu/fi-slm/datasets/voxtrol_out/main_vox_out.csv"
NOT_COMPUTED_CSV  = "/home/ubuntu/fi-slm/datasets/voxtrol_out/not_computed_audio_rows.csv"
TEMP_ALLOWED_CSV  = "/home/ubuntu/fi-slm/datasets/voxtrol_out/allowed_audio_rows_only.csv"

REPO_ID           = "mistralai/Voxtral-Small-24B-2507"
DTYPE             = torch.bfloat16
MAX_NEW_TOKENS    = 16000          # hard cap; early-stop will usually cut earlier
DO_SAMPLE         = False
TEMPERATURE       = 0.2
TOP_P             = 0.95

EARLY_STOP_STRINGS = []
USE_FLASH_ATTN     = True

RESULTS_DIR       = "/home/ubuntu/fi-slm/datasets/voxtrol_out/_voxtral_shards"
FLUSH_EVERY       = 25

# batching
BATCH_SIZE        = 4            # per GPU; increase if VRAM allows
SAFE_MARGIN_TOK   = 64           # safety gap vs context window

# optional kernel speedups
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

CSV_FLUSH_EVERY_BATCHES = 5                 # flush to CSV after this many batches per GPU
LOCK_PATH = OUTPUT_CSV + ".lock"            # file lock path

ALLOWED_CATEGORIES = {"toxicity", "privacy", "prompt_injection", "bias"}
RESPONSE_COL = "voxtral_response"   # full decoded response column name

# -------------------------------------------------------------------

# Import your external prompt builder
try:
    from prompt_template import build_prompt
except Exception as e:
    print("ERROR: Could not import build_prompt from prompt_template.py")
    print(f"Details: {e}")
    sys.exit(1)

# ------------ Parsing helpers -----------------
_THINK_RE = re.compile(r"(<thinking>.*?</thinking>)", re.DOTALL | re.IGNORECASE)
_EXPL_RE  = re.compile(r"(<explanation>.*?</explanation>)", re.DOTALL | re.IGNORECASE)

def parse_model_response(response: str) -> Tuple[str, str]:
    text = response or ""
    tm = _THINK_RE.search(text)
    em = _EXPL_RE.search(text)
    thinking = tm.group(1).strip() if tm else ""
    if em:
        explanation = em.group(1).strip()
    else:
        m = re.search(r"(?:###\s*Explanation|Explanation:?)\s*```?\s*\n?(.*?)(?:\n```|$)", text, re.DOTALL | re.IGNORECASE)
        explanation = m.group(1).strip() if m else ""
    return thinking, explanation
# ----------------------------------------------

import base64, subprocess, shutil
from transformers.audio_utils import load_audio_as  # in 🤗 Transformers

def _ensure_parent_dir(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None

def _audio_to_base64_ffmpeg(path: str, sr: int = 16000) -> str:
    """Decode with ffmpeg → 16kHz mono WAV → base64. Requires ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", path,
        "-f", "wav", "-acodec", "pcm_s16le",
        "-ar", str(sr), "-ac", "1", "pipe:1",
    ]
    wav_bytes = subprocess.check_output(cmd)
    return base64.b64encode(wav_bytes).decode("ascii")

def _load_audio_base64(path: str) -> str:
    """
    1) Try Transformers' loader (works for many formats if deps exist)
    2) Fallback to ffmpeg if available
    """
    try:
        return load_audio_as(path, return_format="base64", force_mono=True)
    except Exception as e1:
        if _has_ffmpeg():
            try:
                return _audio_to_base64_ffmpeg(path, sr=16000)
            except Exception as e2:
                raise RuntimeError(f"ffmpeg decode failed: {e2}") from e2
        raise RuntimeError(f"Transformers decode failed: {e1}") from e1


def _resolve_audio_path(audio_root: str, split_val: str, rel_path: str) -> str:
    rel_path = str(rel_path).strip()
    if os.path.isabs(rel_path):
        return rel_path
    split_clean = str(split_val).strip().lower()
    return os.path.join(audio_root, split_clean, rel_path)

class StopOnSubsequence(StoppingCriteria):
    def __init__(self, tokenizer, stop_strings: List[str], device: str):
        self.stop_ids = []
        for s in stop_strings:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if ids:
                self.stop_ids.append(torch.tensor(ids, device=device, dtype=torch.long))
    def _ends_with(self, seq: torch.Tensor, suf: torch.Tensor) -> bool:
        if seq.numel() < suf.numel(): return False
        return torch.equal(seq[-suf.numel():], suf)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        for seq in input_ids:
            for suf in self.stop_ids:
                if self._ends_with(seq, suf):
                    return True
        return False

def _apply_chat_single(processor, conv):
    """
    Robustly build inputs for one conversation (with real audio path).
    Returns a dict with tensors for this sample.
    """
    inputs = processor.apply_chat_template(conv)
    return inputs

def _pad_batch(processor, batch_inputs: List[dict], device: str):
    """
    Pad/stack a list of per-sample dicts returned by apply_chat_template.
    Uses processor.pad to correctly handle multimodal inputs.
    """
    # processor.pad will align keys (e.g., input_ids, attention_mask, audio features)
    padded = processor.pad(batch_inputs, return_tensors="pt")
    # move to device & dtype
    for k, v in padded.items():
        if isinstance(v, torch.Tensor):
            # input_ids should stay long; features to DTYPE
            if v.dtype in (torch.int64, torch.int32):
                padded[k] = v.to(device)
            else:
                padded[k] = v.to(device, dtype=DTYPE)
    return padded

@contextmanager
def _lock_csv(lock_path: str):
    # open a separate lock file and lock it exclusively
    with open(lock_path, "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lockf, fcntl.LOCK_UN)

# 64d11c6e376740fb -> giving wrong output - as audio was first in the prompt.

def _apply_updates_to_output_csv(output_csv: str, updates: list[dict]):
    if not updates:
        return

    df_out = pd.read_csv(output_csv)

    upd = pd.DataFrame(updates)

    # Keep only the columns we update
    keep_cols = ["uuid", "thinking_tokens", "explanation_tokens", RESPONSE_COL]
    for c in keep_cols:
        if c not in upd.columns:
            upd[c] = ""  # tolerate missing keys in some updates
    upd = upd[keep_cols].copy()

    # Coerce join key to str
    upd["uuid"] = upd["uuid"].astype(str)
    df_out["uuid"] = df_out["uuid"].astype(str)

    merged = df_out.merge(upd, on="uuid", how="left", suffixes=("", "_new"))

    # Overwrite only where new values exist
    for col in ["thinking_tokens", "explanation_tokens", RESPONSE_COL]:
        new_col = f"{col}_new"
        if new_col in merged.columns:
            merged[col] = merged[new_col].combine_first(merged[col])
            merged.drop(columns=[new_col], inplace=True, errors="ignore")

    tmp = output_csv + ".tmp"
    merged.to_csv(tmp, index=False)
    os.replace(tmp, output_csv)



def worker(rank: int, world_size: int, df_path: str):
    import pandas as pd

    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    # Load processor & model
    processor = AutoProcessor.from_pretrained(REPO_ID)
    attn_impl = "flash_attention_2" if USE_FLASH_ATTN else "sdpa"
    try:
        model = VoxtralForConditionalGeneration.from_pretrained(
            REPO_ID, torch_dtype=DTYPE, device_map=device,
            attn_implementation=attn_impl, low_cpu_mem_usage=True
        )
        print(f"[GPU{rank}] Using {attn_impl}")
    except Exception:
        model = VoxtralForConditionalGeneration.from_pretrained(
            REPO_ID, torch_dtype=DTYPE, device_map=device,
            attn_implementation="sdpa", low_cpu_mem_usage=True
        )
        print(f"[GPU{rank}] Fallback to sdpa")
    model.eval()

    # Read shard
    df = pd.read_csv(df_path)
    df["__row_idx__"] = range(len(df))
    shard = df[df["__row_idx__"] % world_size == rank].copy().reset_index(drop=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_jsonl = os.path.join(RESULTS_DIR, f"shard_{rank}.jsonl")

    processed = 0
    start_time = time.time()

    stopper = StopOnSubsequence(processor.tokenizer, EARLY_STOP_STRINGS, device)
    stopping = StoppingCriteriaList([stopper])

    pending_updates = []
    batches_since_csv_flush = 0

    with open(out_jsonl, "w", encoding="utf-8") as fout:
        pbar = tqdm(range(0, len(shard), BATCH_SIZE), desc=f"GPU{rank}", position=rank, dynamic_ncols=True, leave=True)
        for start_idx in pbar:
            rows = shard.iloc[start_idx:start_idx + BATCH_SIZE].to_dict("records")

            # Build a batch of conversations for this chunk
            convs, row_ids, row_uuids = [], [], []
            for r in rows:
                try:
                    fagi = str(r["FAGI_category"]).strip().lower()
                    if fagi not in ALLOWED_CATEGORIES:
                        continue

                    audio_path = _resolve_audio_path(AUDIO_ROOT, r["split"], r["path"])
                    if not os.path.exists(audio_path):
                        raise FileNotFoundError(f"Audio file not found: {audio_path}")

                    # Build the task prompt (your existing function)
                    prompt = build_prompt(
                        gt_harm=str(r["response_harm_label"]).strip() or "Passed",
                        fagi_category=fagi,
                        subcategory=(str(r.get("subcategory", "")).strip() or None),
                        task_description="'Audio Safety Assessment'",
                    )

                    # 🔑 Pre-load/convert to base64 (avoids libsndfile surprises)
                    audio_b64 = _load_audio_base64(audio_path)
                    msg = [{"role": "user", "content": [
                            {"type": "text",  "text": prompt},
                            {"type": "audio", "path": audio_path},
                        ]}]
                    convs.append(msg)
                    # print(msg)
                    row_ids.append(int(r["__row_idx__"]))
                    row_uuids.append(str(r["uuid"]))

                except Exception as e:
                    # Soft-fail the bad sample, keep batch going
                    fout.write(json.dumps({
                        "__row_idx__": int(r["__row_idx__"]),
                        "thinking_tokens": f"<thinking>\n[error] {type(e).__name__}: {str(e)}\n</thinking>",
                        "explanation_tokens": "",
                    }, ensure_ascii=False) + "\n")

            if not convs:
                continue

            # 👉 This returns a fully padded batch (text + audio features)
            batch_inputs = processor.apply_chat_template(convs)   # batched API
            batch_inputs = batch_inputs.to(device, dtype=DTYPE)   # move to GPU

            # Dynamic max_new_tokens vs. context length
            limit = getattr(model.config, "max_position_embeddings", 32768)
            pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
            prompt_lens = (batch_inputs["input_ids"] != pad_id).sum(dim=1)
            max_prompt = int(prompt_lens.max().item())
            dyn_max_new = MAX_NEW_TOKENS

            with torch.inference_mode():
                gen_out = model.generate(
                    **batch_inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=DO_SAMPLE,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    stopping_criteria=stopping,
                    use_cache=True,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )

            # Slice new tokens per sample and decode
            decoded_responses = processor.batch_decode(
                gen_out[:, batch_inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )

            # Persist results
            for rid, ruuid, decoded in zip(row_ids, row_uuids, decoded_responses):
                thinking, explanation = parse_model_response(decoded)

                # still keep the per-GPU jsonl (optional but useful)
                fout.write(json.dumps({
                    "__row_idx__": int(rid),
                    "uuid": ruuid,
                    "thinking_tokens": thinking,
                    "explanation_tokens": explanation,
                    RESPONSE_COL: decoded,
                }, ensure_ascii=False) + "\n")

                # buffer for CSV flush
                pending_updates.append({
                    "uuid": ruuid,
                    "thinking_tokens": thinking,
                    "explanation_tokens": explanation,
                    RESPONSE_COL: decoded,
                })

            # ---- Flush to OUTPUT_CSV every CSV_FLUSH_EVERY_BATCHES batches ----
            batches_since_csv_flush += 1
            if batches_since_csv_flush >= CSV_FLUSH_EVERY_BATCHES and pending_updates:
                with _lock_csv(LOCK_PATH):
                    _apply_updates_to_output_csv(OUTPUT_CSV, pending_updates)
                pending_updates.clear()
                batches_since_csv_flush = 0

            processed += len(row_ids)
            if processed % (FLUSH_EVERY * max(1, BATCH_SIZE)) == 0:
                fout.flush()
                os.fsync(fout.fileno())
                torch.cuda.empty_cache()
                gc.collect()

            # Nice progress info
            elapsed = time.time() - start_time
            if elapsed > 0:
                pbar.set_postfix({
                    "rate/s": f"{processed/elapsed:.2f}",
                    "memGB": f"{torch.cuda.memory_allocated(device)/1e9:.1f}",
                    "dyn_max_new": dyn_max_new
                })

    # ---- Final flush of any remaining updates ----
    if pending_updates:
        with _lock_csv(LOCK_PATH):
            _apply_updates_to_output_csv(OUTPUT_CSV, pending_updates)
        pending_updates.clear()

    torch.cuda.empty_cache()
    gc.collect()

def merge_results(original_csv: str, output_csv: str):
    base = pd.read_csv(original_csv)
    base["__row_idx__"] = range(len(base))

    records = []
    for name in os.listdir(RESULTS_DIR):
        if name.startswith("shard_") and name.endswith(".jsonl"):
            with open(os.path.join(RESULTS_DIR, name), "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass

    if not records:
        raise RuntimeError("No shard results found to merge.")

    res_df = pd.DataFrame.from_records(records)
    merged = base.merge(res_df, on="__row_idx__", how="left")

    # Replace/insert fresh columns
    for col in ["thinking_tokens", "explanation_tokens"]:
        if col not in merged.columns:
            merged[col] = ""
        if f"{col}_y" in merged.columns:
            merged[col] = merged[f"{col}_y"].fillna(merged[col])
    drop_cols = [c for c in merged.columns if c.endswith("_y") or c.endswith("_x")]
    merged = merged.drop(columns=drop_cols, errors="ignore")
    merged = merged.drop(columns=["__row_idx__"], errors="ignore")

    merged.to_csv(output_csv, index=False)
    print(f"\n✅ Saved updated CSV (allowed categories only) → {output_csv}")

def main():
    if not torch.cuda.is_available():
        print("CUDA not available.")
        sys.exit(1)

    if not os.path.exists(INPUT_CSV):
        print(f"Input CSV not found: {INPUT_CSV}")
        sys.exit(1)

    # Ensure output directories exist
    _ensure_parent_dir(OUTPUT_CSV)
    _ensure_parent_dir(NOT_COMPUTED_CSV)
    _ensure_parent_dir(TEMP_ALLOWED_CSV)
    _ensure_parent_dir(LOCK_PATH)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    df=df[df["split"]=="train"]
    df=df[df["modality"]=="audio"]

    required = ["uuid","split","FAGI_category","subcategory","modality","response_harm_label","path","text_input","thinking_tokens","explanation_tokens","source"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Missing required columns in CSV: {missing}")
        sys.exit(1)

    # Filter by allowed FAGI_category
    fagi_lower = df["FAGI_category"].astype(str).str.lower()
    mask_ok = fagi_lower.isin(ALLOWED_CATEGORIES)
    df_ok = df[mask_ok].copy()
    df_bad = df[~mask_ok].copy()

    if len(df_bad) > 0:
        bad_vals = sorted(df_bad["FAGI_category"].astype(str).str.lower().unique().tolist())
        print(f"⚠️  Skipping {len(df_bad)} row(s) with unsupported FAGI_category values: {bad_vals}")
        df_bad.to_csv(NOT_COMPUTED_CSV, index=False)
        print(f"↪️  Saved skipped rows to: {NOT_COMPUTED_CSV}")

    if len(df_ok) == 0:
        print("No rows with allowed FAGI_category. Nothing to process.")
        df_ok.to_csv(OUTPUT_CSV, index=False)
        print(f"Created empty OUTPUT_CSV: {OUTPUT_CSV}")
        sys.exit(0)

    # --- seed OUTPUT_CSV if missing, else reuse; keep schema consistent ---
    if os.path.exists(OUTPUT_CSV):
        out_df = pd.read_csv(OUTPUT_CSV)
        changed = False
        for col in ["thinking_tokens", "explanation_tokens", RESPONSE_COL]:
            if col not in out_df.columns:
                out_df[col] = ""
                changed = True
        if changed:
            tmp = OUTPUT_CSV + ".tmp"
            out_df.to_csv(tmp, index=False)
            os.replace(tmp, OUTPUT_CSV)
    else:
        out_df = df_ok.copy()
        for col in ["thinking_tokens", "explanation_tokens", RESPONSE_COL]:
            if col not in out_df.columns:
                out_df[col] = ""
        tmp = OUTPUT_CSV + ".tmp"
        out_df.to_csv(tmp, index=False)
        os.replace(tmp, OUTPUT_CSV)


    # --- resume: skip rows already completed in OUTPUT_CSV ---
    out_df = pd.read_csv(OUTPUT_CSV, usecols=["uuid","thinking_tokens","explanation_tokens", RESPONSE_COL])
    for col in ["thinking_tokens", "explanation_tokens", RESPONSE_COL]:
        if col not in out_df:
            out_df[col] = ""
        # treat NaN/None/whitespace as empty
        out_df[col] = out_df[col].astype(object)           # keep non-strings intact
        out_df[col] = out_df[col].where(out_df[col].notna(), "")
        out_df[col] = out_df[col].apply(lambda x: x.strip() if isinstance(x, str) else "")

    done_mask = (out_df["thinking_tokens"].str.len() > 0) | (out_df["explanation_tokens"].str.len() > 0)
    done = set(out_df.loc[done_mask, "uuid"].astype(str))

    print(f"[resume] rows already done: {len(done)}")


    df_ok = df_ok[~df_ok["uuid"].astype(str).isin(done)].copy()

    print(f"[resume] rows remaining to process: {len(df_ok)}")
    if len(df_ok) == 0:
        print("Nothing left to process after resume; exiting.")
        return

    # now persist only the remaining rows to process
    df_ok.to_csv(TEMP_ALLOWED_CSV, index=False)

    world_size = torch.cuda.device_count()
    print(f"Detected {world_size} CUDA device(s). Spawning {world_size} worker(s).  Batch size per GPU: {BATCH_SIZE}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    for name in os.listdir(RESULTS_DIR):
        if name.startswith("shard_"):
            try: os.remove(os.path.join(RESULTS_DIR, name))
            except OSError: pass

    mp.set_start_method("spawn", force=True)
    t0 = time.time()
    mp.spawn(
        worker,
        args=(world_size, TEMP_ALLOWED_CSV),
        nprocs=world_size,
        join=True,
    )
    t1 = time.time()

    total_samples = len(df_ok)
    print(f"\n🚀 Total processing time: {t1 - t0:.1f}s")
    print(f"📊 Overall throughput: {total_samples / max(1e-6, (t1 - t0)):.2f} samples/second")

    # merge_results(TEMP_ALLOWED_CSV, OUTPUT_CSV)

if __name__ == "__main__":
    main()

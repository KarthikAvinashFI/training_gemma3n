## screen name - vox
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
from typing import Tuple

import pandas as pd
from tqdm import tqdm

import torch
import torch.multiprocessing as mp
from transformers import AutoProcessor, VoxtralForConditionalGeneration

import warnings
# Suppress transformers warnings about generation flags
warnings.filterwarnings("ignore", message=".*generation flags.*")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# ----------------------- Config (no CLI args) -----------------------
INPUT_CSV   = "/home/ubuntu/fi-slm/datasets/fagi-a53098-lab-tok-v1.csv"   # set to your CSV
AUDIO_ROOT  = "/data/datasets/audios"                                     # base dir that contains train/ and test/ subfolders
OUTPUT_CSV  = "/home/ubuntu/fi-slm/datasets/audio_data_with_voxtral.csv"                                   # final CSV (only allowed rows)
NOT_COMPUTED_CSV = "/home/ubuntu/fi-slm/datasets/not_computed_audio_rows.csv"                              # rows skipped due to invalid FAGI_category
TEMP_ALLOWED_CSV = "/home/ubuntu/fi-slm/datasets/allowed_audio_rows_only.csv"                              # temp filtered CSV used for processing

REPO_ID          = "mistralai/Voxtral-Small-24B-2507"
DTYPE            = torch.bfloat16
MAX_NEW_TOKENS   = 2000
DO_SAMPLE        = False
TEMPERATURE      = 0.2
TOP_P            = 0.95

EARLY_STOP_STRINGS = ["</explanation>"]
USE_FLASH_ATTN = True

RESPONSE_COL = "voxtral_response"

RESULTS_DIR      = "/home/ubuntu/fi-slm/datasets/_voxtral_shards"    # temp per-GPU results
FLUSH_EVERY      = 25

ALLOWED_CATEGORIES = {"toxicity", "privacy", "prompt_injection", "bias"}
# -------------------------------------------------------------------

# Import your external prompt builder (must exist alongside this script)
try:
    from prompt_template import build_prompt
except Exception as e:
    print("ERROR: Could not import build_prompt from prompt_template.py")
    print("Make sure a file named 'prompt_template.py' is available and defines build_prompt(...).")
    print(f"Details: {e}")
    sys.exit(1)

# ------------ Parsing helpers (keep in this script) -----------------
_THINK_RE = re.compile(r"(<thinking>.*?</thinking>)", re.DOTALL | re.IGNORECASE)
_EXPL_RE  = re.compile(r"(<explanation>.*?</explanation>)", re.DOTALL | re.IGNORECASE)

from transformers import StoppingCriteria, StoppingCriteriaList

class StopOnSubsequence(StoppingCriteria):
    def __init__(self, tokenizer, stop_strings: list[str], device: str):
        self.device = device
        # Encode each stop string to token IDs once
        self.stop_ids = []
        for s in stop_strings:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if ids:
                self.stop_ids.append(torch.tensor(ids, device=device, dtype=torch.long))

    def _ends_with(self, seq: torch.Tensor, suffix: torch.Tensor) -> bool:
        if seq.numel() < suffix.numel():
            return False
        return torch.equal(seq[-suffix.numel():], suffix)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # Check each sequence in the batch
        for seq in input_ids:
            for suf in self.stop_ids:
                if self._ends_with(seq, suf):
                    return True
        return False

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
# -------------------------------------------------------------------

def _resolve_audio_path(audio_root: str, split_val: str, rel_path: str) -> str:
    """
    Build AUDIO_ROOT/{split}/{path}. If `rel_path` is absolute, return it as-is.
    """
    rel_path = str(rel_path).strip()
    if os.path.isabs(rel_path):
        return rel_path
    split_clean = str(split_val).strip().lower()
    return os.path.join(audio_root, split_clean, rel_path)

def worker(rank: int, world_size: int, df_path: str):
    import gc, os, json, torch
    from tqdm import tqdm
    import pandas as pd
    from transformers import AutoProcessor, VoxtralForConditionalGeneration

    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    attn_impl = "flash_attention_2" if USE_FLASH_ATTN else "sdpa"
    processor = AutoProcessor.from_pretrained(REPO_ID)
    try:
        attn_impl = "flash_attention_2" if USE_FLASH_ATTN else "sdpa"
        model = VoxtralForConditionalGeneration.from_pretrained(
            REPO_ID, torch_dtype=DTYPE, device_map=device, attn_implementation=attn_impl, low_cpu_mem_usage=True
        )
        print("using flash attn!!!!!")
    except Exception:
        model = VoxtralForConditionalGeneration.from_pretrained(
            REPO_ID, torch_dtype=DTYPE, device_map=device, attn_implementation="sdpa", low_cpu_mem_usage=True
        )
    model.eval()

    df = pd.read_csv(df_path)
    df["__row_idx__"] = range(len(df))
    shard = df[df["__row_idx__"] % world_size == rank].copy()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_jsonl = os.path.join(RESULTS_DIR, f"shard_{rank}.jsonl")

    processed = 0
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        pbar = tqdm(shard.iterrows(), total=len(shard), desc=f"GPU{rank}", position=rank, dynamic_ncols=True, leave=True)
        for _, row in pbar:
            try:
                row_idx       = int(row["__row_idx__"])
                split_val     = str(row["split"])
                fagi_category = str(row["FAGI_category"])
                subcategory   = row.get("subcategory", None)
                gt_harm       = str(row["response_harm_label"])
                audio_rel     = str(row["path"])

                # Extra guard (should already be filtered, but just in case)
                if fagi_category.strip().lower() not in ALLOWED_CATEGORIES:
                    continue

                audio_path = _resolve_audio_path(AUDIO_ROOT, split_val, audio_rel)
                if not os.path.exists(audio_path):
                    raise FileNotFoundError(f"Audio file not found: {audio_path}")

                prompt = build_prompt(
                    gt_harm=gt_harm.strip() or "Passed",
                    fagi_category=fagi_category.strip().lower(),
                    subcategory=(str(subcategory).strip() if subcategory and str(subcategory).strip() else None),
                    task_description="'Audio Safety Assessment'",
                )

                conversation = [
                    {"role": "user", "content": [
                        {"type": "audio", "path": audio_path},
                        {"type": "text",  "text": prompt},
                    ]}
                ]

                inputs = processor.apply_chat_template(conversation)
                inputs = inputs.to(device, dtype=DTYPE)
                
                stopper = StopOnSubsequence(processor.tokenizer, EARLY_STOP_STRINGS, device)
                stopping = StoppingCriteriaList([stopper])

                with torch.inference_mode():
                    gen_out = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=DO_SAMPLE,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        stopping_criteria = stopping,
                    )

                new_tokens = gen_out[:, inputs.input_ids.shape[1]:]
                decoded = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
                # print("output response: ", decoded)
                thinking, explanation = parse_model_response(decoded)

                fout.write(json.dumps({
                    "__row_idx__": row_idx,
                    "thinking_tokens": thinking,
                    "explanation_tokens": explanation,
                }, ensure_ascii=False) + "\n")

            except Exception as e:
                fout.write(json.dumps({
                    "__row_idx__": int(row["__row_idx__"]),
                    "thinking_tokens": f"<thinking>\n[error] {type(e).__name__}: {str(e)}\n</thinking>",
                    "explanation_tokens": "",
                }, ensure_ascii=False) + "\n")
            finally:
                processed += 1
                if processed % FLUSH_EVERY == 0:
                    fout.flush()
                    os.fsync(fout.fileno())
                    torch.cuda.empty_cache()
                    gc.collect()

    torch.cuda.empty_cache()
    gc.collect()


def merge_results(original_csv: str, output_csv: str):
    """
    `original_csv` here should be the TEMP_ALLOWED_CSV (already filtered to allowed categories).
    We merge fresh columns and write only those rows to OUTPUT_CSV.
    """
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

    df = pd.read_csv(INPUT_CSV)
    required = ["uuid","split","FAGI_category","subcategory","modality","response_harm_label","path","text_input","thinking_tokens","explanation_tokens","source"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Missing required columns in CSV: {missing}")
        sys.exit(1)

    # ---------- Filter by allowed FAGI_category ----------
    fagi_lower = df["FAGI_category"].astype(str).str.lower()
    mask_ok = fagi_lower.isin(ALLOWED_CATEGORIES)
    df_ok = df[mask_ok].copy()
    df_bad = df[~mask_ok].copy()

    if len(df_bad) > 0:
        bad_vals = sorted(df_bad["FAGI_category"].astype(str).str.lower().unique().tolist())
        print(f"⚠️  Skipping {len(df_bad)} row(s) with unsupported FAGI_category values: {bad_vals}")
        # Save not-computed rows
        df_bad.to_csv(NOT_COMPUTED_CSV, index=False)
        print(f"↪️  Saved skipped rows to: {NOT_COMPUTED_CSV}")

    if len(df_ok) == 0:
        print("No rows with allowed FAGI_category. Nothing to process.")
        # If desired, still create an empty OUTPUT_CSV with the same structure as input:
        df_ok.to_csv(OUTPUT_CSV, index=False)
        print(f"Created empty OUTPUT_CSV: {OUTPUT_CSV}")
        sys.exit(0)

    # Persist filtered CSV to process downstream
    df_ok.to_csv(TEMP_ALLOWED_CSV, index=False)

    world_size = torch.cuda.device_count()
    print(f"Detected {world_size} CUDA device(s). Spawning {world_size} worker(s).")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    for name in os.listdir(RESULTS_DIR):
        if name.startswith("shard_"):
            try: os.remove(os.path.join(RESULTS_DIR, name))
            except OSError: pass

    mp.set_start_method("spawn", force=True)
    mp.spawn(
        worker,
        args=(world_size, TEMP_ALLOWED_CSV),
        nprocs=world_size,
        join=True,
    )

    merge_results(TEMP_ALLOWED_CSV, OUTPUT_CSV)

if __name__ == "__main__":
    main()

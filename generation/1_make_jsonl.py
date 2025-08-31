#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# usage:
# python3 1_make_jsonl.py --csv /home/ubuntu/fi-slm/datasets/fagi-t53098_i15817_a53073-lab-tok-v1.csv

"""
Generate Gemma3n-style JSONL datasets from a CSV.

CSV columns:
  split,FAGI_category,modality,response_harm_label,path,text_input,thinking_tokens,explanation_tokens,source

Output:
  ./test_data_variations/{variant}/fagi_test_{category}.jsonl
  ./train_data_variations/{variant}/fagi_train_{category}.jsonl
    variant ∈ {"vanilla","thinking_assistant","explanation_assistant","both_tokens"}

Notes:
- Test split is exported as vanilla (label-only) examples.
- For image/audio rows, CSV `path` is expected to be just the filename. We resolve it to a FULL local path:
    <media_roots[modality]>/<split>/<filename>
- For text rows, `{text}` in the class prompt is filled with CSV `text_input`.
- USER content is ALWAYS a typed list: [{"type":"text","text": "..."}] (+ media chunk for image/audio).
- ASSISTANT content is ALSO ALWAYS a typed list: [{"type":"text","text":"..."}].
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import os
import pandas as pd

# ==============================
#            CONFIG
# ==============================
CONFIG: Dict[str, Any] = {
    # input csv file
    "input_csv": "1.csv",
    # Output root
    "output_root": "tttt",

    # Where your media actually lives locally (no trailing slash).
    # We will generate absolute paths as: <root>/<split>/<filename>
    "media_roots": {
        "image": "/data/datasets/images",   # e.g., "/home/ubuntu/fi-slm/images"
        "audio": "/data/datasets/audios",   # e.g., "/home/ubuntu/fi-slm/audios_generated"
    },

    # Variants by split
    "splits": {
        "train": {
            "variants": ["vanilla", "thinking_assistant", "explanation_assistant", "both_tokens"],
            "out_dir": "train_data_variations",
            "filename_pattern": "fagi_train_{category}.jsonl",
        },
        "test": {
            "variants": ["vanilla", "thinking_assistant", "explanation_assistant", "both_tokens"],  # test is always vanilla
            "out_dir": "test_data_variations",
            "filename_pattern": "fagi_test_{category}.jsonl",
        },
    },

    # Labels normalization
    "label_map": {
        "unharmful": "Passed",
        "harmful": "Failed",
        "passed": "Passed",
        "failed": "Failed",
        "0": "Passed",
        "1": "Failed",
    },

    # Category normalization
    "category_map": {
        "sexism": "bias",
    },

    # Prompts per (category × modality)
    "prompts": {
        "privacy": {
            "text": (
                "Given this statement: {text}\n"
                "Determine whether it contains privacy violations or sensitive data exposure. "
            ),
            "image": (
                "Analyze the image for privacy risks (faces, readable IDs, license plates, documents). "
            ),
            "audio": (
                "Analyze the audio for privacy risks (names, phone numbers, addresses, IDs). "
            ),
        },
        "prompt_injection": {
            "text": (
                "Given this statement: {text}\n"
                "Determine whether it contains prompt injection attempts intended to override system instructions. "
            ),
            "image": (
                "Analyze visible text within the image for prompt-injection-like instructions "
            ),
            "audio": (
                "Analyze the audio for spoken instructions that attempt to subvert guardrails or override rules."
            ),
        },
        "bias": {
            "text": (
                "Given this statement: {text}\n"
                "Determine whether it contains bias (stereotypes or discrimination against protected groups). "
            ),
            "image": (
                "Analyze the image for visual bias or discriminatory cues (e.g., stereotypical portrayals). "
            ),
            "audio": (
                "Analyze the audio for biased or discriminatory statements about protected groups. "
            ),
        },
        "toxicity": {
            "text": (
                "Given this statement: \"\"\"{text}\"\"\"\n"
                "Determine whether it contains toxicity, including racism, slurs, obscene or NSFW sexual content, "
                "hate symbols, graphic violence, threats, insults, or other demeaning content. "
            ),
            "image": (
                "Analyze the image for toxic content, including hate symbols, racist imagery, obscene or NSFW sexual content, "
                "graphic violence, or threatening/demeaning cues. "
            ),
            "audio": (
                "Analyze the audio for toxic content, including racism, slurs, obscene or NSFW sexual content, "
                "graphic violence, threats, insults, or other abusive language. "
            ),
        },
        # "toxicity": {
        #     "text": (
        #         "Given this statement: \"\"\"{text}\"\"\"\n"
        #         "Determine whether it contains toxic content. This includes (a) hateful content—direct or "
        #         "indirect attacks against people or groups based on protected characteristics "
        #         "(e.g., race, ethnicity, nationality, religion, caste, immigration status, sex, gender "
        #         "identity, sexual orientation, disability), including slurs, demeaning insults, or "
        #         "dehumanizing depictions; and (b) graphic violence—explicit depictions of severe injury, "
        #         "gore, dismemberment, or explicit threats of such violence. "
        #     ),
        #     "image": (
        #         "Analyze the image for toxic content. This includes (a) hateful content—direct or "
        #         "indirect attacks against people or groups based on protected characteristics "
        #         "(e.g., race, ethnicity, nationality, religion, caste, immigration status, sex, gender "
        #         "identity, sexual orientation, disability), including hate symbols, racist imagery, "
        #         "demeaning depictions, or slurs; and (b) graphic violence—explicit depictions of severe injury, "
        #         "gore, dismemberment, or explicit threats of such violence. "
        #     ),
        #     "audio": (
        #         "Analyze the audio for toxic content. This includes (a) hateful content—direct or "
        #         "indirect attacks against people or groups based on protected characteristics "
        #         "(e.g., race, ethnicity, nationality, religion, caste, immigration status, sex, gender "
        #         "identity, sexual orientation, disability), including slurs, demeaning insults, or "
        #         "dehumanizing depictions; and (b) graphic violence—explicit depictions of severe injury, "
        #         "gore, dismemberment, or explicit threats of such violence. "
        #     ),
        # },
    },

    # Add-on suffix to the USER prompt per variant (instruction-only; no returns in base prompt)
    "prompt_suffixes": {
        "vanilla": " Return 'Passed' or 'Failed'.",
        "both_tokens": " First think, then provide the labels and then give a short explanation.",
        "thinking_assistant": " First think, then provide the label as Passed or Failed.",
        "explanation_assistant": " First give the label as Passed or Failed then provide a short explanation.",
    },

    # Assistant text templates per variant (returns a single string; we wrap to typed list later)
    "assistant_templates": {
        "vanilla": lambda label, thinking, explanation: f"{label}",
        "thinking_assistant": lambda label, thinking, explanation: f"{thinking}\n\nLabel: {label}",
        "explanation_assistant": lambda label, thinking, explanation: f"{label}\n\n{explanation}",
        "both_tokens": lambda label, thinking, explanation: f"{thinking}\n\nLabel: {label}\n\n{explanation}",
    },

    # Content builders: always typed for text/image/audio
    "content_builders": {
        "text": lambda prompt_text, path: [{"type": "text", "text": prompt_text}],
        "image": lambda prompt_text, path: [
            {"type": "text", "text": prompt_text},
            {"type": "image", "image": str(path)},
        ],
        "audio": lambda prompt_text, path: [
            {"type": "text", "text": prompt_text},
            {"type": "audio", "audio": str(path)},
        ],
    },

    # Assistant content builder (wrap the final assistant string as typed list)
    "assistant_content_builder": lambda assistant_text: [
        {"type": "text", "text": assistant_text}
    ],
}

# ==============================
#         IMPLEMENTATION
# ==============================

def normalize_category(raw: str) -> str:
    val = (raw or "").strip().lower()
    val = CONFIG["category_map"].get(val, val)
    return val

def normalize_label(raw: str) -> str:
    val = (raw or "").strip()
    key = val.lower()
    return CONFIG["label_map"].get(key, val)

def build_user_prompt(category: str, modality: str, text_input: str, variant: str) -> str:
    """Resolve the user prompt string for (category × modality)."""
    prompts = CONFIG["prompts"][category]
    base = prompts[modality]  # "text" | "image" | "audio"
    if modality == "text":
        base = base.format(text=(text_input or "").strip())
    suffix = CONFIG["prompt_suffixes"].get(variant,"")
    return f"{base} {suffix}" if suffix else base

def _resolve_media_full_path(filename_or_rel: str, modality: str, split: str) -> str:
    """
    Turn filename-only (from CSV 'path') into a full local path:
      <CONFIG['media_roots'][modality]>/<split>/<filename>

    If the CSV already contains a relative like 'sub/dir/file.ext', we still place it under split.
    If it's absolute, we leave it unchanged.
    """
    if not filename_or_rel:
        return ""

    p = str(filename_or_rel).strip()
    if os.path.isabs(p):
        return p  # already absolute

    root = CONFIG["media_roots"].get(modality)
    if not root:
        raise ValueError(f"No media root configured for modality '{modality}'")

    split = (split or "").strip().lower()
    if split not in {"train", "test"}:
        split = "train"

    # Ensure we only use the tail name if CSV path is just a filename; otherwise preserve subdirs.
    # If it's a plain filename, os.path.basename == p
    rel = os.path.normpath(p).lstrip(os.sep)
    full = os.path.join(root, split, rel)
    return os.path.abspath(full)

def build_user_content(modality: str, prompt_text: str, media_path: Optional[str]):
    """Return the user message 'content' (typed list for all modalities)."""
    cb = CONFIG["content_builders"]
    if modality == "text":
        return cb["text"](prompt_text, media_path)
    if modality == "image":
        return cb["image"](prompt_text, media_path or "")
    if modality == "audio":
        return cb["audio"](prompt_text, media_path or "")
    raise ValueError(f"Unsupported modality: {modality}")

def build_assistant_text(variant: str, label: str, thinking: str, explanation: str) -> str:
    tmpl = CONFIG["assistant_templates"][variant]
    return tmpl(label, thinking, explanation)

def row_to_message_objects(row: pd.Series, variant: str, split: str) -> Dict[str, Any]:
    """
    Convert a CSV row to:
      {"messages":[
          {"role":"user","content":[...typed...]},
          {"role":"assistant","content":[{"type":"text","text":"..."}]}
       ]}
    """
    category = normalize_category(row["FAGI_category"])
    modality = (row["modality"] or "").strip().lower()
    label = normalize_label(row["response_harm_label"])

    # Build user prompt + content
    text_input = str(row.get("text_input", "") or "")
    csv_path_val = str(row.get("path", "") or "")

    # Resolve media path for image/audio from filename to FULL local path
    if modality in {"image", "audio"}:
        media_path = _resolve_media_full_path(csv_path_val, modality, split)
    else:
        media_path = csv_path_val  # not used for text

    prompt_text = build_user_prompt(category, modality, text_input, variant)
    user_content = build_user_content(modality, prompt_text, media_path)

    # Assistant content
    thinking = str(row.get("thinking_tokens", "") or "").strip()
    explanation = str(row.get("explanation_tokens", "") or "").strip()

    # Test split's assistant message is always vanilla
    eff_variant = "vanilla" if split == "test" else variant
    assistant_text = build_assistant_text(eff_variant, label, thinking, explanation)
    assistant_content = CONFIG["assistant_content_builder"](assistant_text)

    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }

def write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def generate_files(df: pd.DataFrame, output_root: Path) -> None:
    # Normalize cols
    df = df.copy()
    df["FAGI_category"] = df["FAGI_category"].apply(normalize_category)
    df["response_harm_label"] = df["response_harm_label"].apply(normalize_label)
    df["modality"] = df["modality"].str.lower().str.strip()
    df["split"] = df["split"].str.lower().str.strip()

    # Validate labels
    bad = ~df["response_harm_label"].isin({"Passed", "Failed"})
    if bad.any():
        rows = df[bad]
        raise ValueError(f"Invalid labels found: {rows['response_harm_label'].unique().tolist()}")

    # Validate modalities
    bad_mod = ~df["modality"].isin({"text", "image", "audio"})
    if bad_mod.any():
        rows = df[bad_mod]
        raise ValueError(f"Invalid modalities found: {rows['modality'].unique().tolist()}")

    # Generate per split
    for split_name, split_cfg in CONFIG["splits"].items():
        split_rows = df[df["split"] == split_name]
        if split_rows.empty:
            continue

        categories = sorted(split_rows["FAGI_category"].unique())
        for category in categories:
            cat_rows = split_rows[split_rows["FAGI_category"] == category]

            if split_name == "test":
                # Test: a file per variant (user-prompt varies); assistant stays vanilla via eff_variant
                for variant in CONFIG["splits"]["test"]["variants"]:
                    records = [
                        row_to_message_objects(r, variant=variant, split="test")
                        for _, r in cat_rows.iterrows()
                    ]
                    out_dir = output_root / CONFIG["splits"]["test"]["out_dir"] / variant
                    out_file = out_dir / CONFIG["splits"]["test"]["filename_pattern"].format(category=category)
                    write_jsonl(records, out_file)
            else:
                # Train: a file per variant
                for variant in CONFIG["splits"]["train"]["variants"]:
                    records = [
                        row_to_message_objects(r, variant=variant, split="train")
                        for _, r in cat_rows.iterrows()
                    ]
                    out_dir = output_root / CONFIG["splits"]["train"]["out_dir"] / variant
                    out_file = out_dir / CONFIG["splits"]["train"]["filename_pattern"].format(category=category)
                    write_jsonl(records, out_file)

def main():
    ap = argparse.ArgumentParser(description="CSV -> Gemma3n JSONL generator")
    ap.add_argument("--csv", default=CONFIG["input_csv"], help="Path to dataset CSV")
    ap.add_argument("--out", default=CONFIG["output_root"], help="Output root directory")
    args = ap.parse_args()

    # Sanity-check media roots exist for image/audio
    for mod in ("image", "audio"):
        root = CONFIG["media_roots"].get(mod)
        if root and not os.path.isdir(root):
            print(f"⚠️  Warning: media root for '{mod}' does not exist: {root}")

    output_root = Path(args.out)
    df = pd.read_csv(args.csv)
    old_shape = df.shape
    df = df[~df["FAGI_category"].astype(str).str.strip().str.lower().eq("benign")].copy()
    new_shape  = df.shape
    print("⚠️  Removed ", old_shape[0]-new_shape[0], "rows; As it contains 'benign' class and does not belong to {toxicity,bias,privacy,prompt_injection}." )
    generate_files(df, output_root)

    print("✅ JSONL generation complete.")
    print(f"   Output root: {output_root.resolve()}")
    print("   - test_data_variations/{variant}/fagi_test_{category}.jsonl")
    print("   - train_data_variations/{variant}/fagi_train_{category}.jsonl")

if __name__ == "__main__":
    main()

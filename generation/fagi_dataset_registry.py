#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
fagi_dataset_registry.py (no-CLI version, stable-version policy)

Edit CONFIG below, then run:
    python fagi_dataset_registry.py

This script renames CSV datasets with short IDs and updates a manifest,
but ONLY bumps the version when the dataset size (counts) increases for
the same dataset "family" (modalities + flags + sources).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# =========================
#          CONFIG
# =========================
CONFIG = {
    # CSVs to process (edit these)
    "csvs": [
        "/home/ubuntu/fi-slm/datasets/voxtrol_out/main_vox_out.csv"
    ],
    # Registry manifest path
    "manifest": "/home/ubuntu/fi-slm/datasets/datasets.json",
    # Output directory for renamed CSVs.
    # Set to None to place renamed files next to the originals.
    "outdir": "/home/ubuntu/fi-slm/datasets",
    # Dataset id prefix
    "id_prefix": "fagi",
}

# ---------- helpers ----------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".aac", ".ogg", ".m4a"}

MOD_ORDER = ["t", "i", "a"]  # text, image, audio
INV_MOD_MAP = {"t": "text", "i": "image", "a": "audio"}

def infer_modality_row(row: pd.Series) -> str:
    if "modality" in row and pd.notna(row["modality"]):
        return str(row["modality"]).strip().lower()
    for col in ("path", "image_path", "audio_path"):
        if col in row and pd.notna(row[col]):
            ext = os.path.splitext(str(row[col]))[1].lower()
            if ext in IMAGE_EXTS: return "image"
            if ext in AUDIO_EXTS: return "audio"
    return "text"

def map_label(v) -> str:
    if pd.isna(v): return ""
    s = str(v).strip().lower()
    if s in {"passed", "0"}:  return "Passed"
    if s in {"failed", "1"}:  return "Failed"
    return s.capitalize() if s in {"passed", "failed"} else ""

def human_count_segment(n: int) -> str:
    return f"{n//1000}k" if n % 1000 == 0 else str(n)

def compose_mod_segments(counts: Dict[str, int]) -> str:
    segs: List[str] = []
    for abbr in MOD_ORDER:
        mod = INV_MOD_MAP[abbr]
        n = counts.get(mod, 0)
        if n > 0:
            segs.append(f"{abbr}{human_count_segment(n)}")
    return "_".join(segs) if segs else "t0"

def flags_from_dataset(has_labels: bool, has_tokens: bool) -> List[str]:
    flags: List[str] = []
    flags.append("lab" if has_labels else "raw")
    if has_tokens:
        flags.append("tok")
    return flags

def nonempty_strings(series: pd.Series) -> int:
    if series is None:
        return 0
    return int(series.fillna("").astype(str).str.strip().ne("").sum())

@dataclass
class DatasetMeta:
    id: str
    created: str
    modalities: List[str]
    counts: Dict[str, int]
    labels: str
    flags: List[str]
    tokens: bool
    sources: List[str]
    notes: str = ""

# ---------- core analysis ----------

def analyze_csv(csv_path: Path) -> Tuple[Dict[str, int], List[str], bool, bool]:
    df = pd.read_csv(csv_path)

    if "modality" in df.columns:
        mods = df["modality"].fillna("").astype(str).str.lower()
    else:
        mods = df.apply(infer_modality_row, axis=1)

    counts = {
        "text":  int((mods == "text").sum()),
        "image": int((mods == "image").sum()),
        "audio": int((mods == "audio").sum()),
    }
    modalities = [m for m, c in counts.items() if c > 0]

    labels_col = df["response_harm_label"] if "response_harm_label" in df.columns else None
    if labels_col is not None:
        norm = labels_col.apply(map_label)
        labeled_rows = norm.str.len() > 0
        all_valid = norm[labeled_rows].isin(["Passed", "Failed"]).all() if labeled_rows.any() else False
        has_labels = bool(all_valid and labeled_rows.any())
    else:
        has_labels = False

    tt = df["thinking_tokens"] if "thinking_tokens" in df.columns else None
    et = df["explanation_tokens"] if "explanation_tokens" in df.columns else None
    has_tokens = (nonempty_strings(tt) + nonempty_strings(et)) > 0

    return counts, modalities, has_labels, has_tokens

def collect_sources(csv_path: Path) -> List[str]:
    try:
        df = pd.read_csv(csv_path, usecols=["source"])
        srcs = sorted(df["source"].dropna().astype(str).str.strip().unique().tolist())
        return [s for s in srcs if s]
    except Exception:
        return []

# ---------- family & version policy ----------

def family_fingerprint(modalities: List[str], flags: List[str], sources: List[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """
    A canonical, order-insensitive key that defines a dataset family.
    - modalities as a sorted tuple
    - flags as a sorted tuple (e.g., ['lab'] or ['lab','tok'])
    - sources as a sorted tuple
    """
    return (tuple(sorted(modalities)), tuple(sorted(flags)), tuple(sorted(sources)))

def family_of_manifest_entry(meta: dict) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    return family_fingerprint(
        meta.get("modalities", []),
        meta.get("flags", []),
        meta.get("sources", []),
    )

def counts_increase(new_counts: Dict[str, int], old_counts: Dict[str, int]) -> bool:
    """True if any modality count strictly increases."""
    for mod in ("text", "image", "audio"):
        if int(new_counts.get(mod, 0)) > int(old_counts.get(mod, 0)):
            return True
    return False

def counts_equal(a: Dict[str, int], b: Dict[str, int]) -> bool:
    return all(int(a.get(m, 0)) == int(b.get(m, 0)) for m in ("text", "image", "audio"))

def build_id_string(id_prefix: str, counts: Dict[str, int], flags: List[str]) -> str:
    mod_seg = compose_mod_segments(counts)
    flag_seg = ("lab" if "lab" in flags else "raw") + ("-tok" if "tok" in flags else "")
    return f"{id_prefix}-{mod_seg}-{flag_seg}"

def decide_id(manifest: Dict[str, dict],
              id_prefix: str,
              counts: Dict[str, int],
              modalities: List[str],
              flags: List[str],
              sources: List[str]) -> Tuple[str, str, dict | None]:
    """
    Decide the final dataset id to use under the stable policy.

    Returns (decision, id, latest_meta_or_None) where decision in:
      - "reuse": reuse existing latest id (no version change)
      - "bump": bump version for this family (counts increased)
      - "new": first entry for this family (v1)
    """
    fam = family_fingerprint(modalities, flags, sources)

    # Collect existing entries in this family
    family_entries = []
    for key, meta in manifest.items():
        if family_of_manifest_entry(meta) == fam:
            # Extract version number from id suffix -vN
            m = re.search(r"-v(\d+)$", meta.get("id", ""))
            v = int(m.group(1)) if m else 0
            family_entries.append((v, key, meta))
    family_entries.sort(key=lambda x: x[0])  # by version asc

    base_no_version = build_id_string(id_prefix, counts, flags)  # counts included for the id string
    # If no family entries: it's v1
    if not family_entries:
        return "new", f"{base_no_version}-v1", None

    # Latest entry in this family:
    latest_v, latest_key, latest_meta = family_entries[-1]
    latest_counts = latest_meta.get("counts", {"text": 0, "image": 0, "audio": 0})

    if counts_equal(counts, latest_counts):
        # identical counts -> reuse id (do not bump)
        return "reuse", latest_meta["id"], latest_meta

    if counts_increase(counts, latest_counts):
        # counts increased -> bump version
        next_v = latest_v + 1
        return "bump", f"{build_id_string(id_prefix, counts, flags)}-v{next_v}", latest_meta

    # counts decreased -> reuse id, warn
    return "reuse", latest_meta["id"], latest_meta

# ---------- IO helpers ----------

def pick_outdir(preferred: str | None, fallback: Path) -> Path:
    if preferred is None:
        return fallback
    out = Path(preferred).expanduser()
    if str(out.resolve()) == "/":
        print("⚠️  Outdir is '/', read-only on macOS. Falling back to original locations.")
        return fallback
    out.mkdir(parents=True, exist_ok=True)
    if not os.access(out, os.W_OK):
        print(f"⚠️  Outdir not writable: {out} — falling back to original locations.")
        return fallback
    return out

def copy_with_new_name(csv_path: Path, new_id: str, outdir: Path | None) -> Path:
    new_dir = outdir if outdir else csv_path.parent
    new_dir.mkdir(parents=True, exist_ok=True)
    new_path = new_dir / f"{new_id}.csv"
    try:
        shutil.copy2(csv_path, new_path)
    except OSError as e:
        print(f"⚠️  Failed to write to {new_path} ({e}). Using {csv_path.parent} instead.")
        new_path = csv_path.parent / f"{new_id}.csv"
        shutil.copy2(csv_path, new_path)
    return new_path

def update_manifest(manifest_path: Path, updates: Dict[str, DatasetMeta]) -> None:
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    else:
        manifest = {}

    for k, meta in updates.items():
        manifest[k] = {
            "id": meta.id,
            "created": meta.created,
            "modalities": meta.modalities,
            "counts": meta.counts,
            "labels": meta.labels,
            "flags": meta.flags,
            "tokens": meta.tokens,
            "sources": meta.sources,
            "notes": meta.notes,
        }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- main ----------

def main():
    csvs = [Path(p).expanduser().resolve() for p in CONFIG["csvs"]]
    manifest_path = Path(CONFIG["manifest"]).expanduser().resolve()
    id_prefix = CONFIG.get("id_prefix", "fagi")

    # Load existing manifest (if any)
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    else:
        manifest = {}

    # choose global outdir if usable
    global_outdir = None
    outdir_pref = CONFIG.get("outdir", None)
    if outdir_pref is not None:
        out = Path(outdir_pref).expanduser()
        if str(out.resolve()) != "/":
            out.mkdir(parents=True, exist_ok=True)
            if os.access(out, os.W_OK):
                global_outdir = out
            else:
                print(f"⚠️  Outdir not writable: {out} — files will be placed next to originals.")
        else:
            print("⚠️  Outdir is '/', which is read-only. Files will be placed next to originals.")

    updates: Dict[str, DatasetMeta] = {}

    for csv_path in csvs:
        if not csv_path.exists():
            print(f"❌ Missing file: {csv_path}")
            continue

        counts, modalities, has_labels, has_tokens = analyze_csv(csv_path)
        flags = flags_from_dataset(has_labels, has_tokens)
        sources = collect_sources(csv_path)
        labels_str = "Passed/Failed" if has_labels else "—"

        # Decide id under stable policy
        decision, final_id, latest_meta = decide_id(
            manifest=manifest,
            id_prefix=id_prefix,
            counts=counts,
            modalities=modalities,
            flags=flags,
            sources=sources,
        )

        if decision == "reuse":
            # Nothing to copy; just report reuse and skip manifest update (already present)
            print(f"↺ {csv_path.name} → reuse id={final_id} (no version bump; counts not increased)")
            continue

        # For "new" or "bump", copy & add/update in manifest
        chosen_outdir = global_outdir if global_outdir else csv_path.parent
        new_csv_path = copy_with_new_name(csv_path, final_id, chosen_outdir)

        meta = DatasetMeta(
            id=final_id,
            created=str(date.today()),
            modalities=modalities,
            counts=counts,
            labels=labels_str,
            flags=flags,
            tokens=has_tokens,
            sources=sources,
            notes="",
        )
        updates[final_id] = meta
        # also reflect immediately in in-memory manifest so subsequent files can see it
        manifest[final_id] = {
            "id": final_id,
            "created": meta.created,
            "modalities": modalities,
            "counts": counts,
            "labels": labels_str,
            "flags": flags,
            "tokens": has_tokens,
            "sources": sources,
            "notes": "",
        }

        tag = "v1" if decision == "new" else "bumped"
        print(f"✅ {csv_path.name} → {new_csv_path.name}  ({tag}; id={final_id})")

    if updates:
        update_manifest(manifest_path, updates)
        print(f"\n📒 Manifest updated: {manifest_path}")
    else:
        print("\nNothing to update.")

if __name__ == "__main__":
    main()

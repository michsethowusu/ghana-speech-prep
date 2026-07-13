#!/usr/bin/env python3
"""
Demucs background music removal for ghana-speech dataset.

Strategy (efficient):
  - Groups segments by source_file (chapter) — segments are contiguous in the dataset
  - Concatenates all segments from one source_file into full chapter audio
  - Runs Demucs ONCE per chapter (vs once per segment)
  - Slices the clean vocals back at exact sample boundaries
  - Pushes cleaned subset to HuggingFace
  - Fully resumable

Usage:
    # Test on a few samples first
    python demucs_clean_dataset.py --subset Akuapem_Twi_twi --max-samples 50

    # Process all 42 subsets
    python demucs_clean_dataset.py --all

    # Process specific subsets
    python demucs_clean_dataset.py --subsets Ewe_ewe Asante_Twi_twi

    # Push to a different target repo
    python demucs_clean_dataset.py --all --target-repo ghananlpcommunity/ghana-speech-cleaned
"""

import argparse
import gc
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from datasets import Audio, Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi, hf_hub_download

warnings.filterwarnings("ignore", category=UserWarning)

# ═════════════════════════════════════════════════════════════════════════════
SOURCE_REPO   = "ghananlpcommunity/ghana-speech"
SOURCE_REV    = "55b952278689"
TARGET_REPO   = "ghananlpcommunity/ghana-speech"
HF_TOKEN      = os.environ.get("HF_TOKEN", "")

DEMUCS_MODEL  = "htdemucs"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE         = torch.float16 if DEVICE == "cuda" else torch.float32
MAX_SEG_SEC   = 30.0
PROGRESS_DIR  = Path(".demucs_progress")
DATA_DIR      = Path(".data_cache")
# ═════════════════════════════════════════════════════════════════════════════


def init_model():
    from demucs.pretrained import get_model
    print(f"  Loading Demucs '{DEMUCS_MODEL}' on {DEVICE} …", flush=True)
    t0 = time.time()
    model = get_model(DEMUCS_MODEL)
    model.to(DEVICE)
    model.eval()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)
    return model


def demucs_separate(model, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Run Demucs on arbitrary-length audio, return vocals (same length).
    Handles mono→stereo duplication internally.
    """
    from demucs.apply import apply_model

    audio_t = torch.from_numpy(audio).float().to(DEVICE)
    if audio_t.dim() == 1:
        audio_t = audio_t.unsqueeze(0)
    if audio_t.shape[0] == 1:
        audio_t = audio_t.repeat(2, 1)
    audio_t = audio_t.unsqueeze(0)

    model_sr = getattr(model, 'samplerate', 44100)
    if sr != model_sr:
        import torchaudio.functional as AF
        audio_t = AF.resample(audio_t, sr, model_sr)

    with torch.no_grad():
        sources = apply_model(model, audio_t, device=DEVICE, shifts=1,
                              overlap=0.25, split=True)[0]

    vocals = sources[-1].mean(dim=0).unsqueeze(0)

    if sr != model_sr:
        import torchaudio.functional as AF
        vocals = AF.resample(vocals, model_sr, sr)

    out = vocals.squeeze(0).cpu().numpy()

    if len(out) > len(audio):
        out = out[:len(audio)]
    elif len(out) < len(audio):
        out = np.pad(out, (0, len(audio) - len(out)))

    max_val = np.max(np.abs(out))
    if max_val > 0.99:
        out = out / max_val * 0.99

    return out


def process_subset(subset_name: str, model, max_samples: int | None = None,
                   target_repo: str | None = None) -> dict | None:
    """
    Stream one subset, group by source_file, concat → Demucs → slice → push.
    """
    target_repo = target_repo or TARGET_REPO
    print(f"\n{'='*60}")
    print(f"  Subset: {subset_name}")
    print(f"{'='*60}")

    # ── Resume ─────────────────────────────────────────────────────────────
    progress_file = PROGRESS_DIR / f"{subset_name}.json"
    if progress_file.exists():
        with open(progress_file) as f:
            prog = json.load(f)
        done_sources = set(prog.get("done_sources", []))
        cleaned_records = prog.get("cleaned_records", [])
        print(f"  [resume] {len(done_sources)} source_files done, "
              f"{len(cleaned_records)} segments")
    else:
        done_sources = set()
        cleaned_records = []
        prog = {}

    # ── Download parquet files locally, then load ──────────────────────────
    print(f"  Loading {SOURCE_REPO}/{subset_name} @ {SOURCE_REV[:12]}…", flush=True)
    api = HfApi()
    parquet_names = sorted(f for f in api.list_repo_files(
        SOURCE_REPO, repo_type="dataset", revision=SOURCE_REV)
        if f.startswith(f"{subset_name}/") and f.endswith(".parquet"))

    local_dir = DATA_DIR / subset_name
    local_dir.mkdir(parents=True, exist_ok=True)
    local_paths = []
    for pf in parquet_names:
        dl_path = hf_hub_download(
            repo_id=SOURCE_REPO, repo_type="dataset",
            filename=pf, revision=SOURCE_REV)
        local_path = local_dir / Path(pf).name
        if not local_path.exists():
            os.symlink(dl_path, local_path)
        local_paths.append(str(local_path))

    ds = load_dataset("parquet", data_files={"train": local_paths},
                      split="train", streaming=True)

    t0 = time.time()

    # First pass: collect all segments (metadata only, no audio decode)
    # This is fast since we avoid decoding audio binary for done chapters
    chapter_segments = {}   # source_file -> [segment_metadata]
    chapter_order = []      # preserve order
    n_errors = 0
    n_skipped = 0

    for i, example in enumerate(ds):
        if max_samples and i >= max_samples:
            break

        src = example["source_file"]
        if src not in chapter_segments:
            chapter_segments[src] = []
            chapter_order.append(src)

        if src in done_sources:
            continue

        chapter_segments[src].append({
            "id":          example["id"],
            "language":    example["language"],
            "text":        example["text"],
            "duration":    example["duration"],
            "source_file": src,
        })

    # Second pass: decode audio only for undone chapters
    ds = load_dataset("parquet", data_files={"train": local_paths},
                      split="train", streaming=True)

    still_todo = [s for s in chapter_order if s not in done_sources]
    skipped_chapters = len(chapter_order) - len(still_todo)
    if skipped_chapters:
        print(f"  [resume] {skipped_chapters} chapters skipped")

    # Build audio arrays for todo chapters by iterating again
    current_src = None
    current_group = []
    all_groups = []

    for example in ds:
        src = example["source_file"]

        if src not in still_todo:
            continue

        if src != current_src and current_group:
            all_groups.append((current_src, current_group))
            current_group = []

        try:
            a = example["audio"]
            arr = np.array(a["array"], dtype=np.float32)
        except Exception:
            n_errors += 1
            current_src = src
            continue

        if len(arr) == 0 or len(arr) / 16000 > MAX_SEG_SEC:
            n_skipped += 1
            current_src = src
            continue

        current_group.append({
            "id":          example["id"],
            "language":    example["language"],
            "text":        example["text"],
            "duration":    example["duration"],
            "source_file": src,
            "audio_arr":   arr,
        })
        current_src = src

    if current_group:
        all_groups.append((current_src, current_group))

    total_chapters = len(all_groups)
    total_segments = sum(len(g) for _, g in all_groups)
    print(f"  Collected {total_segments} segs in {total_chapters} chapters")

    # ── Process each chapter ───────────────────────────────────────────────
    for idx, (src, group) in enumerate(all_groups, 1):
        print(f"    [{idx}/{total_chapters}] {src}: {len(group)} segs, "
              f"{sum(g['audio_arr'].shape[0] for g in group)/16000:.1f}s", end="", flush=True)

        # Concat
        total_samples = sum(g["audio_arr"].shape[0] for g in group)
        concat = np.empty(total_samples, dtype=np.float32)
        offset = 0
        boundaries = []
        for g in group:
            n_s = g["audio_arr"].shape[0]
            concat[offset:offset + n_s] = g["audio_arr"]
            boundaries.append(offset + n_s)
            offset += n_s

        # Demucs
        try:
            clean = demucs_separate(model, concat, sr=16000)
        except Exception as e:
            print(f" ✗ Demucs failed: {e}")
            n_errors += len(group)
            continue

        # Slice back
        prev = 0
        for j, g in enumerate(group):
            seg_clean = clean[prev:boundaries[j]]
            if len(seg_clean) < g["audio_arr"].shape[0]:
                seg_clean = np.pad(seg_clean,
                                   (0, g["audio_arr"].shape[0] - len(seg_clean)))
            else:
                seg_clean = seg_clean[:g["audio_arr"].shape[0]]
            cleaned_records.append({
                "id": g["id"], "language": g["language"],
                "text": g["text"], "duration": g["duration"],
                "source_file": src, "_source_file": src,
                "audio_array": seg_clean, "sampling_rate": 16000,
            })
            prev = boundaries[j]

        done_sources.add(src)

        if idx % 25 == 0 or idx == total_chapters:
            _save_progress(progress_file, done_sources, cleaned_records)

        elapsed = time.time() - t0
        rate = idx / elapsed if elapsed > 0 else 0
        print(f" ✓ ({idx}/{total_chapters}, {rate:.1f} ch/s)")

    # ── Save final progress ────────────────────────────────────────────────
    _save_progress(progress_file, done_sources, cleaned_records)

    n_segments = len(cleaned_records)
    if not n_segments:
        print(f"  [SKIP] no cleaned segments for {subset_name}")
        return None

    total = n_segments + n_errors + n_skipped
    print(f"\n  Summary: {n_segments} segs from {total_chapters} chapters, "
          f"{n_errors} err, {n_skipped} skipped / {total} total")

    # ── Build & push (only for full processing) ────────────────────────────
    total_dur = sum(r["duration"] for r in cleaned_records)

    if max_samples is not None:
        print(f"  [test] skipping push ({n_segments} segs, {total_dur:.1f}s)")
    else:
        print(f"  Building dataset ({n_segments} segs, "
              f"{total_dur:.1f}s) …", flush=True)
        metadata = []
        audio_dicts = []
        for r in cleaned_records:
            metadata.append({
                "id": r["id"], "language": r["language"],
                "text": r["text"], "duration": r["duration"],
                "source_file": r["source_file"],
            })
            audio_dicts.append({
                "array": r["audio_array"],
                "sampling_rate": r["sampling_rate"],
            })

        ds_clean = Dataset.from_list(metadata)
        ds_clean = ds_clean.add_column("audio", audio_dicts)
        ds_clean = ds_clean.cast_column("audio", Audio(sampling_rate=16000))
        ds_dict = DatasetDict({"train": ds_clean})

        print(f"  Pushing to {target_repo}/{subset_name} …", flush=True)
        ds_dict.push_to_hub(
            target_repo,
            config_name=subset_name,
            token=HF_TOKEN,
            commit_message=(
                f"Demucs-cleaned {subset_name}: {n_segments} segs, "
                f"{total_dur:.1f}s"
            ),
        )
        print(f"  ✓ {subset_name} pushed")

    progress_file.unlink(missing_ok=True)
    # Clean up local parquet cache
    shutil.rmtree(local_dir, ignore_errors=True)

    return {
        "subset":     subset_name,
        "segments":   n_segments,
        "chapters":   total_chapters,
        "duration_s": total_dur,
        "errors":     n_errors,
        "skipped":    n_skipped,
        "time_s":     time.time() - t0,
    }


def _save_progress(progress_file: Path, done_sources: set, cleaned_records: list):
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    slim = []
    for r in cleaned_records:
        slim.append({k: v for k, v in r.items() if k != "audio_array"})
    with open(progress_file, "w") as f:
        json.dump({
            "done_sources": sorted(done_sources),
            "count": len(cleaned_records),
            "cleaned_records": slim,
        }, f)


def format_duration(seconds: float) -> str:
    h, m = int(seconds // 3600), int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=None)
    ap.add_argument("--subsets", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--target-repo", default=None)
    args = ap.parse_args()

    global TARGET_REPO
    if args.target_repo:
        TARGET_REPO = args.target_repo

    if not HF_TOKEN:
        print("ERROR: Set HF_TOKEN env var")
        sys.exit(1)

    if args.all:
        print("Fetching configs …", flush=True)
        all_files = HfApi().list_repo_files(SOURCE_REPO, repo_type="dataset",
                                            revision=SOURCE_REV)
        cfgs = set()
        for f in all_files:
            if "/" in f and f.endswith(".parquet"):
                cfgs.add(f.split("/")[0])
        subsets = sorted(cfgs)
        print(f"  {len(subsets)} found at revision {SOURCE_REV[:12]}")
    elif args.subsets:
        subsets = args.subsets
    elif args.subset:
        subsets = [args.subset]
    else:
        ap.print_help()
        sys.exit(1)

    # Detect already-processed configs in target repo
    try:
        existing_files = HfApi(token=HF_TOKEN).list_repo_files(
            TARGET_REPO, repo_type="dataset")
        existing = set()
        for f in existing_files:
            if "/" in f and f.endswith(".parquet"):
                existing.add(f.split("/")[0])
    except Exception:
        existing = set()

    if TARGET_REPO == SOURCE_REPO:
        todo = subsets
    else:
        todo = [s for s in subsets if s not in existing]
        done = [s for s in subsets if s in existing]
        if done:
            print(f"  Already in target, skipping: {done}")
    print(f"  To process: {len(todo)}\n")

    if not todo:
        print("Nothing to do.")
        return

    model = init_model()
    all_stats = []
    total_t0 = time.time()

    for subset in todo:
        stats = process_subset(subset, model, args.max_samples, TARGET_REPO)
        if stats:
            all_stats.append(stats)
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"DONE ({len(all_stats)}/{len(todo)} subsets)")
    print(f"{'='*60}")
    for s in all_stats:
        print(f"  {s['subset']:30s} {s['segments']:>7,} segs  "
              f"{format_duration(s['duration_s'])}  ({s['time_s']:.0f}s)")
    total_s = sum(s["segments"] for s in all_stats)
    total_d = sum(s["duration_s"] for s in all_stats)
    total_t = time.time() - total_t0
    print(f"  {'TOTAL':30s} {total_s:>7,} segs  {format_duration(total_d)}  "
          f"({total_t:.0f}s)")
    print(f"\nhttps://huggingface.co/datasets/{TARGET_REPO}")


if __name__ == "__main__":
    main()

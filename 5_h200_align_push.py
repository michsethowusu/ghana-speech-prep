#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 5: H200 (local-GPU) alignment + HuggingFace push pipeline.

Replaces the Modal pipeline (script 2) for running directly on the H200 box.
- Reads raw  <DATA_ROOT>/<Language_code>/{mp3,txt}/  folders.
- Aligns each chapter audio to its transcript at sentence level with
  ctc-forced-aligner (single small CTC model -> run MANY workers in parallel
  so the CPUs stay busy decoding/slicing while the GPU stays fed).
- Pushes each language as its own config/subset of the HF dataset repo and
  updates the README stats table after each language.
- Fully resumable: skips languages already pushed to HF (config exists) and,
  within a language, skips chapter files already aligned (progress log).

Run on the H200 (inside the project venv):
    python 5_h200_align_push.py
    python 5_h200_align_push.py --only Ewe_ewe
    python 5_h200_align_push.py --workers 16
"""

import argparse
import gc
import json
import multiprocessing as mp
import os
import re
import tempfile
import time
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════
DATA_ROOT   = "/mnt/volume_d2wey28/projects/ghana-speech/bible_speech_datasets"
HF_REPO     = "michsethowusu/ghana-speech"
HF_TOKEN    = os.environ.get("HF_TOKEN", "")          # set via env on the box
ALIGN_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
DEFAULT_WORKERS = 16        # ~ 20 vCPUs; each worker holds its own model copy
ALIGN_BATCH = 32           # emissions chunk batch size (H200 has headroom)
MIN_SEG_SEC = 0.10
MAX_SEG_SEC = 30.0
SAVE_EVERY  = 25           # flush progress log every N completed files
# ═══════════════════════════════════════════════════════════════


# ── Pure-python helpers ──────────────────────────────────────────────────────
def parse_folder_name(folder_name: str):
    """LanguageName_code -> ('LanguageName', 'code'); fallback code 'und'."""
    parts = folder_name.rsplit("_", 1)
    if len(parts) == 2 and len(parts[1]) in (2, 3) and parts[1].isalpha():
        return parts[0], parts[1].lower()
    return folder_name, "und"


def sanitize_subset(folder_name: str) -> str:
    """HF config name: strip ';' and spaces that some folder names contain."""
    return folder_name.replace(";", "").replace(" ", "_")


def split_text_by_sentences(text: str):
    sentences, current, start = [], "", 0
    for i, ch in enumerate(text):
        current += ch
        if ch in ".!?":
            clean = current.strip()
            if clean:
                sentences.append({"text": clean, "start_char": start, "end_char": i + 1})
            current, start = "", i + 1
    if current.strip():
        sentences.append({"text": current.strip(), "start_char": start, "end_char": len(text)})
    return sentences


def group_words_by_sentences(word_timestamps, text_segments):
    grouped = []
    remaining = list(word_timestamps)
    for seg in text_segments:
        seg_words = seg["text"].split()
        matched, ptr = [], 0
        for expected in seg_words:
            found = None
            for j in range(ptr, min(ptr + 30, len(remaining))):
                w = remaining[j]["text"].strip().lower()
                e = expected.lower()
                if w == e or w in e or e in w:
                    found = j
                    break
            if found is not None:
                matched.append(remaining[found])
                ptr = found + 1
        if matched:
            grouped.append({
                "start": matched[0]["start"],
                "end":   matched[-1]["end"],
                "text":  seg["text"],
                "word_count": len(matched),
            })
            for m in matched:
                if m in remaining:
                    remaining.remove(m)
    return grouped


def simple_word_grouping(word_timestamps, words_per_group=5):
    grouped = []
    for i in range(0, len(word_timestamps), words_per_group):
        g = word_timestamps[i:i + words_per_group]
        if g:
            grouped.append({
                "start": g[0]["start"],
                "end":   g[-1]["end"],
                "text":  " ".join(w["text"].strip() for w in g),
                "word_count": len(g),
            })
    return grouped


def format_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def atomic_write_json(data: dict, filepath: Path):
    tmp = filepath.with_suffix(filepath.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    tmp.rename(filepath)


# ── Worker (one model copy per process) ──────────────────────────────────────
_W = {}   # per-process globals: model, tokenizer


def _init_worker():
    # keep each worker single-threaded on the CPU side; parallelism comes from
    # having many workers, not many threads per worker.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from ctc_forced_aligner import load_alignment_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_alignment_model(
        device,
        ALIGN_MODEL,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    _W["torch"] = torch
    _W["model"] = model
    _W["tokenizer"] = tokenizer
    _W["device"] = device


def _decode_mp3_16k(path: str):
    """Decode an mp3 to mono float32 numpy at 16 kHz (reused for emissions + slicing)."""
    import numpy as np
    from pydub import AudioSegment
    seg = AudioSegment.from_file(path).set_channels(1).set_frame_rate(16000)
    samples = np.array(seg.get_array_of_samples())
    max_val = float(1 << (8 * seg.sample_width - 1)) if seg.sample_width else 32768.0
    return (samples.astype(np.float32) / max_val)


def _process_file(task):
    """
    task = (mp3_path, txt_path, seg_dir, lang_name, lang_code, subset, stem)
    Returns (stem, records|None). records=None signals a hard failure (retry later).
    An empty list is a *successful* file that produced no usable segments.
    """
    import numpy as np
    import soundfile as sf
    from ctc_forced_aligner import (
        generate_emissions, preprocess_text, get_alignments,
        get_spans, postprocess_results,
    )
    mp3_path, txt_path, seg_dir, lang_name, lang_code, subset, stem = task
    torch = _W["torch"]
    model = _W["model"]
    tokenizer = _W["tokenizer"]

    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read().replace("\n", " ").strip()
        if not text:
            return (stem, [])

        wav = _decode_mp3_16k(mp3_path)
        if wav.size == 0:
            return (stem, [])

        waveform = torch.from_numpy(wav).to(model.device, model.dtype)
        emissions, stride = generate_emissions(model, waveform, batch_size=ALIGN_BATCH)
        tokens_starred, text_starred = preprocess_text(text, romanize=True, language=lang_code)
        segments, scores, blank = get_alignments(emissions, tokens_starred, tokenizer)
        spans = get_spans(tokens_starred, segments, blank)
        word_ts = postprocess_results(text_starred, spans, stride, scores)

        sents = split_text_by_sentences(text)
        grouped = (group_words_by_sentences(list(word_ts), sents)
                   if len(sents) > 1 else simple_word_grouping(word_ts, 5))

        records = []
        for i, seg in enumerate(grouped):
            dur = seg["end"] - seg["start"]
            if dur > MAX_SEG_SEC or dur < MIN_SEG_SEC:
                continue
            a = int(seg["start"] * 16000)
            b = int(seg["end"] * 16000)
            chunk = wav[a:b]
            if chunk.size == 0:
                continue
            seg_id = f"{subset}_{stem}_{i:04d}"
            out = Path(seg_dir) / f"{seg_id}.wav"
            sf.write(str(out), chunk, 16000, subtype="PCM_16")
            records.append({
                "id": seg_id,
                "language": lang_name,
                "audio_path": str(out),
                "text": seg["text"],
                "duration": round(float(dur), 3),
                "source_file": stem,
            })

        del waveform, emissions
        if _W["device"] == "cuda":
            torch.cuda.empty_cache()
        return (stem, records)
    except Exception as e:  # noqa
        return (stem, None, f"{type(e).__name__}: {e}")


# ── HF push + README ─────────────────────────────────────────────────────────
def push_language(api, repo_id, records, lang_name, subset):
    from datasets import Dataset, Audio, DatasetDict
    valid = [r for r in records if Path(r["audio_path"]).exists()]
    if not valid:
        print(f"  [SKIP] no valid segments for {lang_name}")
        return None
    total_s = sum(r["duration"] for r in valid)
    print(f"  Pushing '{subset}': {len(valid):,} segments, {format_duration(total_s)} …")
    meta = [{k: v for k, v in r.items() if k != "audio_path"} for r in valid]
    ds = Dataset.from_list(meta)
    ds = ds.add_column("audio", [{"path": r["audio_path"]} for r in valid])
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    DatasetDict({"train": ds}).push_to_hub(
        repo_id, config_name=subset, token=HF_TOKEN,
        commit_message=f"Add {lang_name} ({len(valid)} segments, {format_duration(total_s)})",
    )
    _update_readme(api, repo_id, lang_name, subset, len(valid), total_s)
    return {"language": lang_name, "subset": subset, "segments": len(valid),
            "duration_s": total_s, "duration_fmt": format_duration(total_s)}


def _update_readme(api, repo_id, language, subset, n_segments, duration_s):
    from huggingface_hub import hf_hub_download
    existing = ""
    try:
        p = hf_hub_download(repo_id=repo_id, filename="README.md",
                            repo_type="dataset", token=api.token)
        existing = open(p, encoding="utf-8").read()
    except Exception:
        pass

    hours = duration_s / 3600.0
    new_row = f"| {language} | `{subset}` | {n_segments:,} | {hours:.2f}h |"
    HEADER = ("## Language Statistics\n\n"
              "| Language | Subset | Segments | Duration |\n"
              "|----------|--------|----------|----------|\n")

    if "## Language Statistics" in existing:
        before, rest = existing.split("## Language Statistics", 1)
        table_lines, after_lines = [], []
        for line in rest.split("\n"):
            (table_lines if line.startswith("|") else after_lines).append(line)
        rows = [l for l in table_lines
                if not l.startswith("| Language") and not l.startswith("|---")]
        rows = [r for r in rows if f"`{subset}`" not in r]
        rows.append(new_row)
        rows.sort()
        new_content = before + HEADER + "\n".join(rows) + "\n" + "\n".join(after_lines)
    else:
        new_content = (existing.rstrip() or
                       f"# {repo_id.split('/')[-1]}\n\nMultilingual audio dataset.") \
                      + "\n\n" + HEADER + new_row + "\n"

    total = sum(float(h) for h in re.findall(r"\| ([\d.]+)h \|", new_content))
    total_line = f"**Total dataset: {total:.2f} hours**"
    if "**Total dataset:" in new_content:
        new_content = re.sub(r"\*\*Total dataset:.*?\*\*", total_line, new_content)
    else:
        new_content = new_content.rstrip() + f"\n\n{total_line}\n"

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tmp:
        tmp.write(new_content)
        tmp_path = tmp.name
    api.upload_file(path_or_fileobj=tmp_path, path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset",
                    commit_message=f"Update README: {language} ({hours:.2f}h, total {total:.2f}h)")
    os.unlink(tmp_path)
    print(f"  ✓ README updated (total {total:.2f}h)")


# ── Orchestration ────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="process a single folder name")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--keep-segments", action="store_true",
                    help="don't delete per-language segment wavs after a successful push")
    args = ap.parse_args()

    if not HF_TOKEN:
        raise SystemExit("HF_TOKEN env var not set.")

    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=HF_REPO, repo_type="dataset", private=False, exist_ok=True)

    # languages already fully pushed -> skip
    try:
        from huggingface_hub import DatasetCard
        card = DatasetCard.load(HF_REPO)
        existing_configs = set(card.data.get("configs", {}) and
                               [c["config_name"] for c in card.data["configs"]]) \
            if card.data and card.data.get("configs") else set()
    except Exception:
        existing_configs = set()
    print(f"Existing HF configs: {sorted(existing_configs)}")

    root = Path(DATA_ROOT)
    folders = sorted(d.name for d in root.iterdir()
                     if d.is_dir() and (d / "mp3").is_dir() and (d / "txt").is_dir())
    if args.only:
        folders = [f for f in folders if f == args.only]
        if not folders:
            raise SystemExit(f"folder '{args.only}' not found under {root}")

    todo = [f for f in folders if sanitize_subset(f) not in existing_configs]
    skip = [f for f in folders if sanitize_subset(f) in existing_configs]
    if skip:
        print(f"[resume] already on HF, skipping: {skip}")
    print(f"To process ({len(todo)}): {todo}\n")

    mp.set_start_method("spawn", force=True)
    pool = mp.Pool(processes=args.workers, initializer=_init_worker)

    all_stats = []
    try:
        for folder in todo:
            lang_name, lang_code = parse_folder_name(folder)
            subset = sanitize_subset(folder)
            lroot = root / folder
            mp3_dir, txt_dir = lroot / "mp3", lroot / "txt"
            seg_dir = lroot / "segments"
            seg_dir.mkdir(exist_ok=True)
            prog_file = lroot / ".alignment_progress.json"

            if prog_file.exists():
                try:
                    progress = json.load(open(prog_file, encoding="utf-8"))
                except json.JSONDecodeError:
                    prog_file.rename(prog_file.with_suffix(".json.corrupt"))
                    progress = {"done_files": [], "records": []}
            else:
                progress = {"done_files": [], "records": []}
            done = set(progress["done_files"])
            records = progress["records"]

            stems = sorted(p.stem for p in mp3_dir.glob("*.mp3"))
            pending = [s for s in stems if s not in done and (txt_dir / f"{s}.txt").exists()]

            print(f"\n{'='*64}\n{lang_name}  (code {lang_code}, subset {subset})")
            print(f"  files: {len(stems)} total, {len(done)} done, {len(pending)} pending")
            print(f"{'='*64}")

            if pending:
                tasks = [(str(mp3_dir / f"{s}.mp3"), str(txt_dir / f"{s}.txt"),
                          str(seg_dir), lang_name, lang_code, subset, s) for s in pending]
                t0 = time.time()
                n_done = 0
                for res in pool.imap_unordered(_process_file, tasks, chunksize=1):
                    stem = res[0]
                    recs = res[1]
                    if recs is None:
                        print(f"    [ERR] {stem}: {res[2]}")
                        continue
                    records.extend(recs)
                    done.add(stem)
                    n_done += 1
                    if n_done % SAVE_EVERY == 0:
                        atomic_write_json({"done_files": list(done), "records": records}, prog_file)
                        rate = n_done / (time.time() - t0)
                        eta = (len(pending) - n_done) / rate if rate else 0
                        print(f"    {n_done}/{len(pending)} files  "
                              f"({rate:.2f} f/s, ~{eta/60:.1f}m left)  "
                              f"{len(records):,} segs")
                atomic_write_json({"done_files": list(done), "records": records}, prog_file)
                print(f"  aligned in {(time.time()-t0)/60:.1f}m -> {len(records):,} segments")

            if not records:
                print(f"  [SKIP] no segments for {lang_name}")
                continue

            stats = push_language(api, HF_REPO, records, lang_name, subset)
            if stats:
                all_stats.append(stats)
                print(f"  ✓ {lang_name}: {stats['segments']:,} segs, {stats['duration_fmt']}")
                # cleanup after a successful push
                if prog_file.exists():
                    prog_file.unlink()
                if not args.keep_segments:
                    for w in seg_dir.glob("*.wav"):
                        w.unlink()
                    try:
                        seg_dir.rmdir()
                    except OSError:
                        pass
            gc.collect()
    finally:
        pool.close()
        pool.join()

    print("\n" + "=" * 64 + "\nDONE")
    for s in all_stats:
        print(f"  {s['language']:28s} {s['segments']:7,} segs  {s['duration_fmt']}")
    if all_stats:
        tot_s = sum(s["duration_s"] for s in all_stats)
        tot_n = sum(s["segments"] for s in all_stats)
        print(f"  {'THIS RUN TOTAL':28s} {tot_n:7,} segs  {format_duration(tot_s)}")
    print(f"\nhttps://huggingface.co/datasets/{HF_REPO}")


if __name__ == "__main__":
    main()

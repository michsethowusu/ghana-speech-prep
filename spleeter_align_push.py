#!/usr/bin/env python3
"""
Spleeter Vocals Align + Push
============================
Replaces the old Demucs-based pipeline. Reads pre-separated vocals WAV files
(from Spleeter), fetches verse text from YouVersion API, force-aligns,
splits into verse segments, and pushes to HuggingFace.

Only processes the 14 flagged VIDs (mean music_ratio > 0.300 from Spleeter).

Usage:
  python spleeter_align_push.py                      # all flagged VIDs
  python spleeter_align_push.py --vid 2421            # single VID
  python spleeter_align_push.py --language Konni_kma  # single language
  python spleeter_align_push.py --max-chapters 5      # test mode
  python spleeter_align_push.py --no-push             # dry run
  python spleeter_align_push.py --workers 4           # parallel chapters
"""

import argparse
import gc
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
import torchaudio
from bs4 import BeautifulSoup
from datasets import Audio, Dataset, DatasetDict
from huggingface_hub import HfApi

warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════

CHAPTER_API = "https://nodejs.bible.com/api/bible/chapter/3.1"
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json",
}
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

TARGET_SR = 16000
ALIGN_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"

HF_TOKEN = os.environ.get("HF_TOKEN", "")
TARGET_REPO = "ghananlpcommunity/ghana-speech"
SEPARATED_ROOT = "music_check_samples/separated"
CLEAN_ROOT = "music_check_samples/clean"

WORK_DIR = Path("/mnt/volume_d2wey28/projects/ghana-speech-spleeter")
PROGRESS_FILE = WORK_DIR / "pipeline_progress.json"

# 14 flagged VIDs (mean music_ratio > 0.300 from Spleeter detection)
FLAGGED_VIDS: set[int] = {
    2421, 1784, 1838, 1978, 1804, 1773, 2148, 1796, 2265, 437, 2553, 1741, 1751, 1731,
}

VERSIONS: dict[int, tuple[str, str]] = {
    3971: ("Abron", "abr"), 4667: ("Adele", "ade"),
    2094: ("Asante_Twi", "twi"), 2913: ("Fante", "fat"), 2914: ("Fante", "fat"),
    2168: ("Anufo", "cko"), 1731: ("Anyin", "any"), 1982: ("Avatime", "avn"),
    2235: ("Bassar_Ntcham", "bud"), 1838: ("Bimoba", "bim"), 1748: ("Bimoba", "bim"),
    2148: ("Birifor_Southern", "biv"), 4695: ("Birifor_Southern", "biv"),
    1751: ("Bissa", "bib"), 2176: ("Buli", "bwu"), 437: ("Chumburung", "ncu"),
    2268: ("Dagaare", "dga"), 4573: ("Dagaare", "dga"),
    2263: ("Dagbani", "dag"), 2264: ("Dagbani", "dag"),
    2265: ("Dangme", "ada"), 2322: ("Dangme", "ada"),
    2012: ("Deg", "mzw"), 1613: ("Ewe", "ewe"), 2259: ("Ewe", "ewe"), 3306: ("Ewe", "ewe"),
    1175: ("Fulfulde_Maasina", "ffm"), 3093: ("Fulfulde_Maasina", "ffm"),
    1741: ("Gikyode", "acd"), 1729: ("Gonja", "gjn"),
    71: ("Hausa", "hau"), 1614: ("Hausa", "hau"),
    555: ("Kabiye", "kbp"), 3661: ("Kasem", "xsm"), 1303: ("Kasem", "xsm"),
    1460: ("Konkomba", "xon"), 1150: ("Konkomba", "xon"),
    2421: ("Konni", "kma"), 3752: ("Kusaal", "kus"), 2442: ("Lelemi", "lef"),
    1784: ("Mampruli", "maw"), 1836: ("Nawuri", "naw"),
    1499: ("Hanga", "hag"),
    1323: ("Ninkare", "gur"), 3194: ("Ninkare", "gur"),
    255: ("Nkonya", "nko"), 4673: ("Ntrubo", "ntr"), 1795: ("Ntrubo", "ntr"),
    4674: ("Nyangbo", "nyb"), 2989: ("Nyangbo", "nyb"),
    2717: ("Nzema", "nzi"), 4529: ("Nzema", "nzi"),
    1978: ("Paasaal", "sig"), 2710: ("Sehwi", "sfw"), 4630: ("Sehwi", "sfw"),
    1773: ("Sekpele", "lip"), 1796: ("Selee", "snw"), 4728: ("Selee", "snw"),
    2553: ("Sisaala_Tumulung", "sil"),
    2708: ("Ga", "gaa"), 2712: ("Ga", "gaa"),
    1738: ("Siwu", "akp"), 4726: ("Siwu", "akp"),
    3070: ("Tafi", "tcd"), 1804: ("Tampulma", "tpm"), 1384: ("Tem", "kdh"),
    1752: ("Tuwuli", "bov"),
    1631: ("Akuapem_Twi", "twi"), 3439: ("Akuapem_Twi", "twi"), 3440: ("Akuapem_Twi", "twi"),
    1861: ("Asante_Twi", "twi"), 1461: ("Asante_Twi", "twi"), 1938: ("Vagla", "vag"),
}

ALL_BOOKS: list[str] = [
    "GEN","EXO","LEV","NUM","DEU","JOS","JDG","RUT","1SA","2SA",
    "1KI","2KI","1CH","2CH","EZR","NEH","EST","JOB","PSA","PRO",
    "ECC","SNG","ISA","JER","LAM","EZK","DAN","HOS","JOL","AMO",
    "OBA","JON","MIC","NAM","HAB","ZEP","HAG","ZEC","MAL",
    "MAT","MRK","LUK","JHN","ACT","ROM","1CO","2CO","GAL","EPH",
    "PHP","COL","1TH","2TH","1TI","2TI","TIT","PHM","HEB","JAS",
    "1PE","2PE","1JN","2JN","3JN","JUD","REV",
]

BOOK_CHAPTERS: dict[str, int] = {
    "GEN":50,"EXO":40,"LEV":27,"NUM":36,"DEU":34,"JOS":24,"JDG":21,
    "RUT":4,"1SA":31,"2SA":24,"1KI":22,"2KI":25,"1CH":29,"2CH":36,
    "EZR":10,"NEH":13,"EST":10,"JOB":42,"PSA":150,"PRO":31,"ECC":12,
    "SNG":8,"ISA":66,"JER":52,"LAM":5,"EZK":48,"DAN":12,"HOS":14,
    "JOL":3,"AMO":9,"OBA":1,"JON":4,"MIC":7,"NAM":3,"HAB":3,"ZEP":3,
    "HAG":2,"ZEC":14,"MAL":4,
    "MAT":28,"MRK":16,"LUK":24,"JHN":21,"ACT":28,"ROM":16,"1CO":16,
    "2CO":13,"GAL":6,"EPH":6,"PHP":4,"COL":4,"1TH":5,"2TH":3,"1TI":6,
    "2TI":4,"TIT":3,"PHM":1,"HEB":13,"JAS":5,"1PE":5,"2PE":3,"1JN":5,
    "2JN":1,"3JN":1,"JUD":1,"REV":22,
}

SUBSET_VERSIONS: OrderedDict[str, list[int]] = OrderedDict()
for vid in sorted(VERSIONS.keys()):
    name, code = VERSIONS[vid]
    subset = f"{name}_{code}"
    SUBSET_VERSIONS.setdefault(subset, []).append(vid)


# ═════════════════════════════════════════════════════════════════════════════
# YOUVERSION API
# ═════════════════════════════════════════════════════════════════════════════

def fetch_chapter_text_only(version_id: int, book: str, chapter: int) -> list[dict] | None:
    """Fetch verse text from YouVersion API. Returns [{num, usfm, text}] or None."""
    ref = f"{book}.{chapter}"
    url = f"{CHAPTER_API}?id={version_id}&reference={ref}"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
            if r.status_code != 200:
                print(f"  [WARN] API {r.status_code} for {ref} (vid={version_id})", flush=True)
                time.sleep(2)
                continue
            data = r.json()
            if "content" not in data:
                return None
            return _parse_verses(data["content"])
        except Exception as e:
            if attempt < MAX_RETRIES:
                print(f"  [WARN] Fetch failed for {ref}: {e}", flush=True)
                time.sleep(3)
            else:
                print(f"  [ERROR] Fetch failed for {ref}: {e}", flush=True)
                return None
    return None


def _parse_verses(content_html: str) -> list[dict]:
    verses = []
    soup = BeautifulSoup(content_html, "lxml")
    chapter_div = soup.find("div", class_="chapter")
    if not chapter_div:
        return verses
    for span in chapter_div.find_all("span", class_="verse"):
        usfm = span.get("data-usfm", "")
        verse_num = usfm.split(".")[-1] if usfm else ""
        content_span = span.find("span", class_="content")
        text = content_span.get_text(strip=True) if content_span else ""
        if text:
            verses.append({"num": verse_num, "usfm": usfm, "text": text})
    return verses


# ═════════════════════════════════════════════════════════════════════════════
# AUDIO HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def decode_mp3(path: Path, sr: int = TARGET_SR) -> np.ndarray | None:
    """Load a WAV/MP3 file, convert to mono, resample to target SR.
    Returns float32 numpy array of shape (n_samples,).
    """
    import soundfile as sf
    try:
        data, orig_sr = sf.read(str(path))
        if data.ndim > 1:
            data = data.mean(axis=1)
        if orig_sr != sr:
            t = torch.from_numpy(data).float().unsqueeze(0)
            t = torchaudio.functional.resample(t, orig_sr, sr)
            data = t.squeeze(0).numpy()
        return data.astype(np.float32)
    except Exception as e:
        print(f"    Decode error {path.name}: {e}", flush=True)
        return None


def encode_mp3(audio: np.ndarray, sr: int = TARGET_SR) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="MP3", subtype="MPEG_LAYER_III")
    return buf.getvalue()


# ═════════════════════════════════════════════════════════════════════════════
# CTC FORCED ALIGNER
# ═════════════════════════════════════════════════════════════════════════════

class CTCAligner:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = None
        self.tokenizer = None
        self.lock = threading.Lock()

    def load_model(self):
        if self.model is not None:
            return
        from ctc_forced_aligner import load_alignment_model
        print(f"  Loading aligner '{ALIGN_MODEL}' on {self.device} ...", flush=True)
        t0 = time.time()
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model, self.tokenizer = load_alignment_model(
            self.device, ALIGN_MODEL, dtype=dtype,
        )
        print(f"  Aligner loaded in {time.time()-t0:.1f}s", flush=True)

    def align(self, audio: np.ndarray, text: str, sr: int = TARGET_SR,
              lang_code: str = "") -> list[dict] | None:
        from ctc_forced_aligner import (
            generate_emissions, preprocess_text,
            get_alignments, get_spans, postprocess_results,
        )
        with self.lock:
            try:
                waveform = torch.from_numpy(audio).to(self.model.device, self.model.dtype)
                emissions, stride = generate_emissions(self.model, waveform, batch_size=32)
                tokens_starred, text_starred = preprocess_text(text, romanize=True, language=lang_code)
                segments, scores, blank = get_alignments(emissions, tokens_starred, self.tokenizer)
                spans = get_spans(tokens_starred, segments, blank)
                word_ts = postprocess_results(text_starred, spans, stride, scores)
                return word_ts
            except Exception as e:
                print(f"    Alignment failed: {e}", flush=True)
                return None

    def cleanup(self):
        self.model = None
        self.tokenizer = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()


# ═════════════════════════════════════════════════════════════════════════════
# VERSE SEGMENTER
# ═════════════════════════════════════════════════════════════════════════════

def group_words_into_verses(word_timestamps: list[dict],
                             verses: list[dict]) -> list[dict]:
    """Group word-level CTC timestamps into verse segments.
    Returns [{usfm, verse_num, text, start_sec, end_sec, duration}].
    """
    segments = []
    remaining = list(word_timestamps)
    for verse in verses:
        verse_words = verse["text"].split()
        matched = []
        ptr = 0
        for expected in verse_words:
            for j in range(ptr, min(ptr + 30, len(remaining))):
                w = remaining[j].get("text", "").strip()
                if (w.lower() == expected.lower()
                        or w.lower() in expected.lower()
                        or expected.lower() in w.lower()):
                    matched.append(remaining[j])
                    ptr = j + 1
                    break
        if matched:
            segments.append({
                "usfm": verse.get("usfm", ""),
                "verse_num": verse.get("num", ""),
                "text": verse["text"],
                "start_sec": matched[0]["start"],
                "end_sec": matched[-1]["end"],
                "duration": matched[-1]["end"] - matched[0]["start"],
            })
            for m in matched:
                if m in remaining:
                    remaining.remove(m)
        else:
            print(f"    [WARN] No words matched for verse {verse.get('usfm', '?')}", flush=True)
    return segments


def extract_mp3_segment(audio: np.ndarray, sr: int,
                         start_sec: float, end_sec: float) -> bytes:
    start_sample = max(0, int(start_sec * sr))
    end_sample = min(len(audio), int(end_sec * sr))
    segment = audio[start_sample:end_sample]
    return encode_mp3(segment, sr)


# ═════════════════════════════════════════════════════════════════════════════
# PROGRESS TRACKING
# ═════════════════════════════════════════════════════════════════════════════

def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"subsets": {}}


def save_progress(progress: dict):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tmp = str(PROGRESS_FILE) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(progress, f, indent=2)
    os.replace(tmp, str(PROGRESS_FILE))


def mark_chapter_done(progress: dict, subset: str, chapter_key: str):
    progress["subsets"].setdefault(subset, {"done": [], "segments": []})
    if chapter_key not in progress["subsets"][subset]["done"]:
        progress["subsets"][subset]["done"].append(chapter_key)
    save_progress(progress)


def mark_subset_pushed(progress: dict, subset: str, n_segments: int, total_dur: float):
    progress["subsets"].setdefault(subset, {"done": [], "segments": []})
    progress["subsets"][subset]["pushed"] = True
    progress["subsets"][subset]["segment_count"] = n_segments
    progress["subsets"][subset]["total_duration"] = total_dur
    save_progress(progress)


# ═════════════════════════════════════════════════════════════════════════════
# CHAPTER DISCOVERY (separated WAVs + clean MP3s)
# ═════════════════════════════════════════════════════════════════════════════

def discover_wavs(separated_root: str, allowed_vids: set[int] | None = None
                  ) -> dict[str, list[tuple[int, str, int, Path]]]:
    """Walk separated_root and find all *.vocals.wav files (flagged VIDs).

    Returns dict mapping language_name -> [(vid, book, chapter, path), ...],
    filtered to allowed_vids if provided.
    """
    root = Path(separated_root)
    if not root.exists():
        print(f"[ERROR] Separated root not found: {root}", flush=True)
        return {}

    language_chapters: dict[str, list[tuple[int, str, int, Path]]] = {}
    wav_pattern = re.compile(r"^(.+)\.(\d+)\.(\d+)\.vocals\.wav$")

    for lang_dir in sorted(root.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang_name = lang_dir.name
        chapters: list[tuple[int, str, int, Path]] = []
        for wav_path in sorted(lang_dir.glob("*.vocals.wav")):
            m = wav_pattern.match(wav_path.name)
            if not m:
                continue
            book = m.group(1)
            chapter = int(m.group(2))
            vid = int(m.group(3))
            if allowed_vids is not None and vid not in allowed_vids:
                continue
            if vid not in VERSIONS:
                continue
            chapters.append((vid, book, chapter, wav_path))
        if chapters:
            language_chapters[lang_name] = chapters

    return language_chapters


def discover_clean_mp3s(clean_root: str,
                        target_languages: set[str]) -> dict[str, list[tuple[int, str, int, Path]]]:
    """Walk clean_root and find *.mp3 files for non-flagged VIDs
    that share a language with flagged VIDs. These need alignment too.

    Returns dict mapping language_name -> [(vid, book, chapter, mp3_path), ...].
    """
    root = Path(clean_root)
    if not root.exists():
        return {}

    result: dict[str, list[tuple[int, str, int, Path]]] = {}
    mp3_pattern = re.compile(r"^(.+)\.(\d+)\.(\d+)\.mp3$")

    for lang_dir in sorted(root.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang_name = lang_dir.name
        if lang_name not in target_languages:
            continue
        chapters: list[tuple[int, str, int, Path]] = []
        for mp3_path in sorted(lang_dir.glob("*.mp3")):
            m = mp3_pattern.match(mp3_path.name)
            if not m:
                continue
            book = m.group(1)
            ch = int(m.group(2))
            vid = int(m.group(3))
            if vid in FLAGGED_VIDS:
                continue
            if vid not in VERSIONS:
                continue
            chapters.append((vid, book, ch, mp3_path))
        if chapters:
            result[lang_name] = chapters
            vids = sorted(set(v for v, _, _, _ in chapters))
            print(f"  Discovered {len(chapters)} clean MP3s in {lang_name}: "
                  f"VIDs={vids}", flush=True)

    return result


# ═════════════════════════════════════════════════════════════════════════════
# CHAPTER PROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def process_chapter(wav_path: Path, vid: int, book: str, chapter: int,
                    aligner: CTCAligner) -> list[dict]:
    """Process a single chapter: load WAV, fetch text, align, segment.

    Returns list of HF-compatible segment dicts.
    """
    ref = f"{book}.{chapter}"
    chapter_key = f"{vid}:{ref}"

    # 1. Fetch verse text
    verses = fetch_chapter_text_only(vid, book, chapter)
    if not verses:
        print(f"  [{vid}] {ref}: no text", flush=True)
        return []

    # 2. Load + resample WAV
    audio = decode_mp3(wav_path)
    if audio is None:
        print(f"  [{vid}] {ref}: load failed", flush=True)
        return []

    # 3. Align
    lang_code = VERSIONS[vid][1]
    full_text = " ".join(v["text"] for v in verses)
    word_ts = aligner.align(audio, full_text, lang_code=lang_code)
    if not word_ts:
        print(f"  [{vid}] {ref}: align failed", flush=True)
        return []

    # 4. Segment into verses
    verse_segs = group_words_into_verses(word_ts, verses)
    if not verse_segs:
        print(f"  [{vid}] {ref}: no verse segments", flush=True)
        return []

    # 5. Build HF-compatible segment dicts
    lang_name = VERSIONS[vid][0]
    segments = []
    for vs in verse_segs:
        mp3_bytes = extract_mp3_segment(audio, TARGET_SR, vs["start_sec"], vs["end_sec"])
        segments.append({
            "id": f"{vs['usfm']}.{vid}",
            "language": lang_name,
            "text": vs["text"],
            "duration": round(vs["duration"], 3),
            "source_file": f"{ref}.{vid}",
            "audio": {"bytes": mp3_bytes, "path": f"{vs['usfm']}.{vid}.mp3"},
        })

    print(f"  [{vid}] {ref}: {len(segments)}v ✓", flush=True)
    return segments


def process_language(language: str, chapters: list[tuple[int, str, int, Path]],
                     aligner: CTCAligner, progress: dict,
                     max_chapters: int | None = None,
                     workers: int = 1) -> list[dict]:
    """Process all chapters for one language.

    Returns list of all segment dicts across chapters.
    """
    print(f"\n{'='*60}", flush=True)
    print(f"  Language: {language}  ({len(chapters)} chapters)", flush=True)
    print(f"{'='*60}", flush=True)

    all_segments: list[dict] = []
    subset_name = language

    # Filter out already-done chapters
    to_process = []
    for vid, book, ch, wav_path in chapters:
        ref = f"{book}.{ch}"
        chapter_key = f"{vid}:{ref}"
        done_list = progress.get("subsets", {}).get(subset_name, {}).get("done", [])
        if chapter_key in done_list:
            continue
        to_process.append((vid, book, ch, wav_path))

    if max_chapters:
        to_process = to_process[:max_chapters]

    if not to_process:
        print(f"  All chapters already done for {language}", flush=True)
        return []

    print(f"  Processing {len(to_process)} chapters with {workers} worker(s)...", flush=True)

    completed = 0

    if workers <= 1:
        # Sequential
        for vid, book, ch, wav_path in to_process:
            ref = f"{book}.{ch}"
            chapter_key = f"{vid}:{ref}"
            segs = process_chapter(wav_path, vid, book, ch, aligner)
            all_segments.extend(segs)
            mark_chapter_done(progress, subset_name, chapter_key)
            completed += 1
            if completed % 20 == 0:
                print(f"  Progress: {completed}/{len(to_process)} chapters, "
                      f"{len(all_segments)} segments so far", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    else:
        # Parallel with ThreadPoolExecutor
        def worker_task(vid: int, book: str, ch: int, wav_path: Path) -> tuple[str, list[dict]]:
            ref = f"{book}.{ch}"
            segs = process_chapter(wav_path, vid, book, ch, aligner)
            return ref, segs

        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_to_key = {
                pool.submit(worker_task, vid, book, ch, wav_path): (vid, book, ch)
                for vid, book, ch, wav_path in to_process
            }
            for future in as_completed(fut_to_key):
                vid, book, ch = fut_to_key[future]
                ref = f"{book}.{ch}"
                chapter_key = f"{vid}:{ref}"
                try:
                    _, segs = future.result()
                    all_segments.extend(segs)
                except Exception as e:
                    print(f"  [ERROR] Chapter {ref} failed: {e}", flush=True)
                    segs = []
                mark_chapter_done(progress, subset_name, chapter_key)
                completed += 1
                if completed % 20 == 0:
                    print(f"  Progress: {completed}/{len(to_process)} chapters, "
                          f"{len(all_segments)} segments so far", flush=True)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    return all_segments


def align_and_segment(audio: np.ndarray, verses: list[dict],
                       aligner: CTCAligner, lang_code: str,
                       vid: int, ref: str) -> list[dict]:
    """Standalone align+segment for a chapter (convenience wrapper)."""
    full_text = " ".join(v["text"] for v in verses)
    word_ts = aligner.align(audio, full_text, lang_code=lang_code)
    if not word_ts:
        return []
    verse_segs = group_words_into_verses(word_ts, verses)
    if not verse_segs:
        return []
    segments = []
    lang_name, _ = VERSIONS[vid]
    for vs in verse_segs:
        mp3_bytes = extract_mp3_segment(audio, TARGET_SR, vs["start_sec"], vs["end_sec"])
        segments.append({
            "id": f"{vs['usfm']}.{vid}",
            "language": lang_name,
            "text": vs["text"],
            "duration": round(vs["duration"], 3),
            "source_file": f"{ref}.{vid}",
            "audio": {"bytes": mp3_bytes, "path": f"{vs['usfm']}.{vid}.mp3"},
        })
    return segments


# ═════════════════════════════════════════════════════════════════════════════
# HF PUSH
# ═════════════════════════════════════════════════════════════════════════════

def push_subset(subset_name: str, segments: list[dict], progress: dict,
                target_repo: str):
    if not segments:
        print(f"  [SKIP] No segments for {subset_name}", flush=True)
        return
    total_dur = sum(s["duration"] for s in segments)
    print(f"\n  Building dataset for {subset_name}: {len(segments)} new segs, "
          f"{total_dur:.1f}s", flush=True)

    new_ds = Dataset.from_list(segments)
    new_ds = new_ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
    api = HfApi(token=HF_TOKEN)
    try:
        api.create_repo(target_repo, repo_type="dataset", exist_ok=True)
    except Exception:
        pass

    # Merge with existing data from non-flagged VIDs
    all_ds = new_ds
    try:
        existing = load_dataset(target_repo, subset_name, split="train",
                                streaming=True, token=HF_TOKEN)
        keep = []
        for sample in existing:
            sid = sample.get("id", "")
            parts = sid.rsplit(".", 1)
            if len(parts) == 2:
                try:
                    sample_vid = int(parts[1])
                except ValueError:
                    sample_vid = 0
            else:
                sample_vid = 0
            if sample_vid not in FLAGGED_VIDS:
                keep.append(sample)
        if keep:
            keep_ds = Dataset.from_list(keep)
            keep_ds = keep_ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
            from datasets import concatenate_datasets
            all_ds = concatenate_datasets([keep_ds, new_ds])
            print(f"  Merged with {len(keep)} existing segs from clean VIDs", flush=True)
        else:
            del existing
    except Exception as e:
        print(f"  No existing data to merge: {e}", flush=True)

    print(f"  Pushing {len(all_ds)} segments to {target_repo}/{subset_name} ...", flush=True)
    DatasetDict({"train": all_ds}).push_to_hub(
        target_repo, config_name=subset_name, token=HF_TOKEN,
        commit_message=f"Spleeter-vocals {subset_name}: {len(all_ds)} segs, {total_dur:.1f}s",
    )
    # Keep workdir on disk (user requested no cleanup)
    mark_subset_pushed(progress, subset_name, len(all_ds), total_dur)
    print(f"  ✓ {subset_name} pushed", flush=True)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Spleeter vocals align + push pipeline")
    ap.add_argument("--vid", type=int, default=None,
                    help="Process only this single VID")
    ap.add_argument("--language", default=None,
                    help="Process only this language (subset name, e.g. Konni_kma)")
    ap.add_argument("--max-chapters", type=int, default=None,
                    help="Max chapters per language (for testing)")
    ap.add_argument("--no-push", action="store_true",
                    help="Dry run (no HF push)")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel chapter processing threads (default: 1)")
    ap.add_argument("--target-repo", default=TARGET_REPO,
                    help=f"HF dataset repo (default: {TARGET_REPO})")
    ap.add_argument("--separated-root", default=SEPARATED_ROOT,
                    help=f"Path to separated vocals (default: {SEPARATED_ROOT})")
    ap.add_argument("--clean-root", default=CLEAN_ROOT,
                    help=f"Path to clean MP3s for non-flagged VIDs (default: {CLEAN_ROOT})")
    ap.add_argument("--list-languages", action="store_true",
                    help="Print discovered languages and exit")
    args = ap.parse_args()

    if not HF_TOKEN:
        print("ERROR: Set HF_TOKEN env var", flush=True)
        sys.exit(1)

    # Determine which VIDs to process
    if args.vid is not None:
        allowed_vids = {args.vid}
        if args.vid not in VERSIONS:
            print(f"ERROR: VID {args.vid} not found in VERSIONS dict", flush=True)
            sys.exit(1)
    else:
        allowed_vids = FLAGGED_VIDS

    # Discover flagged VIDs' separated WAVs
    all_chapters = discover_wavs(args.separated_root, allowed_vids)
    if not all_chapters:
        print("No separated WAV files found.", flush=True)
        sys.exit(1)

    # Also discover clean MP3s for non-flagged VIDs sharing these languages
    clean_chapters = discover_clean_mp3s(args.clean_root, set(all_chapters.keys()))
    if clean_chapters:
        print(f"Merging clean MP3s with separated WAVs ...", flush=True)
        for lang, chs in clean_chapters.items():
            if lang in all_chapters:
                existing = set((v, b, c) for v, b, c, _ in all_chapters[lang])
                for entry in chs:
                    v, b, c, p = entry
                    if (v, b, c) not in existing:
                        all_chapters[lang].append(entry)
                clean_vids = sorted(set(v for v, _, _, _ in chs))
                print(f"  {lang}: merged {len(chs)} clean chapters (VIDs={clean_vids})", flush=True)
            else:
                all_chapters[lang] = chs

    if args.list_languages:
        print(f"Discovered {len(all_chapters)} languages:")
        for lang, chapters in sorted(all_chapters.items()):
            vids = sorted(set(v for v, _, _, _ in chapters))
            flagged = sorted(set(v for v in vids if v in FLAGGED_VIDS))
            clean = sorted(set(v for v in vids if v not in FLAGGED_VIDS))
            print(f"  {lang}: {len(chapters)} chapters, flagged VIDs={flagged}, "
                  f"clean VIDs={clean}", flush=True)
        return

    # Filter by language if specified
    if args.language:
        if args.language not in all_chapters:
            print(f"ERROR: Language '{args.language}' not found. Available: "
                  f"{list(all_chapters.keys())}", flush=True)
            sys.exit(1)
        languages_to_process = {args.language: all_chapters[args.language]}
    else:
        languages_to_process = all_chapters

    # Load progress
    progress = load_progress()

    # Skip already-pushed languages, BUT re-push if we have clean MP3s to add
    for lang in list(languages_to_process.keys()):
        pushed = progress.get("subsets", {}).get(lang, {}).get("pushed")
        has_clean = any(
            (v not in FLAGGED_VIDS)
            for v, _, _, _ in languages_to_process[lang]
        )
        if pushed and not has_clean:
            del languages_to_process[lang]
            print(f"  [SKIP] {lang} already pushed, no clean VIDs to add", flush=True)
        elif pushed and has_clean:
            # Reset pushed flag so we re-push with clean data included
            progress["subsets"][lang]["pushed"] = False
            save_progress(progress)
            print(f"  [RE-PUSH] {lang}: re-processing to include clean VIDs", flush=True)

    if not languages_to_process:
        print("All languages already pushed. Nothing to do.", flush=True)
        return

    # Init aligner once
    device = "cuda" if torch.cuda.is_available() else "cpu"
    aligner = CTCAligner(device=device)
    aligner.load_model()

    total_segments = 0
    total_languages = len(languages_to_process)
    lang_idx = 0

    try:
        for language, chapters in sorted(languages_to_process.items()):
            lang_idx += 1
            print(f"\n{'#'*60}", flush=True)
            print(f"# Language {lang_idx}/{total_languages}: {language}", flush=True)
            print(f"{'#'*60}", flush=True)

            segs = process_language(
                language, chapters, aligner, progress,
                max_chapters=args.max_chapters,
                workers=args.workers,
            )
            if not segs:
                print(f"  [SKIP] No segments for {language}", flush=True)
                continue

            if args.no_push:
                print(f"  [DRY RUN] Would push {len(segs)} segments for {language}", flush=True)
                continue

            push_subset(language, segs, progress, args.target_repo)
            total_segments += len(segs)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        aligner.cleanup()

    print(f"\n{'='*60}", flush=True)
    print(f"DONE: {total_segments} total segments across {total_languages} languages", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()

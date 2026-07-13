#!/usr/bin/env python3
"""
YouVersion Bible Audio Cleaner + Speech Dataset Builder
=======================================================
Chapter-level pipeline:
  1. Fetch chapter text+audio metadata from YouVersion JSON API
  2. Download chapter MP3 (or use local copy if --local-dir given)
  3. Run Demucs to remove background music
  4. Encode cleaned audio back to MP3
  5. Force-align text -> audio (word-level)
  6. Group words by verse, extract MP3 segments
  7. Push to HuggingFace dataset repo as MP3 splits

Two data sources:
  - LOCAL mode (--local-dir): reads MP3 from pre-downloaded folders,
    still fetches verse text from YouVersion API (fast HTTP).
  - REMOTE mode (default): downloads both MP3 and text from API.

Designed to run on a shared GPU with ~21 GB VRAM budget.
"""

import argparse
import gc
import io
import json
import os
import re
import shutil
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import requests
import torch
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
DEMUCS_MODEL = "htdemucs"
ALIGN_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"

HF_TOKEN = os.environ.get("HF_TOKEN", "")
TARGET_REPO = "ghananlpcommunity/ghana-speech-cleaned"

WORK_DIR = Path("/mnt/volume_d2wey28/projects/ghana-speech-cleaned")
PROGRESS_FILE = WORK_DIR / "pipeline_progress.json"

# Version-to-language mapping
VERSIONS = {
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

ALL_BOOKS = [
    "GEN","EXO","LEV","NUM","DEU","JOS","JDG","RUT","1SA","2SA",
    "1KI","2KI","1CH","2CH","EZR","NEH","EST","JOB","PSA","PRO",
    "ECC","SNG","ISA","JER","LAM","EZK","DAN","HOS","JOL","AMO",
    "OBA","JON","MIC","NAM","HAB","ZEP","HAG","ZEC","MAL",
    "MAT","MRK","LUK","JHN","ACT","ROM","1CO","2CO","GAL","EPH",
    "PHP","COL","1TH","2TH","1TI","2TI","TIT","PHM","HEB","JAS",
    "1PE","2PE","1JN","2JN","3JN","JUD","REV",
]

BOOK_CHAPTERS = {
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

SUBSET_VERSIONS = OrderedDict()
for vid in sorted(VERSIONS.keys()):
    name, code = VERSIONS[vid]
    subset = f"{name}_{code}"
    SUBSET_VERSIONS.setdefault(subset, []).append(vid)


# ═════════════════════════════════════════════════════════════════════════════
# YOUVERSION API
# ═════════════════════════════════════════════════════════════════════════════

def fetch_chapter(version_id: int, book: str, chapter: int) -> dict | None:
    """Fetch chapter text + audio metadata from YouVersion JSON API.
    Returns {verses: [{num, usfm, text}], audio_url, reference} or None.
    """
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
            verses = _parse_verses(data["content"])
            audio_url = None
            audio_info = data.get("audio", [])
            if audio_info:
                mp3_url = audio_info[0].get("download_urls", {}).get("format_mp3_32k", "")
                if mp3_url:
                    audio_url = "https:" + mp3_url if mp3_url.startswith("//") else mp3_url
            return {"verses": verses, "audio_url": audio_url, "reference": ref, "version_id": version_id}
        except Exception as e:
            if attempt < MAX_RETRIES:
                print(f"  [WARN] Fetch failed for {ref}: {e}", flush=True)
                time.sleep(3)
            else:
                print(f"  [ERROR] Fetch failed for {ref}: {e}", flush=True)
                return None
    return None


def fetch_chapter_text_only(version_id: int, book: str, chapter: int) -> list[dict] | None:
    """Fetch only the verse text (no audio URL needed). Returns [{num, usfm, text}]."""
    data = fetch_chapter(version_id, book, chapter)
    return data["verses"] if data else None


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

def download_mp3(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, timeout=120, stream=True)
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
            return True
        except Exception as e:
            if attempt < MAX_RETRIES:
                time.sleep(3)
            else:
                print(f"    Download failed: {e}")
                return False
    return False


def decode_mp3(path: Path, sr: int = TARGET_SR) -> np.ndarray | None:
    import soundfile as sf
    try:
        data, orig_sr = sf.read(str(path))
        if data.ndim > 1:
            data = data.mean(axis=1)
        if orig_sr != sr:
            import torchaudio.functional as AF
            t = torch.from_numpy(data).float().unsqueeze(0)
            t = AF.resample(t, orig_sr, sr)
            data = t.squeeze(0).numpy()
        return data.astype(np.float32)
    except Exception as e:
        print(f"    Decode error: {e}")
        return None


def encode_mp3(audio: np.ndarray, sr: int = TARGET_SR) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="MP3", subtype="MPEG_LAYER_III")
    return buf.getvalue()


def encode_mp3_to_file(audio: np.ndarray, dest: Path, sr: int = TARGET_SR):
    import soundfile as sf
    sf.write(str(dest), audio, sr, format="MP3", subtype="MPEG_LAYER_III")


# ═════════════════════════════════════════════════════════════════════════════
# DEMUCS
# ═════════════════════════════════════════════════════════════════════════════

class DemucsCleaner:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = None

    def load_model(self):
        if self.model is not None:
            return
        from demucs.pretrained import get_model
        print(f"  Loading Demucs '{DEMUCS_MODEL}' on {self.device} ...", flush=True)
        t0 = time.time()
        self.model = get_model(DEMUCS_MODEL)
        self.model.to(self.device)
        self.model.eval()
        if self.device == "cuda":
            torch.backends.cudnn.allow_tf32 = True
        print(f"  Demucs loaded in {time.time()-t0:.1f}s", flush=True)

    def clean(self, audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
        from demucs.apply import apply_model
        audio_t = torch.from_numpy(audio).float().to(self.device)
        if audio_t.dim() == 1:
            audio_t = audio_t.unsqueeze(0)
        if audio_t.shape[0] == 1:
            audio_t = audio_t.repeat(2, 1)
        audio_t = audio_t.unsqueeze(0)
        model_sr = getattr(self.model, 'samplerate', 44100)
        if sr != model_sr:
            import torchaudio.functional as AF
            audio_t = AF.resample(audio_t, sr, model_sr)
        with torch.no_grad():
            sources = apply_model(self.model, audio_t, device=self.device,
                                  shifts=1, overlap=0.25, split=True)[0]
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

    def cleanup(self):
        self.model = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()


# ═════════════════════════════════════════════════════════════════════════════
# CTC FORCED ALIGNER (loaded once and reused across chapters)
# ═════════════════════════════════════════════════════════════════════════════

class CTCAligner:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = None
        self.tokenizer = None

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
        try:
            waveform = torch.from_numpy(audio).to(self.model.device, self.model.dtype)
            emissions, stride = generate_emissions(self.model, waveform, batch_size=32)
            tokens_starred, text_starred = preprocess_text(text, romanize=True, language=lang_code)
            segments, scores, blank = get_alignments(emissions, tokens_starred, self.tokenizer)
            spans = get_spans(tokens_starred, segments, blank)
            word_ts = postprocess_results(text_starred, spans, stride, scores)
            return word_ts
        except Exception as e:
            print(f"    Alignment failed: {e}")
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
# LOCAL DATA DISCOVERY
# ═════════════════════════════════════════════════════════════════════════════

def discover_local_subsets(local_root: str) -> dict[str, list[int]]:
    """Scan bible_speech_datasets/ for local MP3 directories.
    Returns dict mapping subset_name -> [version_ids] found locally.
    """
    root = Path(local_root)
    subsets = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        mp3_dir = folder / "mp3"
        if not mp3_dir.is_dir():
            continue
        folder_name = folder.name
        version_ids = set()
        for f in mp3_dir.glob("*.mp3"):
            parts = f.stem.split(".")
            if len(parts) >= 3:
                try:
                    version_ids.add(int(parts[-1]))
                except ValueError:
                    pass
        if version_ids:
            subsets[folder_name] = sorted(version_ids)
    return subsets


def find_local_chapter(local_root: str, folder_name: str, vid: int,
                        book: str, chapter: int) -> Path | None:
    """Find local MP3 path for a given chapter, or None."""
    # Try naming pattern: {BOOK}.{CH}.{vid}.mp3
    # Also try without vid: {BOOK}.{CH}.mp3
    base = Path(local_root) / folder_name / "mp3"
    variants = [
        base / f"{book}.{chapter}.{vid}.mp3",
        base / f"{book}.{chapter}.mp3",
        base / f"{book}.{chapter}.{vid}.MP3",
    ]
    for p in variants:
        if p.exists():
            return p
    return None


# ═════════════════════════════════════════════════════════════════════════════
# CHAPTER PROCESSING (core per-chapter logic)
# ═════════════════════════════════════════════════════════════════════════════

def align_and_segment(audio: np.ndarray, verses: list[dict],
                       aligner: CTCAligner, lang_code: str,
                       vid: int, ref: str) -> list[dict]:
    """Align full chapter audio to verse text, return HF-compatible segment dicts."""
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
# SUBSET PROCESSING (one language)
# ═════════════════════════════════════════════════════════════════════════════

def process_subset(subset_name: str, version_ids: list[int],
                   demucs: DemucsCleaner, aligner: CTCAligner,
                   progress: dict, local_root: str | None = None,
                   max_chapters: int | None = None,
                   no_demucs: bool = False) -> list[dict]:
    """Process one language. Returns list of segment dicts."""
    print(f"\n{'='*60}")
    print(f"  Subset: {subset_name}  (versions: {version_ids})")
    print(f"{'='*60}")

    all_segments = []
    subset_dir = WORK_DIR / subset_name
    n_chapters_done = 0

    for vid in version_ids:
        version_dir = subset_dir / str(vid)

        for book in ALL_BOOKS:
            n_ch = BOOK_CHAPTERS[book]

            for ch in range(1, n_ch + 1):
                ref = f"{book}.{ch}"
                chapter_key = f"{vid}:{ref}"
                d = progress["subsets"].get(subset_name, {}).get("done", [])
                if chapter_key in d:
                    continue

                if max_chapters and n_chapters_done >= max_chapters:
                    return all_segments

                ch_dir = version_dir / book / str(ch)
                raw_path = ch_dir / "raw.mp3"
                cleaned_path = ch_dir / "cleaned.mp3"

                print(f"  [{vid}] {ref}: ", end="", flush=True)

                # ── Text: fetch verses from YouVersion API ──
                verses = fetch_chapter_text_only(vid, book, ch)
                if not verses:
                    print("no text ✗")
                    continue

                # ── Audio source ──
                local_mp3 = None
                if local_root:
                    local_mp3 = find_local_chapter(local_root, subset_name, vid, book, ch)

                if local_mp3 and not raw_path.exists():
                    # Copy local MP3 to work dir
                    ch_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local_mp3, raw_path)
                    print("local ", end="", flush=True)
                elif not local_mp3 and not raw_path.exists():
                    # Download from YouVersion API
                    ch_data = fetch_chapter(vid, book, ch)
                    if not ch_data or not ch_data["audio_url"]:
                        print("no api audio")
                        continue
                    print("dl…", end="", flush=True)
                    if not download_mp3(ch_data["audio_url"], raw_path):
                        print("fail")
                        continue
                else:
                    if raw_path.exists():
                        print("      ", end="", flush=True)
                    else:
                        # local_mp3 exists but raw_path doesn't, copy it
                        ch_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(local_mp3, raw_path)
                        print("copy ", end="", flush=True)

                # ── Demucs ──
                if not cleaned_path.exists():
                    if no_demucs:
                        shutil.copy2(raw_path, cleaned_path)
                        print("skip→", end="", flush=True)
                    else:
                        print("demucs…", end="", flush=True)
                        audio = decode_mp3(raw_path)
                        if audio is None:
                            print("decode fail")
                            continue
                        cleaned = demucs.clean(audio)
                        encode_mp3_to_file(cleaned, cleaned_path)
                        print(f"{len(audio)//TARGET_SR}s→", end="", flush=True)
                else:
                    print("        ", end="", flush=True)

                # ── Align + segment ──
                audio = decode_mp3(cleaned_path)
                if audio is None:
                    print("decode fail")
                    continue

                lang_code = VERSIONS[vid][1]
                segs = align_and_segment(audio, verses, aligner, lang_code, vid, ref)
                if segs:
                    all_segments.extend(segs)
                    print(f"{len(segs)}v ✓")
                else:
                    print("align fail ✗")

                mark_chapter_done(progress, subset_name, chapter_key)
                n_chapters_done += 1

                if len(all_segments) % 50 == 0 and all_segments:
                    gc.collect()

    return all_segments


# ═════════════════════════════════════════════════════════════════════════════
# HF PUSH
# ═════════════════════════════════════════════════════════════════════════════

def push_subset(subset_name: str, segments: list[dict], progress: dict):
    if not segments:
        print(f"  [SKIP] No segments for {subset_name}")
        return
    total_dur = sum(s["duration"] for s in segments)
    print(f"\n  Building dataset for {subset_name}: {len(segments)} segs, "
          f"{total_dur:.1f}s", flush=True)

    ds = Dataset.from_list(segments)
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
    api = HfApi(token=HF_TOKEN)
    try:
        api.create_repo(TARGET_REPO, repo_type="dataset", exist_ok=True)
    except Exception:
        pass
    print(f"  Pushing to {TARGET_REPO}/{subset_name} ...", flush=True)
    DatasetDict({"train": ds}).push_to_hub(
        TARGET_REPO, config_name=subset_name, token=HF_TOKEN,
        commit_message=f"Demucs-cleaned {subset_name}: {len(segments)} segs, {total_dur:.1f}s",
    )
    shutil.rmtree(WORK_DIR / subset_name, ignore_errors=True)
    mark_subset_pushed(progress, subset_name, len(segments), total_dur)
    print(f"  ✓ {subset_name} pushed", flush=True)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="YouVersion Bible audio cleaner + aligner + push")
    ap.add_argument("--subset", default=None, help="Process only this subset")
    ap.add_argument("--max-chapters", type=int, default=None,
                    help="Max chapters per version (for testing)")
    ap.add_argument("--no-demucs", action="store_true", help="Skip Demucs")
    ap.add_argument("--no-push", action="store_true", help="Dry run (no push)")
    ap.add_argument("--local-dir", default=None,
                    help="Path to bible_speech_datasets/ for local MP3+txt")
    ap.add_argument("--list-subsets", action="store_true",
                    help="Print available subsets and exit")
    args = ap.parse_args()

    if args.list_subsets:
        if args.local_dir:
            local = discover_local_subsets(args.local_dir)
            print("Local subsets found:")
            for s, vids in sorted(local.items()):
                print(f"  {s}: versions {vids}")
        print("\nAll configured subsets:")
        for s, vids in SUBSET_VERSIONS.items():
            print(f"  {s}: versions {vids}")
        return

    if not HF_TOKEN:
        print("ERROR: Set HF_TOKEN env var")
        sys.exit(1)

    progress = load_progress()

    # Determine subsets to process
    if args.local_dir:
        local_subsets = discover_local_subsets(args.local_dir)
        # Only use locally-found subsets that also exist in VERSIONS mapping
        subsets_to_process = []
        for folder_name, vids in local_subsets.items():
            matched_vids = [v for v in vids if v in VERSIONS]
            if matched_vids:
                name, code = VERSIONS[matched_vids[0]]
                subset = f"{name}_{code}"
                if subset not in subsets_to_process:
                    subsets_to_process.append(subset)
            else:
                # Try finding the subset by folder name
                if folder_name in SUBSET_VERSIONS:
                    subsets_to_process.append(folder_name)
        print(f"Discovered {len(subsets_to_process)} local subsets")
    else:
        subsets_to_process = list(SUBSET_VERSIONS.keys())

    if args.subset:
        if args.subset not in subsets_to_process and args.subset not in SUBSET_VERSIONS:
            print(f"Unknown subset: {args.subset}")
            sys.exit(1)
        subsets_to_process = [args.subset]

    # Skip already-pushed
    subsets_to_process = [
        s for s in subsets_to_process
        if not progress.get("subsets", {}).get(s, {}).get("pushed")
    ]

    if not subsets_to_process:
        print("All subsets already pushed. Nothing to do.")
        return

    # Init once
    demucs = DemucsCleaner(device="cuda")
    demucs.load_model()
    aligner = CTCAligner(device="cuda")
    aligner.load_model()

    total_segments = 0
    try:
        for subset_name in subsets_to_process:
            vids = SUBSET_VERSIONS.get(subset_name, [])
            if not vids and args.local_dir:
                vids = discover_local_subsets(args.local_dir).get(subset_name, [])
            segs = process_subset(
                subset_name, vids, demucs, aligner, progress,
                local_root=args.local_dir,
                max_chapters=args.max_chapters,
                no_demucs=args.no_demucs,
            )
            if not segs:
                print(f"  [SKIP] No segments for {subset_name}")
                continue
            if args.no_push:
                print(f"  [DRY RUN] Would push {len(segs)} segments for {subset_name}")
                continue
            push_subset(subset_name, segs, progress)
            total_segments += len(segs)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        aligner.cleanup()
        demucs.cleanup()

    print(f"\n{'='*60}")
    print(f"DONE: {total_segments} total segments")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

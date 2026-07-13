#!/usr/bin/env python3
"""
Acquire chapter MP3s for ghana-speech versions, detect background music
via sherpa-onnx Spleeter, and route flagged versions to a
needs_separation/ folder for further processing.

Modes:
  1. Normal: download ALL chapters for each version, detect, route
  2. --backfill: use existing detection CSV (spleeter_detection_results.csv)
     to sort already-downloaded files
  3. --version N: process only a single version ID

Routing: if mean music_ratio > threshold → needs_separation/, else → clean/

Usage:
    python download_music_check_samples.py
    python download_music_check_samples.py --backfill
    python download_music_check_samples.py --version 2421
    python download_music_check_samples.py --threshold 0.300
    python download_music_check_samples.py --backfill --threshold 0.300
"""

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import numpy as np
import requests

warnings.filterwarnings("ignore")

# ─── YouVersion API ───────────────────────────────────────────────────────────
CHAPTER_API = "https://nodejs.bible.com/api/bible/chapter/3.1"
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json",
}
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

# ─── Version → Language mapping ──────────────────────────────────────────────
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
    "GEN", "EXO", "LEV", "NUM", "DEU", "JOS", "JDG", "RUT", "1SA", "2SA",
    "1KI", "2KI", "1CH", "2CH", "EZR", "NEH", "EST", "JOB", "PSA", "PRO",
    "ECC", "SNG", "ISA", "JER", "LAM", "EZK", "DAN", "HOS", "JOL", "AMO",
    "OBA", "JON", "MIC", "NAM", "HAB", "ZEP", "HAG", "ZEC", "MAL",
    "MAT", "MRK", "LUK", "JHN", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH",
    "PHP", "COL", "1TH", "2TH", "1TI", "2TI", "TIT", "PHM", "HEB", "JAS",
    "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV",
]

BOOK_CHAPTERS = {
    "GEN": 50, "EXO": 40, "LEV": 27, "NUM": 36, "DEU": 34, "JOS": 24, "JDG": 21,
    "RUT": 4, "1SA": 31, "2SA": 24, "1KI": 22, "2KI": 25, "1CH": 29, "2CH": 36,
    "EZR": 10, "NEH": 13, "EST": 10, "JOB": 42, "PSA": 150, "PRO": 31, "ECC": 12,
    "SNG": 8, "ISA": 66, "JER": 52, "LAM": 5, "EZK": 48, "DAN": 12, "HOS": 14,
    "JOL": 3, "AMO": 9, "OBA": 1, "JON": 4, "MIC": 7, "NAM": 3, "HAB": 3, "ZEP": 3,
    "HAG": 2, "ZEC": 14, "MAL": 4,
    "MAT": 28, "MRK": 16, "LUK": 24, "JHN": 21, "ACT": 28, "ROM": 16, "1CO": 16,
    "2CO": 13, "GAL": 6, "EPH": 6, "PHP": 4, "COL": 4, "1TH": 5, "2TH": 3, "1TI": 6,
    "2TI": 4, "TIT": 3, "PHM": 1, "HEB": 13, "JAS": 5, "1PE": 5, "2PE": 3, "1JN": 5,
    "2JN": 1, "3JN": 1, "JUD": 1, "REV": 22,
}

OT_BOOKS = set(BOOK_CHAPTERS.keys()) - {
    "MAT", "MRK", "LUK", "JHN", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH",
    "PHP", "COL", "1TH", "2TH", "1TI", "2TI", "TIT", "PHM", "HEB", "JAS",
    "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV",
}

BASE_DIR = Path(__file__).resolve().parent
LOCAL_DATASETS = BASE_DIR / "bible_speech_datasets"
SAMPLE_DIR = BASE_DIR / "music_check_samples"
CLEAN_DIR = SAMPLE_DIR / "clean"
FLAGGED_DIR = SAMPLE_DIR / "needs_separation"
MODEL_DIR = BASE_DIR / "spleeter_model"
DETECTION_CSV = SAMPLE_DIR / "spleeter_detection_results.csv"

_print_lock = Lock()
_VID_LANGS = {}


def tprint(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


def subset_folder(name: str, code: str) -> str:
    return f"{name}_{code}"


def load_testament_status() -> dict:
    path = LOCAL_DATASETS / "testament_status.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def get_expected_chapters(vid: int, status: dict) -> list[str]:
    chapters = []
    info = status.get(str(vid), {})
    has_ot = info.get("ot", False)
    has_nt = info.get("nt", False)
    if not has_ot and not has_nt:
        return chapters
    for book in ALL_BOOKS:
        is_ot = book in OT_BOOKS
        if is_ot and not has_ot:
            continue
        if not is_ot and not has_nt:
            continue
        n_ch = BOOK_CHAPTERS[book]
        for ch in range(1, n_ch + 1):
            chapters.append(f"{book}.{ch}")
    return chapters


def all_chapter_refs(all_chapters: list[str]) -> list[str]:
    return list(all_chapters)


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
                tprint(f"    Download failed: {e}")
                return False
    return False


def fetch_audio_url(vid: int, book: str, ch: int) -> str | None:
    ref = f"{book}.{ch}"
    url = f"{CHAPTER_API}?id={vid}&reference={ref}"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
            if r.status_code != 200:
                time.sleep(2)
                continue
            data = r.json()
            audio_info = data.get("audio", [])
            if audio_info:
                mp3_url = audio_info[0].get("download_urls", {}).get("format_mp3_32k", "")
                if mp3_url:
                    return "https:" + mp3_url if mp3_url.startswith("//") else mp3_url
            return None
        except Exception:
            if attempt < MAX_RETRIES:
                time.sleep(3)
            else:
                return None
    return None


def find_local_mp3(vid: int, ref: str) -> Path | None:
    lang_name, lang_code = VERSIONS[vid]
    folder_name = subset_folder(lang_name, lang_code)
    mp3_path = LOCAL_DATASETS / folder_name / "mp3" / f"{ref}.{vid}.mp3"
    return mp3_path if mp3_path.exists() else None


# ─── Spleeter detection (single-worker scope) ────────────────────────────────
_SEPARATOR = None


def init_spleeter(model_dir: str):
    global _SEPARATOR
    import sherpa_onnx
    model_path = Path(model_dir) / "sherpa-onnx-spleeter-2stems-fp16"
    config = sherpa_onnx.OfflineSourceSeparationConfig(
        model=sherpa_onnx.OfflineSourceSeparationModelConfig(
            spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(
                vocals=str(model_path / "vocals.fp16.onnx"),
                accompaniment=str(model_path / "accompaniment.fp16.onnx"),
            ),
            num_threads=1,
            debug=False,
            provider="cpu",
        )
    )
    _SEPARATOR = sherpa_onnx.OfflineSourceSeparation(config)


def _spleeter_music_ratio(filepath: str, seconds: int = 10) -> float:
    import soundfile as sf
    samples, sr = sf.read(filepath, dtype="float32", always_2d=True)
    max_s = int(sr * seconds)
    if samples.shape[0] > max_s:
        samples = samples[:max_s]
    if samples.shape[1] == 1:
        samples = np.repeat(samples, 2, axis=1)
    samples = np.ascontiguousarray(np.transpose(samples))
    if samples.shape[1] < sr * 2:
        return 0.0
    output = _SEPARATOR.process(sample_rate=sr, samples=samples)
    v = output.stems[0].data
    a = output.stems[1].data
    v_e = float(np.sum(v ** 2)) + 1e-10
    a_e = float(np.sum(a ** 2)) + 1e-10
    return a_e / (v_e + a_e)


def detect_and_route_version(version_dir: Path, model_dir: Path, threshold: float,
                              workers: int = 8) -> tuple[str, float, int, int]:
    """Run Spleeter detection on all MP3s in version_dir, compute mean ratio,
    move files to clean/ or needs_separation/.
    Returns (label, mean_ratio, n_files, n_flagged)."""
    files = sorted(version_dir.glob("*.mp3"))
    if not files:
        return version_dir.name, 0.0, 0, 0

    label = version_dir.name
    work_args = [(str(fp), 10) for fp in files]
    ratios = []

    def _detect_one(arg):
        fp, sec = arg
        try:
            return _spleeter_music_ratio(fp, sec)
        except Exception:
            return -1.0

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=init_spleeter,
        initargs=(str(model_dir),),
    ) as pool:
        futures = {pool.submit(_detect_one, w): w for w in work_args}
        for fut in as_completed(futures):
            r = fut.result()
            if r >= 0:
                ratios.append(r)

    if not ratios:
        return label, 0.0, len(files), 0

    mean_ratio = float(np.mean(ratios))
    n_flagged = sum(1 for r in ratios if r >= threshold * 0.5)
    needs_sep = mean_ratio >= threshold

    dest_root = FLAGGED_DIR if needs_sep else CLEAN_DIR
    dest_dir = dest_root / label
    dest_dir.mkdir(parents=True, exist_ok=True)

    moved = 0
    for fp in files:
        shutil.move(str(fp), str(dest_dir / fp.name))
        moved += 1

    rmdir_if_empty(version_dir)

    status = "FLAGGED" if needs_sep else "CLEAN"
    tprint(f"  [{status:7s}] {label:30s} mean={mean_ratio:.4f}  "
           f"({n_flagged}/{len(ratios)} samples, {moved} files)")

    return label, mean_ratio, len(ratios), n_flagged


def rmdir_if_empty(path: Path):
    try:
        if path.exists() and not any(path.iterdir()):
            path.rmdir()
    except (OSError, StopIteration):
        pass


# ─── Backfill from existing CSV ──────────────────────────────────────────────

def backfill_from_csv(threshold: float):
    """Use spleeter_detection_results.csv to sort existing files."""
    if not DETECTION_CSV.exists():
        tprint(f"ERROR: {DETECTION_CSV} not found. Run spleeter_detect.py first.")
        sys.exit(1)

    tprint(f"Reading {DETECTION_CSV} ...")
    vid_ratios = defaultdict(list)
    vid_name = {}
    with open(DETECTION_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = int(row["version_id"])
            ratio = float(row["music_ratio"])
            if ratio >= 0:
                vid_ratios[vid].append(ratio)
                if vid not in vid_name:
                    vid_name[vid] = row.get("language", f"vid_{vid}")

    tprint(f"Computing per-VID means ...")
    flagged_vids = set()
    vid_mean = {}
    for vid, ratios in vid_ratios.items():
        mean_r = float(np.mean(ratios))
        vid_mean[vid] = mean_r
        if mean_r >= threshold:
            flagged_vids.add(vid)

    tprint(f"  {len(flagged_vids)} VIDs flagged (mean >= {threshold})")

    # Walk all language folders in SAMPLE_DIR (flat), move files
    tprint(f"Sorting files in {SAMPLE_DIR} ...")
    all_files = list(SAMPLE_DIR.glob("*/*.mp3"))
    tprint(f"  Found {len(all_files)} MP3 files")

    moved = 0
    for fp in all_files:
        try:
            vid = int(fp.stem.rsplit(".", 1)[-1])
        except (ValueError, IndexError):
            continue
        if vid in flagged_vids:
            dest = FLAGGED_DIR / fp.parent.name / fp.name
        else:
            dest = CLEAN_DIR / fp.parent.name / fp.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(fp), str(dest))
        moved += 1

    # Clean up empty dirs
    for d in sorted(SAMPLE_DIR.iterdir()):
        if d.is_dir() and d.name not in ("clean", "needs_separation", "separated"):
            rmdir_if_empty(d)

    tprint(f"\nSorted {moved} files ({len(flagged_vids)} flagged VIDs -> "
           f"{FLAGGED_DIR}, {len(vid_ratios) - len(flagged_vids)} clean -> {CLEAN_DIR})")

    # Summary
    tprint(f"\n{'='*70}")
    tprint(f"BACKFILL SUMMARY  (threshold >= {threshold})")
    tprint(f"{'='*70}")
    tprint(f"{'VID':>5s} {'Language':32s} {'Files':>7s} {'Mean Ratio':>10s}  Status")
    tprint("-" * 70)
    for vid in sorted(vid_mean.keys()):
        n_files = len(vid_ratios[vid])
        mean_r = vid_mean[vid]
        status = "◈ FLAGGED" if vid in flagged_vids else "✓ clean"
        tprint(f"{vid:5d} {vid_name[vid]:32s} {n_files:7d} {mean_r:10.4f}  {status}")
    tprint("-" * 70)
    tprint(f"Total: {sum(len(v) for v in vid_ratios.values())} files, "
           f"{len(flagged_vids)} flagged, {len(vid_ratios) - len(flagged_vids)} clean")


# ─── Main acquisition + detection (for new runs) ─────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Acquire chapter MP3s, detect music via Spleeter, route to clean/needs_separation")
    ap.add_argument("--workers", type=int, default=4, help="Download threads (default: 4)")
    ap.add_argument("--detect-workers", type=int, default=8,
                    help="Spleeter workers (default: 8)")
    ap.add_argument("--dry-run", action="store_true", help="List what would be done")
    ap.add_argument("--threshold", type=float, default=0.300,
                    help="Music ratio threshold for flagging (default: 0.300)")
    ap.add_argument("--version", type=int, default=None,
                    help="Only process a specific version ID")
    ap.add_argument("--backfill", action="store_true",
                    help="Sort existing files using detection CSV (no download)")
    args = ap.parse_args()

    if args.backfill:
        backfill_from_csv(args.threshold)
        return

    status = load_testament_status()

    # Build work list
    work = []
    version_info = []

    for vid, (name, code) in sorted(VERSIONS.items(), key=lambda x: x[0]):
        if args.version and vid != args.version:
            continue
        chapters = get_expected_chapters(vid, status)
        if not chapters:
            continue
        label = subset_folder(name, code)
        refs = all_chapter_refs(chapters)
        for ref in refs:
            local_path = find_local_mp3(vid, ref)
            source = ("local", local_path) if local_path else ("api", None)
            work.append((vid, label, ref, source))
        version_info.append((vid, label, len(chapters)))

    local_count = sum(1 for _, _, _, s in work if s[0] == "local")
    api_count = sum(1 for _, _, _, s in work if s[0] == "api")

    tprint(f"{'Vid':>5s} {'Language':30s} {'Chapters':>9s}")
    tprint("-" * 50)
    for vid, label, n_ch in version_info:
        tprint(f"{vid:5d} {label:30s} {n_ch:9d}")
    tprint("-" * 50)
    tprint(f"\nTotal: {len(work)} chapters ({local_count} local copy, {api_count} download) "
           f"across {len(version_info)} versions")

    if args.dry_run:
        tprint("\nDRY RUN — first 25:")
        for vid, label, ref, src in work[:25]:
            src_label = "LOCAL" if src[0] == "local" else "API  "
            tprint(f"  [{vid:4d}] {label:30s} {ref:15s} ({src_label})")
        if len(work) > 25:
            tprint(f"  ... and {len(work) - 25} more")
        return

    # Phase 1: acquire files
    tprint(f"\n{'='*60}")
    tprint(f"Acquiring {len(work)} samples ({local_count} local, {api_count} download)")
    tprint(f"{'='*60}")

    temp_dir = SAMPLE_DIR / ".acquiring"
    temp_dir.mkdir(parents=True, exist_ok=True)

    done_count = copy_count = fail_count = no_audio_count = 0
    t0 = time.time()

    def acquire_one(vid, label, ref, source):
        dest = temp_dir / label / f"{ref}.{vid}.mp3"
        if dest.exists():
            return "exists", ref
        if source[0] == "local":
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source[1], dest)
            return "copy", ref
        book, ch = ref.split(".")
        audio_url = fetch_audio_url(vid, book, int(ch))
        if not audio_url:
            return "no_audio", ref
        if download_mp3(audio_url, dest):
            return "done", ref
        return "fail", ref

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(acquire_one, vid, label, ref, src):
                   (vid, ref) for vid, label, ref, src in work}
        for fut in as_completed(futures):
            status_str, ref = fut.result()
            if status_str == "done":
                done_count += 1
            elif status_str in ("copy", "exists"):
                copy_count += 1
            elif status_str == "no_audio":
                no_audio_count += 1
                tprint(f"  [NO AUDIO] [{vid}] {ref}")
            else:
                fail_count += 1
                tprint(f"  [FAIL] [{vid}] {ref}")
            processed = copy_count + done_count + no_audio_count + fail_count
            if processed % 50 == 0:
                elapsed = time.time() - t0
                tprint(f"  [{processed}/{len(work)}] {done_count} dl + {copy_count} copy, "
                       f"{elapsed:.0f}s")

    elapsed = time.time() - t0
    tprint(f"\nAcquisition complete in {elapsed:.0f}s")
    tprint(f"  Downloaded: {done_count}, Copied: {copy_count}, No audio: {no_audio_count}, Fail: {fail_count}")

    # Phase 2: detect and route each version
    tprint(f"\n{'='*60}")
    tprint(f"Running Spleeter detection and routing ...")
    tprint(f"{'='*60}")

    version_folders = sorted({temp_dir / label for _, label, _, _ in work})
    version_folders = [d for d in version_folders if d.is_dir() and any(d.glob("*.mp3"))]

    summary = []
    for vdir in version_folders:
        label, mean_r, nf, nfl = detect_and_route_version(
            vdir, MODEL_DIR, args.threshold, args.detect_workers)
        if nf > 0:
            summary.append((label, mean_r, nf, nfl))

    tprint(f"\n{'='*70}")
    tprint(f"RESULTS  (threshold >= {args.threshold})")
    tprint(f"{'='*70}")
    tprint(f"{'Language':32s} {'Files':>6s} {'Mean Ratio':>10s}  Status")
    tprint("-" * 70)
    flagged = [s for s in summary if s[1] >= args.threshold]
    clean = [s for s in summary if s[1] < args.threshold]
    for label, mean_r, nf, _ in flagged:
        tprint(f"  ◈ {label:30s} {nf:6d} {mean_r:10.4f}  → needs_separation/")
    for label, mean_r, nf, _ in clean:
        tprint(f"  ✓ {label:30s} {nf:6d} {mean_r:10.4f}  → clean/")
    tprint("-" * 70)
    tprint(f"  {len(flagged)} flagged, {len(clean)} clean")

    # Clean up temp dir
    rmdir_if_empty(temp_dir)


if __name__ == "__main__":
    main()

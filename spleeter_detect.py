#!/usr/bin/env python3
"""
Detect background music in MP3 samples using sherpa-onnx Spleeter.
Only detects — does not save separated stems.
One Spleeter instance per worker, created once at startup.

Usage:
    python spleeter_detect.py --workers 10
    python spleeter_detect.py --threshold 0.15 --seconds 10 --resume
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

_SEPARATOR = None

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

OT_BOOKS = {
    "GEN", "EXO", "LEV", "NUM", "DEU", "JOS", "JDG", "RUT", "1SA", "2SA",
    "1KI", "2KI", "1CH", "2CH", "EZR", "NEH", "EST", "JOB", "PSA", "PRO",
    "ECC", "SNG", "ISA", "JER", "LAM", "EZK", "DAN", "HOS", "JOL", "AMO",
    "OBA", "JON", "MIC", "NAM", "HAB", "ZEP", "HAG", "ZEC", "MAL",
}

NT_BOOKS = {
    "MAT", "MRK", "LUK", "JHN", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH",
    "PHP", "COL", "1TH", "2TH", "1TI", "2TI", "TIT", "PHM", "HEB", "JAS",
    "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV",
}


def get_testament(book):
    if book in OT_BOOKS:
        return "OT"
    if book in NT_BOOKS:
        return "NT"
    return "unknown"


def get_language(vid):
    info = VERSIONS.get(vid)
    if info:
        return f"{info[0]}_{info[1]}"
    return "Unknown_unk"


def init_worker(model_dir: str):
    """Called once per worker process to create a shared Spleeter separator."""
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


def detect_music_worker(filepath, seconds=10):
    """Detect music using the pre-created global separator."""
    import soundfile as sf
    try:
        samples, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
        max_samples = int(sr * seconds)
        if samples.shape[0] > max_samples:
            samples = samples[:max_samples]
        if samples.shape[1] == 1:
            samples = np.repeat(samples, 2, axis=1)
        samples = np.ascontiguousarray(np.transpose(samples))
    except Exception as e:
        return None, str(e)

    if samples.shape[1] < sr * 2:
        return 0.0, "too_short"

    try:
        output = _SEPARATOR.process(sample_rate=sr, samples=samples)
    except Exception as e:
        return None, f"spleeter_error: {e}"

    vocals = output.stems[0].data
    accomp = output.stems[1].data

    v_energy = float(np.sum(vocals ** 2)) + 1e-10
    a_energy = float(np.sum(accomp ** 2)) + 1e-10
    total = v_energy + a_energy
    music_ratio = a_energy / total

    return music_ratio, None


def process_file(args):
    fp, seconds, threshold = args
    m = re.match(r"([A-Z0-9]+)\.(\d+)\.(\d+)", fp.stem)
    if not m:
        return None
    book = m.group(1)
    chapter = int(m.group(2))
    vid = int(m.group(3))

    music_ratio, err = detect_music_worker(fp, seconds)
    if music_ratio is None:
        return {
            "sample_id": fp.stem,
            "language": get_language(vid),
            "version_id": vid,
            "book": book, "chapter": chapter,
            "testament": get_testament(book),
            "music_ratio": -1.0,
            "has_music": False,
            "error": err,
        }

    has_music = music_ratio >= threshold
    return {
        "sample_id": fp.stem,
        "language": get_language(vid),
        "version_id": vid,
        "book": book, "chapter": chapter,
        "testament": get_testament(book),
        "music_ratio": round(music_ratio, 4),
        "has_music": has_music,
        "error": "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    PROJECT_DIR = Path(__file__).resolve().parent
    SAMPLE_DIR = PROJECT_DIR / "music_check_samples"
    MODEL_DIR = PROJECT_DIR / "spleeter_model"
    OUTPUT_CSV = SAMPLE_DIR / "spleeter_detection_results.csv"
    OUTPUT_JSON = SAMPLE_DIR / "spleeter_detection_results.json"

    all_files = sorted(SAMPLE_DIR.rglob("*.mp3"))
    print(f"Found {len(all_files)} MP3 files", flush=True)

    results = []
    done_ids = set()
    if args.resume and OUTPUT_JSON.exists():
        with open(OUTPUT_JSON) as f:
            results = json.load(f)
        done_ids = {r["sample_id"] for r in results}
        print(f"[resume] {len(done_ids)} already done", flush=True)

    todo = [f for f in all_files if f.stem not in done_ids]
    print(f"To process: {len(todo)}", flush=True)
    if not todo:
        print("Nothing to do.", flush=True)
        _save(results, OUTPUT_CSV, OUTPUT_JSON)
        _summary(results, args.threshold)
        return

    work_args = [(fp, args.seconds, args.threshold) for fp in todo]
    t0 = time.time()
    music_count = 0
    errors = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(MODEL_DIR),),
    ) as pool:
        futures = {pool.submit(process_file, a): i for i, a in enumerate(work_args)}
        for fut in as_completed(futures):
            r = fut.result()
            if r is None:
                continue
            results.append(r)
            if r.get("error"):
                errors += 1
            if r.get("has_music"):
                music_count += 1

            done = len(results)
            if done % 500 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (len(todo) - done) / rate if rate > 0 else 0
                print(f"  [{done}/{len(todo)}] {errors} err, {music_count} music, "
                      f"{rate:.1f} f/s, ETA {eta:.0f}s", flush=True)
                _save(results, OUTPUT_CSV, OUTPUT_JSON)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s ({elapsed/60:.1f} min)", flush=True)
    print(f"  Music flagged: {music_count}/{len(todo)} ({100*music_count/len(todo):.1f}%)", flush=True)
    print(f"  Errors: {errors}", flush=True)

    _save(results, OUTPUT_CSV, OUTPUT_JSON)
    _summary(results, args.threshold)


def _save(results, csv_path, json_path):
    if not results:
        return
    fieldnames = [
        "sample_id", "language", "version_id", "book", "chapter",
        "testament", "music_ratio", "has_music", "error",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)


def _summary(results, threshold):
    agg = defaultdict(lambda: {"ot": [], "nt": [], "total": 0})
    for r in results:
        key = f"{r['language']} (vid={r['version_id']})"
        agg[key]["total"] += 1
        t = r.get("testament", "unknown")
        if t == "OT":
            agg[key]["ot"].append(r.get("music_ratio", 0))
        elif t == "NT":
            agg[key]["nt"].append(r.get("music_ratio", 0))

    print(f"\n{'='*80}", flush=True)
    print(f"SUMMARY BY VERSION  (music_ratio >= {threshold})", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"{'Version':40s} {'Files':>6s} {'OT mean':>8s} {'OT>thr':>7s} "
          f"{'NT mean':>8s} {'NT>thr':>7s}", flush=True)
    print("-" * 80, flush=True)

    flagged = []
    clean = []
    for key in sorted(agg.keys()):
        v = agg[key]
        ot_mean = np.mean(v["ot"]) if v["ot"] else None
        nt_mean = np.mean(v["nt"]) if v["nt"] else None
        ot_flag = np.mean(v["ot"]) >= threshold if v["ot"] else False
        nt_flag = np.mean(v["nt"]) >= threshold if v["nt"] else False
        ot_s = f"{ot_mean:.3f}" if ot_mean is not None else "-"
        nt_s = f"{nt_mean:.3f}" if nt_mean is not None else "-"
        ot_f = " ◈" if ot_flag else "  "
        nt_f = " ◈" if nt_flag else "  "
        print(f"{key:40s} {v['total']:>6d} {ot_s:>8s} {ot_f:>7s} "
              f"{nt_s:>8s} {nt_f:>7s}", flush=True)
        if ot_flag or nt_flag:
            flagged.append(key)
        else:
            clean.append(key)

    print("=" * 80, flush=True)
    print(f"\nFlagged ({len(flagged)}):", flush=True)
    for k in flagged:
        print(f"  ◈ {k}", flush=True)
    print(f"\nClean ({len(clean)}):", flush=True)
    for k in clean:
        print(f"  ✓ {k}", flush=True)


if __name__ == "__main__":
    main()

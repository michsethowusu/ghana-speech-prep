#!/usr/bin/env python3
"""
Detect background music in MP3 samples using Demucs source separation.
Only detects — does not save separated stems.

Usage:
    python demucs_detect.py
    python demucs_detect.py --threshold 0.15 --seconds 15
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
from pathlib import Path

import numpy as np
import torch
import librosa
from demucs import pretrained
from demucs.apply import apply_model

warnings.filterwarnings("ignore")

SAMPLE_DIR = Path(__file__).resolve().parent / "music_check_samples"
OUTPUT_CSV = SAMPLE_DIR / "demucs_detection_results.csv"
OUTPUT_JSON = SAMPLE_DIR / "demucs_detection_results.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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


def load_model(model_name="htdemucs"):
    print(f"Loading Demucs model '{model_name}' on {DEVICE}...", flush=True)
    t0 = time.time()
    model = pretrained.get_model(model_name)
    model.to(DEVICE)
    model.eval()
    print(f"Model loaded in {time.time() - t0:.1f}s", flush=True)
    return model


def detect_music(model, audio_path, sec=15):
    """Run Demucs on audio file, return music_ratio (0-1) and boolean."""
    try:
        y, sr = librosa.load(audio_path, sr=44100, mono=False, duration=sec)
    except Exception as e:
        return None, str(e)

    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    if y.shape[0] == 1:
        y = np.concatenate([y, y], axis=0)
    if y.shape[-1] < sr * 2:
        return 0.0, "too_short"

    wav = torch.from_numpy(y[np.newaxis, :, :]).float().to(DEVICE)

    with torch.no_grad():
        try:
            sources = apply_model(model, wav, device=DEVICE, shifts=1, overlap=0.25, split=True)
        except Exception as e:
            return None, f"demucs_error: {e}"

    # sources: (1, 4, 1, T) -> drums=0, bass=1, other=2, vocals=3
    s = sources[0].cpu().numpy()
    eps = 1e-10

    vocals_energy = float(np.sum(s[3] ** 2)) + eps
    music_energy = float(np.sum(s[0] ** 2) + np.sum(s[1] ** 2) + np.sum(s[2] ** 2)) + eps
    total_energy = vocals_energy + music_energy
    music_ratio = music_energy / total_energy

    return music_ratio, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.15,
                    help="Music ratio threshold (default: 0.15)")
    ap.add_argument("--seconds", type=int, default=15,
                    help="Seconds to analyze per file (default: 15)")
    ap.add_argument("--model", default="htdemucs",
                    help="Demucs model name (default: htdemucs)")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from existing partial results")
    args = ap.parse_args()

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
        return

    model = load_model(args.model)

    t0 = time.time()
    errors = 0
    music_count = 0

    for i, fp in enumerate(todo):
        m = re.match(r"([A-Z0-9]+)\.(\d+)\.(\d+)", fp.stem)
        if not m:
            continue
        book = m.group(1)
        chapter = int(m.group(2))
        vid = int(m.group(3))

        music_ratio, err = detect_music(model, str(fp), args.seconds)
        if music_ratio is None:
            errors += 1
            r = {
                "sample_id": fp.stem,
                "language": get_language(vid),
                "version_id": vid,
                "book": book, "chapter": chapter,
                "testament": get_testament(book),
                "music_ratio": -1.0,
                "has_music": False,
                "error": err,
            }
        else:
            has_music = music_ratio >= args.threshold
            if has_music:
                music_count += 1
            r = {
                "sample_id": fp.stem,
                "language": get_language(vid),
                "version_id": vid,
                "book": book, "chapter": chapter,
                "testament": get_testament(book),
                "music_ratio": round(music_ratio, 4),
                "has_music": has_music,
                "error": "",
            }

        results.append(r)

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(todo) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{len(todo)}] {errors} errors, {music_count} music, "
                  f"{rate:.1f} files/s, ETA {eta:.0f}s", flush=True)
            _save(results)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s ({elapsed/60:.1f} min)", flush=True)
    print(f"  Processed: {len(todo)}", flush=True)
    print(f"  Music flagged: {music_count}/{len(todo)} ({100*music_count/len(todo):.1f}%)", flush=True)
    print(f"  Errors: {errors}", flush=True)

    _save(results)
    _summary(results, args.threshold)


def _save(results):
    fieldnames = [
        "sample_id", "language", "version_id", "book", "chapter",
        "testament", "music_ratio", "has_music", "error",
    ]
    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)


def _summary(results, threshold):
    agg = defaultdict(lambda: {"ot": [], "nt": []})
    for r in results:
        key = f"{r['language']} (vid={r['version_id']})"
        t = r.get("testament", "unknown")
        if t in ("OT", "NT"):
            agg[key][t.lower()].append(r.get("music_ratio", 0))

    print(f"\n{'='*80}", flush=True)
    print(f"SUMMARY BY VERSION (music_ratio >= {threshold})", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"{'Version':40s} {'Files':>6s} {'OT mean':>8s} {'OT>thr':>7s} "
          f"{'NT mean':>8s} {'NT>thr':>7s}", flush=True)
    print("-" * 80, flush=True)

    flagged = []
    clean = []
    for key in sorted(agg.keys()):
        v = agg[key]
        total = len(v["ot"]) + len(v["nt"])
        ot_mean = np.mean(v["ot"]) if v["ot"] else None
        nt_mean = np.mean(v["nt"]) if v["nt"] else None
        ot_flag = np.mean(v["ot"]) >= threshold if v["ot"] else False
        nt_flag = np.mean(v["nt"]) >= threshold if v["nt"] else False
        ot_s = f"{ot_mean:.3f}" if ot_mean is not None else "-"
        nt_s = f"{nt_mean:.3f}" if nt_mean is not None else "-"
        ot_f = " ◈" if ot_flag else "  "
        nt_f = " ◈" if nt_flag else "  "
        print(f"{key:40s} {total:>6d} {ot_s:>8s} {ot_f:>7s} "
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
    print(f"\nCSV: {OUTPUT_CSV}", flush=True)
    print(f"JSON: {OUTPUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Full-audio Spleeter separation for ghana-speech chapter MP3s.
Reads from music_check_samples/needs_separation/,
saves only the VOCALS stem to music_check_samples/separated/.

Usage:
    python spleeter_separate.py                         # separate all needs_separation files
    python spleeter_separate.py --workers 8
    python spleeter_separate.py --workers 8 --output-format wav
    python spleeter_separate.py --workers 8 --resume
    python spleeter_separate.py --language Konni_kma     # single language
"""

import argparse
import json
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "spleeter_model"
INPUT_DIR = BASE_DIR / "music_check_samples" / "needs_separation"
OUTPUT_DIR = BASE_DIR / "music_check_samples" / "separated"
PROGRESS_FILE = BASE_DIR / "music_check_samples" / "separation_progress.json"

_SEPARATOR = None


# ─── Spleeter worker initializer ─────────────────────────────────────────────

def init_separator():
    global _SEPARATOR
    import sherpa_onnx
    model_path = MODEL_DIR / "sherpa-onnx-spleeter-2stems-fp16"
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


def init_separator_paths(model_dir: str):
    """Variant that accepts model_dir as arg (for ProcessPoolExecutor)."""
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


# ─── Full separation on one file ─────────────────────────────────────────────

def separate_file(filepath: str, out_dir: str, output_format: str = "wav") -> dict:
    """Run full Spleeter separation on a chapter MP3, save only vocals stem.
    Returns dict with stats.
    """
    import soundfile as sf
    fp = Path(filepath)
    result = {
        "file": fp.name,
        "language": fp.parent.name,
        "status": "error",
        "duration_s": 0.0,
        "processing_s": 0.0,
        "output_path": "",
        "error": "",
    }
    t0 = time.time()

    try:
        samples, sr = sf.read(str(fp), dtype="float32", always_2d=True)

        if samples.shape[0] < sr * 2:
            result["error"] = "too_short"
            result["status"] = "skipped"
            return result

        dur_s = samples.shape[0] / sr
        result["duration_s"] = round(dur_s, 1)

        if samples.shape[1] == 1:
            samples = np.repeat(samples, 2, axis=1)

        samples = np.ascontiguousarray(np.transpose(samples))
    except Exception as e:
        result["error"] = f"read_error: {e}"
        return result

    try:
        output = _SEPARATOR.process(sample_rate=sr, samples=samples)
    except Exception as e:
        result["error"] = f"spleeter_error: {e}"
        return result

    vocals = output.stems[0].data  # shape (channels, samples)
    vocals = np.ascontiguousarray(np.transpose(vocals))  # (samples, channels)

    # Save
    out_path = Path(out_dir) / fp.parent.name
    out_path.mkdir(parents=True, exist_ok=True)

    stem_name = fp.stem.replace(f".{fp.suffix}", "")  # base name without extension
    if output_format == "wav":
        out_file = out_path / f"{stem_name}.vocals.wav"
        sf.write(str(out_file), vocals, sr)
    elif output_format == "flac":
        out_file = out_path / f"{stem_name}.vocals.flac"
        sf.write(str(out_file), vocals, sr)
    else:
        out_file = out_path / f"{stem_name}.vocals.mp3"
        try:
            sf.write(str(out_file), vocals, sr, format="mp3")
        except Exception:
            out_file = out_path / f"{stem_name}.vocals.wav"
            sf.write(str(out_file), vocals, sr)

    elapsed = time.time() - t0
    result["status"] = "ok"
    result["processing_s"] = round(elapsed, 3)
    result["output_path"] = str(out_file)
    return result


def _separate_worker(args: tuple) -> dict:
    """Top-level worker function (needed for pickling)."""
    fp, out_dir, fmt, _model_dir = args
    # The global _SEPARATOR is set by init_separator_paths
    return separate_file(fp, out_dir, fmt)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Spleeter separation for ghana-speech chapter MP3s")
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers (default: 4)")
    ap.add_argument("--output-format", choices=["wav", "flac", "mp3"], default="wav",
                    help="Output audio format (default: wav)")
    ap.add_argument("--resume", action="store_true", help="Resume from progress file")
    ap.add_argument("--language", type=str, default=None,
                    help="Only process a specific language folder")
    args = ap.parse_args()

    if not INPUT_DIR.is_dir():
        print(f"No needs_separation directory: {INPUT_DIR}")
        print("Nothing to separate.")
        return

    # Gather work
    if args.language:
        lang_dir = INPUT_DIR / args.language
        all_files = sorted(lang_dir.glob("*.mp3")) if lang_dir.is_dir() else []
    else:
        all_files = sorted(INPUT_DIR.rglob("*.mp3"))

    if not all_files:
        print(f"No MP3 files found in {INPUT_DIR}")
        return

    print(f"Found {len(all_files)} MP3 files to separate", flush=True)

    # Resume support
    done_set = set()
    if args.resume and PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            progress = json.load(f)
        done_set = {p["file"] for p in progress if p.get("status") == "ok"}
        todo = [f for f in all_files if f.name not in done_set]
        print(f"[resume] {len(done_set)} already done, {len(todo)} remaining", flush=True)
    else:
        todo = all_files

    if not todo:
        print("All done!", flush=True)
        return

    # Process
    work_args = [(str(fp), str(OUTPUT_DIR), args.output_format, str(MODEL_DIR))
                 for fp in todo]
    all_results = []
    t0 = time.time()
    ok_count = error_count = 0
    total_dur = 0.0

    # Load prior results for resume
    if args.resume and PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            all_results = json.load(f)
        ok_count = sum(1 for r in all_results if r.get("status") == "ok")
        error_count = sum(1 for r in all_results if r.get("status") == "error")

    print(f"Processing {len(todo)} files with {args.workers} workers ...", flush=True)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_separator_paths,
        initargs=(str(MODEL_DIR),),
    ) as pool:
        futures = {pool.submit(_separate_worker, w): w for w in work_args}
        for fut in as_completed(futures):
            r = fut.result()
            all_results.append(r)

            if r["status"] == "ok":
                ok_count += 1
                total_dur += r["duration_s"]
            else:
                error_count += 1
                if r.get("error"):
                    print(f"  [ERR] {r['language']}/{r['file']}: {r['error']}", flush=True)

            done = len(all_results)
            if done % 20 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (len(todo) - done) / rate if rate > 0 else 0
                print(f"  [{done}/{len(todo)}] {ok_count} ok, {error_count} err, "
                      f"{rate:.1f} f/s, ETA {eta:.0f}s", flush=True)
                with open(PROGRESS_FILE, "w") as f:
                    json.dump(all_results, f, indent=2)

    # Final save
    with open(PROGRESS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)

    elapsed = time.time() - t0
    audio_hours = total_dur / 3600
    print(f"\n{'='*60}", flush=True)
    print(f"Separation complete in {elapsed:.0f}s ({elapsed/60:.1f} min)", flush=True)
    print(f"  Files processed: {ok_count} ok / {error_count} err", flush=True)
    print(f"  Total audio duration: {total_dur:.0f}s ({audio_hours:.1f} hrs)", flush=True)
    print(f"  Avg processing speed: {total_dur/elapsed:.2f}x realtime", flush=True)
    print(f"  Output: {OUTPUT_DIR}/", flush=True)

    # Summary per language
    print(f"\nPer-language summary:")
    langs = {}
    for r in all_results:
        lang = r.get("language", "unknown")
        langs.setdefault(lang, {"ok": 0, "err": 0, "dur": 0.0})
        if r["status"] == "ok":
            langs[lang]["ok"] += 1
            langs[lang]["dur"] += r["duration_s"]
        else:
            langs[lang]["err"] += 1
    for lang in sorted(langs):
        info = langs[lang]
        print(f"  {lang:30s} {info['ok']:4d} ok, {info['err']:d} err, "
              f"{info['dur']/60:.0f} min audio")


if __name__ == "__main__":
    main()

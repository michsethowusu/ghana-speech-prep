#!/usr/bin/env python3
"""Demucs htdemucs separation on flagged MP3 files from needs_separation/.

Output: music_check_samples/separated_demucs/{lang}/{BOOK}.{CH}.{VID}.vocals.wav
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

NEEDS_SEP = "music_check_samples/needs_separation"
OUTPUT_ROOT = "music_check_samples/separated_demucs"
DEMUCS_MODEL = "htdemucs"

LANGUAGES = sorted([
    "Anyin_any", "Bimoba_bim", "Birifor_Southern_biv", "Bissa_bib",
    "Chumburung_ncu", "Dangme_ada", "Gikyode_acd", "Kasem_xsm",
    "Konni_kma", "Mampruli_maw", "Ninkare_gur", "Paasaal_sig",
    "Sekpele_lip", "Selee_snw", "Sisaala_Tumulung_sil", "Tampulma_tpm",
])


def main():
    ap = argparse.ArgumentParser(description="Demucs separation on flagged MP3s")
    ap.add_argument("--input-dir", default=NEEDS_SEP)
    ap.add_argument("--output-dir", default=OUTPUT_ROOT)
    ap.add_argument("--language", default=None,
                    help="Process only this language dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel languages (default: 1, demucs already uses GPU)")
    args = ap.parse_args()

    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    demucs_out = output_root / "tmp"  # temp dir for demucs raw output

    languages = [args.language] if args.language else LANGUAGES

    total_start = time.time()

    for lang_name in languages:
        lang_dir = input_root / lang_name
        if not lang_dir.exists():
            print(f"[SKIP] {lang_name} not found", flush=True)
            continue

        mp3s = sorted(lang_dir.glob("*.mp3"))
        if not mp3s:
            print(f"[SKIP] {lang_name}: no MP3s", flush=True)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"Language: {lang_name} ({len(mp3s)} files)", flush=True)
        print(f"{'='*60}", flush=True)

        if args.dry_run:
            continue

        lang_start = time.time()

        # Run demucs on all files in this language batch
        demucs_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "demucs",
            "-n", DEMUCS_MODEL,
            "-o", str(demucs_out),
        ] + [str(mp3) for mp3 in mp3s]

        try:
            subprocess.run(cmd, check=True, capture_output=False)
        except subprocess.CalledProcessError as e:
            print(f"  [ERROR] Demucs failed for {lang_name}: {e}", flush=True)
            continue

        # Move vocals.wav to final structured output
        lang_out = output_root / lang_name
        lang_out.mkdir(parents=True, exist_ok=True)
        moved = 0

        for mp3 in mp3s:
            stem = mp3.stem
            vocals_path = demucs_out / DEMUCS_MODEL / stem / "vocals.wav"
            if vocals_path.exists():
                dest = lang_out / f"{stem}.vocals.wav"
                shutil.move(str(vocals_path), str(dest))
                moved += 1
            else:
                print(f"  [WARN] No vocals.wav for {stem}", flush=True)

        # Clean up demucs temp dirs
        for mp3 in mp3s:
            stem = mp3.stem
            temp_dir = demucs_out / DEMUCS_MODEL / stem
            if temp_dir.exists():
                shutil.rmtree(temp_dir)

        model_dir = demucs_out / DEMUCS_MODEL
        if model_dir.exists() and not any(model_dir.iterdir()):
            model_dir.rmdir()

        elapsed = time.time() - lang_start
        per_file = elapsed / len(mp3s) if mp3s else 0
        print(f"  ✓ {lang_name}: {moved}/{len(mp3s)} files, "
              f"{elapsed:.0f}s total ({per_file:.1f}s/file)", flush=True)

    # Clean up empty tmp dir
    if demucs_out.exists() and not any(demucs_out.iterdir()):
        demucs_out.rmdir()
    elif demucs_out.exists():
        remaining = list(demucs_out.rglob("*"))
        print(f"  [INFO] Temp dir not empty: {len(remaining)} items remain", flush=True)

    total_elapsed = time.time() - total_start
    print(f"\nTotal: {total_elapsed:.0f}s ({total_elapsed/3600:.1f}h)", flush=True)


if __name__ == "__main__":
    main()

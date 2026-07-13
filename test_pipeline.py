#!/usr/bin/env python3
"""Quick smoke test of the pipeline imports + API."""
import sys, os
sys.path.insert(0, "/mnt/volume_d2wey28/projects/ghana-speech")

print("Testing imports...", flush=True)
import soundfile as sf
import torch
import requests
from bs4 import BeautifulSoup
from datasets import Audio, Dataset, DatasetDict
from huggingface_hub import HfApi
from demucs.pretrained import get_model
from ctc_forced_aligner import load_alignment_model
print("  All imports OK", flush=True)

print("\nTesting YouVersion API for Deg_mzw...", flush=True)
from youversion_clean_align_push import fetch_chapter, fetch_chapter_text_only, VERSIONS

vid = 2012  # Deg
data = fetch_chapter(vid, "GEN", 1)
if data:
    nv = len(data.get("verses", []))
    au = "yes" if data.get("audio_url") else "no"
    print(f"  Deg GEN.1: {nv} verses, audio_url={au}", flush=True)
    if nv > 0:
        print(f"  First verse: {data['verses'][0]['text'][:80]}...", flush=True)
else:
    print("  FAILED", flush=True)

print("\nTesting local data discovery...", flush=True)
from youversion_clean_align_push import discover_local_subsets, find_local_chapter
local_root = "/mnt/volume_d2wey28/projects/ghana-speech/bible_speech_datasets"
if os.path.isdir(local_root):
    subsets = discover_local_subsets(local_root)
    deg = [s for s in subsets if "Deg" in s]
    print(f"  Found {len(subsets)} local subsets", flush=True)
    if deg:
        print(f"  Deg: {deg[0]} -> versions {subsets[deg[0]]}", flush=True)
        mp3 = find_local_chapter(local_root, deg[0], 2012, "GEN", 1)
        if mp3:
            print(f"  Local MP3: {mp3}", flush=True)
        else:
            print("  No local MP3 found", flush=True)
else:
    print(f"  {local_root} not found", flush=True)

print("\nDone.", flush=True)

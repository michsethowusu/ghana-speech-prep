#!/usr/bin/env python3
"""List all version IDs ranked by music percentage."""
import json
from collections import defaultdict

with open("/mnt/volume_d2wey28/projects/ghana-speech/music_check_samples/spleeter_detection_results.json") as f:
    data = json.load(f)

thresh_music = 0.45
by_vid = defaultdict(list)
for r in data:
    if r["music_ratio"] >= 0:
        by_vid[r["version_id"]].append(r["music_ratio"])

rows = []
for vid in sorted(by_vid.keys()):
    ratios = by_vid[vid]
    n = len(ratios)
    p_music = sum(1 for r in ratios if r >= thresh_music) / n * 100
    p_clean = sum(1 for r in ratios if r <= 0.05) / n * 100
    mean = sum(ratios) / n
    rows.append((p_music, vid, n, p_clean, mean))

rows.sort(reverse=True)

print(f"Total VIDs: {len(rows)}")
print(f"{'VID':>5s} {'%Music':>8s} {'%Clean':>8s} {'Files':>6s} {'Mean':>6s}")
print("-" * 35)
for p_music, vid, n, p_clean, mean in rows:
    print(f"{vid:>5d} {p_music:>7.1f}% {p_clean:>7.1f}% {n:>6d} {mean:>5.3f}")

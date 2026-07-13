#!/usr/bin/env python3
"""Generate per-version summary CSV."""
import json
from collections import defaultdict

with open("/mnt/volume_d2wey28/projects/ghana-speech/music_check_samples/spleeter_detection_results.json") as f:
    data = json.load(f)

thresh_music = 0.45
by_vid = defaultdict(list)
for r in data:
    if r["music_ratio"] >= 0:
        by_vid[r["version_id"]].append((r["music_ratio"], r["language"]))

rows = []
for vid in sorted(by_vid.keys()):
    pairs = by_vid[vid]
    ratios = [p[0] for p in pairs]
    lang = pairs[0][1]
    n = len(ratios)
    p_music = sum(1 for r in ratios if r >= thresh_music) / n * 100
    p_clean = sum(1 for r in ratios if r <= 0.05) / n * 100
    mean = sum(ratios) / n
    rows.append((p_music, vid, lang, n, p_clean, mean))

rows.sort(reverse=True)

print("version_id,language,files,pct_music,pct_clean,mean_music_ratio")
for p_music, vid, lang, n, p_clean, mean in rows:
    print(f"{vid},{lang},{n},{p_music:.1f},{p_clean:.1f},{mean:.3f}")

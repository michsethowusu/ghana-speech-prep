#!/usr/bin/env python3
"""Audit versions by music percentage."""
import json
from collections import defaultdict

with open("/mnt/volume_d2wey28/projects/ghana-speech/music_check_samples/spleeter_detection_results.json") as f:
    data = json.load(f)

thresh_music = 0.45
thresh_clean = 0.05
by_vid = defaultdict(list)
for r in data:
    if r["music_ratio"] >= 0:
        by_vid[r["version_id"]].append(r["music_ratio"])

NAMES = {
    3971: "Abron", 4667: "Adele", 2094: "Asante_Twi", 2913: "Fante",
    2168: "Anufo", 1731: "Anyin", 1982: "Avatime", 2235: "Bassar_Ntcham",
    1838: "Bimoba", 1748: "Bimoba", 2148: "Birifor_Southern", 1751: "Bissa",
    2176: "Buli", 437: "Chumburung", 2268: "Dagaare", 2263: "Dagbani",
    2265: "Dangme", 2012: "Deg", 1613: "Ewe", 3306: "Ewe",
    1175: "Fulfulde_Maasina", 1741: "Gikyode",
    1729: "Gonja", 71: "Hausa", 1614: "Hausa", 555: "Kabiye",
    1303: "Kasem", 3661: "Kasem", 1150: "Konkomba",
    2421: "Konni", 3752: "Kusaal", 2442: "Lelemi", 1784: "Mampruli",
    1836: "Nawuri", 1499: "Hanga", 1323: "Ninkare", 255: "Nkonya",
    1795: "Ntrubo", 2717: "Nzema",
    1978: "Paasaal", 2710: "Sehwi", 1773: "Sekpele",
    1796: "Selee", 2553: "Sisaala_Tumulung", 2708: "Ga",
    1738: "Siwu", 1804: "Tampulma",
    1384: "Tem", 1752: "Tuwuli", 1631: "Akuapem_Twi",
    1861: "Asante_Twi", 1461: "Asante_Twi", 1938: "Vagla", 2264: "Dagbani",
    2322: "Dangme", 2914: "Fante", 3194: "Ninkare",
    4573: "Dagaare", 4673: "Ntrubo", 4674: "Nyangbo", 4695: "Birifor_Southern",
    2712: "Ga", 4728: "Selee", 2989: "Nyangbo", 4529: "Nzema",
    3439: "Akuapem_Twi", 3440: "Akuapem_Twi", 3093: "Fulfulde_Maasina", 2259: "Ewe",
    4630: "Sehwi", 4726: "Siwu", 1460: "Konkomba",
}

rows = []
for vid in sorted(by_vid.keys()):
    ratios = by_vid[vid]
    n = len(ratios)
    p_music = sum(1 for r in ratios if r >= thresh_music) / n * 100
    p_clean = sum(1 for r in ratios if r <= thresh_clean) / n * 100
    mean = sum(ratios) / n
    rows.append((p_music, vid, n, p_clean, mean))

rows.sort(reverse=True)

print(f"{'VID':>4s} {'Version':30s} {'Files':>5s} {'%Music>=0.45':>12s} {'%Clean<=0.05':>13s} {'Mean':>6s}")
print("-" * 72)
for p_music, vid, n, p_clean, mean in rows:
    name = NAMES.get(vid, "Unknown")
    print(f"{vid:>4d} {name:30s} {n:>5d} {p_music:>11.1f}% {p_clean:>12.1f}% {mean:>5.3f}")

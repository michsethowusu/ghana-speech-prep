#!/usr/bin/env python3
"""Check which VIDs are in detection vs VERSIONS dict."""
import json
from collections import defaultdict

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

with open("/mnt/volume_d2wey28/projects/ghana-speech/music_check_samples/spleeter_detection_results.json") as f:
    data = json.load(f)

vids_in_data = set()
for r in data:
    vids_in_data.add(r["version_id"])

vids_in_versions = set(VERSIONS.keys())

# VIDs in VERSIONS but not in data
missing = vids_in_versions - vids_in_data
print(f"VIDs in VERSIONS dict: {len(vids_in_versions)}")
print(f"VIDs in detection data: {len(vids_in_data)}")
print(f"VIDs missing from data ({len(missing)}):")
for v in sorted(missing):
    print(f"  {v}: {VERSIONS[v][0]} ({VERSIONS[v][1]})")

# VIDs in data but not in VERSIONS
extra = vids_in_data - vids_in_versions
if extra:
    print(f"\nVIDs in data but NOT in VERSIONS ({len(extra)}):")
    for v in sorted(extra):
        print(f"  {v}")

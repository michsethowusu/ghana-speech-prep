#!/usr/bin/env python3
"""Test sherpa-onnx Spleeter on H200."""
import sys, time, numpy as np
sys.path.insert(0, "/mnt/volume_d2wey28/projects/ghana-speech")
import sherpa_onnx
from pathlib import Path
import soundfile as sf

model_dir = Path("/mnt/volume_d2wey28/projects/ghana-speech/spleeter_model/sherpa-onnx-spleeter-2stems-fp16")
config = sherpa_onnx.OfflineSourceSeparationConfig(
    model=sherpa_onnx.OfflineSourceSeparationModelConfig(
        spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(
            vocals=str(model_dir / "vocals.fp16.onnx"),
            accompaniment=str(model_dir / "accompaniment.fp16.onnx"),
        ),
        num_threads=4,
        debug=False,
        provider="cpu",
    )
)
sp = sherpa_onnx.OfflineSourceSeparation(config)

samples_dir = Path("/mnt/volume_d2wey28/projects/ghana-speech/music_check_samples")
mp3s = sorted(samples_dir.rglob("*.mp3"))[:5]
print(f"Found {len(mp3s)} test files")

for fp in mp3s:
    try:
        samples, sr = sf.read(str(fp), dtype="float32", always_2d=True)
        # Only use first 10 seconds
        max_samples = int(sr * 10)
        if samples.shape[0] > max_samples:
            samples = samples[:max_samples]
        # Convert mono to stereo by duplicating channel
        if samples.shape[1] == 1:
            samples = np.repeat(samples, 2, axis=1)
        samples = np.ascontiguousarray(np.transpose(samples))
    except Exception as e:
        print(f"  {fp.name}: load error {e}")
        continue

    t0 = time.time()
    output = sp.process(sample_rate=sr, samples=samples)
    elapsed = time.time() - t0
    dur = samples.shape[1] / sr

    vocals = output.stems[0].data
    accomp = output.stems[1].data

    v_energy = float(np.sum(vocals ** 2)) + 1e-10
    a_energy = float(np.sum(accomp ** 2)) + 1e-10
    total = v_energy + a_energy
    music_ratio = a_energy / total

    print(f"  {fp.name}: {dur:.1f}s, {elapsed:.3f}s, RTF={elapsed/dur:.3f}, music_ratio={music_ratio:.4f}")

#!/usr/bin/env bash
set -e
cd /mnt/volume_d2wey28/projects/ghana-speech
export HF_HOME=/mnt/volume_d2wey28/hf-cache
export PIP_CACHE_DIR=/mnt/volume_d2wey28/pip-cache

echo "[1/5] apt ffmpeg"
sudo apt-get update -y -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg

echo "[2/5] venv"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade -q pip

echo "[3/5] torch cu128"
pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "[4/5] nlp stack"
pip install -q "transformers>=4.34" "datasets>=2.18" "huggingface_hub>=0.24" \
    soundfile pydub nltk uroman Unidecode numpy

echo "[5/5] ctc-forced-aligner"
pip install -q git+https://github.com/MahmoudAshraf97/ctc-forced-aligner.git

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
import ctc_forced_aligner, datasets, soundfile, pydub, numpy
print("imports OK; datasets", datasets.__version__)
PY
echo "SETUP_DONE"

#!/usr/bin/env bash
# Box-side aligner loop: aligns + pushes each language as soon as its upload
# completes (signalled by a .upload_complete marker written by the workstation).
cd /mnt/volume_d2wey28/projects/ghana-speech
source .venv/bin/activate
export HF_HOME=/mnt/volume_d2wey28/hf-cache
export HF_TOKEN=${HF_TOKEN:?set HF_TOKEN}
ROOT=/mnt/volume_d2wey28/projects/ghana-speech/bible_speech_datasets

echo "aligner loop started $(date)"
while true; do
  progressed=0
  for d in "$ROOT"/*/; do
    name=$(basename "$d")
    [ -f "${d}.upload_complete" ] || continue
    [ -f "${d}.pushed" ] && continue
    [ -d "${d}mp3" ] || { echo "skip $name: no mp3 dir"; continue; }
    echo "=== $(date) aligning $name ==="
    if python -u 5_h200_align_push.py --only "$name" --workers 16; then
      touch "${d}.pushed"
      progressed=1
      echo "=== $(date) pushed $name ==="
    else
      echo "=== $(date) FAILED $name (will retry next pass) ==="
    fi
  done
  if [ -f "$ROOT/.all_uploaded" ] && [ "$progressed" -eq 0 ]; then
    echo "all uploads done and no new languages -> exiting $(date)"
    break
  fi
  sleep 15
done
echo "ALIGNER_DONE $(date)"

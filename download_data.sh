#!/bin/bash
# Downloads the preprocessed EEGFaceSem epochs for all 30 participants (about 8 GB) from Hugging Face
# into ./data. Safe to rerun: finished files are skipped. Data: CC BY 4.0, Ma et al. (2026).
cd "$(dirname "$0")"
BASE="https://huggingface.co/datasets/yefllower/EEGFaceSem/resolve/main/data/processed"
mkdir -p data
for i in $(seq -w 1 30); do
  f="data/$i-epo.fif"
  if [ -s "$f" ]; then echo "have $f"; continue; fi
  echo "getting $f"
  curl -L --fail --retry 3 -C - -o "$f.part" "$BASE/$i-epo.fif" && mv "$f.part" "$f"
done
echo "done: $(ls data/*-epo.fif | wc -l) of 30 files"
